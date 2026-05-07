# import torch
# import torch.nn as nn
# import numpy as np





import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class CoordinateWiseFourierTransform1(nn.Module):
    def __init__(self, num_freqs=16, scale=1.0):
        super().__init__()
        self.num_freqs = num_freqs
        self.scale = scale
        self.register_buffer('freq_bands', 2.0 ** torch.arange(num_freqs) * math.pi)

    def forward(self, x):
        x_expanded = x.unsqueeze(-1)
        freqs = self.freq_bands * self.scale

        sin_feat = torch.sin(x_expanded * freqs)
        cos_feat = torch.cos(x_expanded * freqs)

        features = torch.cat([sin_feat, cos_feat], dim=-1)
        features = features.view(x.shape[0], -1)
        return features


    
    
class InitialVelocityNet(nn.Module):
    def __init__(self, dim, hidden_size=128):
        super(InitialVelocityNet, self).__init__()
        
        freqs = 32
        self.x_mapper = CoordinateWiseFourierTransform1(num_freqs=freqs, scale=50.0)

        input_dim = (dim * freqs * 2) + dim
        
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, dim)
        )

        self.skip_layer = nn.Linear(input_dim, dim)

    def forward(self, x):
        x_embed = self.x_mapper(x)

        cat_input = torch.cat([x_embed, x], dim=1)

        out = self.net(cat_input)

        shortcut = self.skip_layer(cat_input)

        return out + shortcut



import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np

class CoordinateWiseFourierTransform(nn.Module):
    def __init__(self, num_freqs=16, scale=1.0, include_input=True):
        super().__init__()
        self.num_freqs = num_freqs
        self.scale = scale
        self.include_input = include_input
        self.register_buffer('freq_bands', 2.0 ** torch.arange(num_freqs) * math.pi)

    def forward(self, x):
        x_expanded = x.unsqueeze(-1)
        freqs = self.freq_bands * self.scale

        sin_feat = torch.sin(x_expanded * freqs)
        cos_feat = torch.cos(x_expanded * freqs)

        features = torch.cat([sin_feat, cos_feat], dim=-1).view(x.shape[0], -1)
        
        if self.include_input:
            features = torch.cat([features, x], dim=-1)
            
        return features
    
    def get_out_dim(self, input_dim):
        feat_dim = input_dim * self.num_freqs * 2
        if self.include_input:
            feat_dim += input_dim
        return feat_dim

class BilinearFusion(nn.Module):
    def __init__(self, dim_x, dim_v, out_dim):
        super().__init__()
        self.linear_x = nn.Linear(dim_x, out_dim)
        self.linear_v = nn.Linear(dim_v, out_dim)
        self.proj_x_gate = nn.Linear(dim_x, out_dim)
        self.proj_v_gate = nn.Linear(dim_v, out_dim)
        self.out_proj = nn.Linear(out_dim, out_dim)
        self.norm = nn.LayerNorm(out_dim)

    def forward(self, x, v):
        out_lin = self.linear_x(x) + self.linear_v(v)

        interact = F.silu(self.proj_x_gate(x)) * F.silu(self.proj_v_gate(v))
        out_interact = self.out_proj(interact)

        return self.norm(out_lin + out_interact)

class FiLMGatedResidualNetwork(nn.Module):
    def __init__(self, hidden_size, context_size, dropout=0.0):
        super().__init__()
        self.fc1 = nn.Linear(hidden_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.dropout = nn.Dropout(dropout)
        self.layernorm = nn.LayerNorm(hidden_size)
        self.gate = nn.Linear(hidden_size, hidden_size)

        if context_size > 0:
            self.film_gen = nn.Linear(context_size, hidden_size * 2)
        else:
            self.film_gen = None

    def forward(self, x, context=None):
        residual = x
        x = self.fc1(x)

        if self.film_gen is not None and context is not None:
            film_params = self.film_gen(context)
            scale, shift = torch.chunk(film_params, 2, dim=-1)
            x = x * (1.0 + scale) + shift
            
        x = F.elu(x)
        x = self.fc2(x)
        x = self.dropout(x)

        gate = torch.sigmoid(self.gate(x))
        x = x * gate

        return self.layernorm(x + residual)

class AccelerationNet(nn.Module):
    def __init__(self, dim, hidden_size=512, num_layers=4, dropout=0.00):
        super(AccelerationNet, self).__init__()

        self.x_mapper = CoordinateWiseFourierTransform(num_freqs=20, scale=1.0)
        self.v_mapper = CoordinateWiseFourierTransform(num_freqs=20, scale=1.0)
        self.t_mapper = CoordinateWiseFourierTransform(num_freqs=10, scale=1.0)
        
        dim_x_embed = self.x_mapper.get_out_dim(dim)
        dim_v_embed = self.x_mapper.get_out_dim(dim)
        dim_t_embed = self.t_mapper.get_out_dim(1)

        self.fusion = BilinearFusion(dim_x_embed, dim_v_embed, hidden_size)

        self.layers = nn.ModuleList([
            FiLMGatedResidualNetwork(hidden_size, context_size=dim_t_embed, dropout=dropout) 
            for _ in range(num_layers)
        ])

        self.head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.SiLU(),
            nn.Linear(hidden_size // 2, dim)
        )
        
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        if isinstance(m, nn.Linear) and m == self.head[-1]:
             nn.init.uniform_(m.weight, -0.001, 0.001)

    def forward(self, x, v, t):
        if t.dim() == 1: t = t.unsqueeze(-1)

        x_f = self.x_mapper(x)
        v_f = self.v_mapper(v)
        t_f = self.t_mapper(t)

        h_state = self.fusion(x_f, v_f)

        for layer in self.layers:
            h_state = layer(h_state, context=t_f)

        out = self.head(h_state)
        return out

