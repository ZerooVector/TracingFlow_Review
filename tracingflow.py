import torch 
import numpy as np  
import pandas as pd  
from config import Config
import ot 
import torch.optim as optim
import torch.nn as nn 
from torch.utils.data import TensorDataset, DataLoader
import matplotlib.pyplot as plt
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from sklearn.decomposition import PCA
from matplotlib.lines import Line2D
import numpy as np
from matplotlib.collections import LineCollection
import matplotlib.cm as cm
import matplotlib.colors as mcolors

from sklearn.manifold import TSNE

try:
    import umap
except ImportError:
    umap = None




class TracingFlow:
    def __init__(self, dataset, ini_velocity_net=None, acceleration_net=None):
        self.device = Config.device
        self.dataset = dataset
        self.ini_velocity_net = ini_velocity_net
        self.acceleration_net = acceleration_net
        self.all_timesteps_list = self.dataset.time_steps.tolist()
        self.minibatch_batchsize= Config.minibatch_batchsize
        self.velocity_max_iter = Config.velocity_max_iter
        self.traj_sample_num = Config.traj_sample_num
        self.train_traj_sample_num = Config.train_traj_sample_num
        self.train_net_batchsize = Config.train_net_batchsize
        self.ot_reg = Config.ot_reg
        self.train_integrate_dt = Config.train_integrate_dt
        self.network_fit_epochs = Config.network_fit_epochs
        self.ini_vel_lr = Config.ini_vel_lr
        self.acc_lr = Config.acc_lr
        self.ini_velocity_net.to(self.device)
        self.acceleration_net.to(self.device)
        if ini_velocity_net is not None:
            self.optimizer_v = optim.Adam(self.ini_velocity_net.parameters(), lr=self.ini_vel_lr)
        if acceleration_net is not None:
            self.optimizer_a = optim.Adam(self.acceleration_net.parameters(), lr=self.acc_lr)
        self.criterion = nn.MSELoss(reduction="mean")
        self.train_round = Config.train_round
        self.checkpoints_path= Config.checkpoints_path
        self.visualize_batchsize = Config.visualize_batchsize
        self.visualize_integrate_dt = Config.visualize_integrate_dt
        self.extra_transport_cost = Config.extra_transport_cost
        self.ot_batchsize = Config.ot_batchsize
        

        pass

    def init_x_and_v_list(self, sample_dict):
        ll = len(self.all_timesteps_list)
        x_list = []
        velocity_list = []
        all_points = sample_dict
        for i in range(0, ll):
            current_points = all_points[self.all_timesteps_list[i]]
            current_shape = current_points.shape 
            zero_tensor = torch.zeros(current_shape, device=self.device)
            velocity_list.append(zero_tensor)
            x_list.append(current_points)
        return x_list, velocity_list





    def get_cost_matrix(self, x0, v0, x1, v1, Delta_T, enable_label=False, label0=None, label1=None):
        '''
        Build the transport cost matrix.

        Uses an expanded quadratic form to avoid creating a large
        [N, M, Dim] tensor.
        '''
        # Precompute time factors.
        T2 = Delta_T * Delta_T
        T3 = T2 * Delta_T
        
        k1 = 12.0 / T3
        k2 = 12.0 / T2
        k3 = 4.0 / Delta_T

        # 1. Row and column terms.
        # Expansion uses x^2, v^2, and x*v.
        
        # x0 and v0 terms, shape [N, 1].
        x0_sq = (x0 ** 2).sum(dim=1, keepdim=True)
        v0_sq = (v0 ** 2).sum(dim=1, keepdim=True)
        x0_v0 = (x0 * v0).sum(dim=1, keepdim=True)
        
        # x1 and v1 terms, shape [1, M].
        x1_sq = (x1 ** 2).sum(dim=1).unsqueeze(0) 
        v1_sq = (v1 ** 2).sum(dim=1).unsqueeze(0)
        x1_v1 = (x1 * v1).sum(dim=1).unsqueeze(0)

        # Combine self terms.
        # Term 1: k1 * (x0^2 + x1^2)
        # Term 2: keep x0*v0 and -x1*v1
        # Term 3: keep v0^2 and v1^2
        
        C_row = k1 * x0_sq + k2 * x0_v0 + k3 * v0_sq  # [N, 1]
        C_col = k1 * x1_sq - k2 * x1_v1 + k3 * v1_sq  # [1, M], middle term is negative.

        # 2. Cross terms.
        # Use matmul: (N, D) @ (D, M) -> (N, M).
        
        # Needed cross terms:
        # Term 1: -2 * k1 * <x0, x1>
        # Term 2: k2 * (<x0, v1> - <v0, x1>)
        # Term 3: k3 * <v0, v1>
        
        # Merge linear terms to reduce matmul calls.
        # Cross = x0 @ ( -2*k1*x1 + k2*v1 ).T  +  v0 @ ( -k2*x1 + k3*v1 ).T
        
        term_for_x0 = -2 * k1 * x1 + k2 * v1  # [M, Dim]
        term_for_v0 = -k2 * x1 + k3 * v1      # [M, Dim]
        
        # [N, Dim] @ [Dim, M] -> [N, M]
        C_cross = torch.matmul(x0, term_for_x0.t()) + torch.matmul(v0, term_for_v0.t())

        # 3. Combine all terms.
        C = C_row + C_col + C_cross

        # 4. Apply label penalty.
        if enable_label:
            if label0.dim() == 1:
                label0 = label0.unsqueeze(1) # [N, 1]
            if label1.dim() == 1:
                label1 = label1.unsqueeze(1) # [M, 1]
                
            label1_transposed = label1.view(1, -1) # [1, M]
            
            diff_mask = label0 != label1_transposed
            valid_l0 = label0 >= 0
            valid_l1 = label1_transposed >= 0
            
            # Penalize only valid mismatched labels.
            final_mask = diff_mask & valid_l0 & valid_l1
            
            C[final_mask] = C[final_mask] * self.extra_transport_cost

        return C
    
    def get_2_points_transport_plan(self, x0, v0, x1, v1, Delta_T, enable_label=False, label0=None, label1=None):
        '''
        Build the transport plan between two time points.
        Supports mini-batch OT to reduce memory use.
        '''
        batch_size = self.ot_batchsize
        N = x0.shape[0]
        M = x1.shape[0]

        # 1. Decide whether mini-batch OT is needed.
        # Run full OT when the data already fits in one batch.
        if batch_size is None or (N <= batch_size and M <= batch_size):
            return self._solve_ot_single_batch(x0, v0, x1, v1, Delta_T, enable_label, label0, label1)

        # 2. Mini-batch path.
        # Shuffle first for better mixing.
        perm0 = torch.randperm(N)
        perm1 = torch.randperm(M)
        
        # Reorder by shuffled indices.
        x0_shuffled, v0_shuffled = x0[perm0], v0[perm0]
        x1_shuffled, v1_shuffled = x1[perm1], v1[perm1]
        
        label0_shuffled = label0[perm0] if enable_label and label0 is not None else None
        label1_shuffled = label1[perm1] if enable_label and label1 is not None else None

        # Store local plans in a dense output matrix.
        # This keeps the original numpy return format.
        full_plan = np.zeros((N, M), dtype=np.float32)
        total_cost = 0.0

        # Number of batches.
        num_batches_0 = (N + batch_size - 1) // batch_size
        num_batches_1 = (M + batch_size - 1) // batch_size

        # Iterate over all batch pairs.
        for i in range(num_batches_0):
            start_0 = i * batch_size
            end_0 = min((i + 1) * batch_size, N)
            
            # Current source batch.
            b_x0 = x0_shuffled[start_0:end_0]
            b_v0 = v0_shuffled[start_0:end_0]
            b_l0 = label0_shuffled[start_0:end_0] if enable_label else None
            
            # Original source indices.
            idx_0 = perm0[start_0:end_0].cpu().numpy()

            for j in range(num_batches_1):
                start_1 = j * batch_size
                end_1 = min((j + 1) * batch_size, M)
                
                # Current target batch.
                b_x1 = x1_shuffled[start_1:end_1]
                b_v1 = v1_shuffled[start_1:end_1]
                b_l1 = label1_shuffled[start_1:end_1] if enable_label else None
                
                # Original target indices.
                idx_1 = perm1[start_1:end_1].cpu().numpy()

                # Solve local OT on this sub-batch.
                local_plan, local_cost_val = self._solve_ot_single_batch(
                    b_x0, b_v0, b_x1, b_v1, Delta_T, enable_label, b_l0, b_l1
                )

                # Accumulate cost.
                total_cost += local_cost_val

                # Write the local plan back into the global matrix.
                full_plan[idx_0[:, None], idx_1] = local_plan

            # 3. Normalize the full plan.
        full_plan = full_plan / full_plan.sum()

        return full_plan, total_cost

    def _solve_ot_single_batch(self, x0, v0, x1, v1, Delta_T, enable_label, label0, label1):
        '''
        Solve OT for one batch.
        '''
        if not enable_label:
            cost_matrix = self.get_cost_matrix(x0, v0, x1, v1, Delta_T)
        else:
            cost_matrix = self.get_cost_matrix(x0, v0, x1, v1, Delta_T, enable_label, label0, label1)
        
        # Improve numerical stability.
        cost_max = cost_matrix.max()
        if cost_max == 0: cost_max = 1.0 # Avoid division by zero.
        cost_matrix = cost_matrix / cost_max
        cost_matrix = cost_matrix.to(self.device)

        # Uniform weights inside the current batch.
        start_weight = torch.ones((x0.shape[0],)) / x0.shape[0]
        end_weight = torch.ones((x1.shape[0],)) / x1.shape[0]
        start_weight = start_weight.to(self.device)
        end_weight = end_weight.to(self.device)

        # Solve OT.
        my_ot = ot.solve(cost_matrix, start_weight, end_weight, reg=self.ot_reg, max_iter=3000)
        
        p = my_ot.plan
        val = my_ot.value
        
        # Return the plan and the rescaled cost.
        return np.array(p.cpu().detach()), val * cost_max

    def get_all_transport_plan(self, x_list, v_list, enable_label=False, label_list=None): 
        '''
        Build transport plans for all adjacent time steps.
        Inputs are lists because point counts may differ by time step.
        '''
        ot_plan_list = []
        ll = len(self.all_timesteps_list)
        tot_value = 0
        for i in range(ll-1):
            current_x = x_list[i]
            current_v = v_list[i]
            next_x = x_list[i+1]
            next_v = v_list[i+1]
            current_Delta_t= self.all_timesteps_list[i+1] - self.all_timesteps_list[i]
            if not enable_label:
                current_plan, current_value = self.get_2_points_transport_plan(current_x, current_v, next_x, next_v, current_Delta_t)
            else :
                current_label = label_list[i]
                next_label = label_list[i+1]
                current_plan, current_value = self.get_2_points_transport_plan(current_x, current_v, next_x, next_v, current_Delta_t, enable_label=True, label0=current_label, label1=next_label)
            ot_plan_list.append(current_plan)
            tot_value +=  current_value
        return ot_plan_list, tot_value
    
    def sample_from_ot_plan(self, ot_plan_list, x_list, v_list, sample_num):
        '''
        Sample trajectories from OT plans.
        '''
        # sample_num = self.traj_sample_num
        T = len(x_list)
        N0 = x_list[0].shape[0]
        current_indices = torch.randint(low=0, high=N0, size=(sample_num,), device=self.device)
        all_indices = [current_indices]
        for t in range(T - 1):
            plan = ot_plan_list[t] 
            curr_idx_np = current_indices.cpu().numpy()
            transition_matrix = plan[curr_idx_np, :]
            row_sums = transition_matrix.sum(axis=1, keepdims=True) + 1e-10
            probs = transition_matrix / row_sums
            probs_tensor = torch.from_numpy(probs).to(self.device)
            next_indices = torch.multinomial(probs_tensor, num_samples=1).squeeze(1)
            all_indices.append(next_indices)
            current_indices = next_indices
        sampled_idx_tensor = torch.stack(all_indices, dim=1)
        sampled_pos_list = []
        sampled_vel_list = []

        for t in range(T):
            idx_t = sampled_idx_tensor[:, t]
            pos_t = x_list[t][idx_t]
            vel_t = v_list[t][idx_t]
            sampled_pos_list.append(pos_t)
            sampled_vel_list.append(vel_t)

        sampled_pos = torch.stack(sampled_pos_list, dim=1) # [S, T, Dim]
        sampled_vel = torch.stack(sampled_vel_list, dim=1) # [S, T, Dim]
        sampled_idx = sampled_idx_tensor.unsqueeze(-1)
        return sampled_pos, sampled_vel, sampled_idx



    def get_traj_velocity_from_sampled_traj(self, sampled_pos):
        '''
        Recover smooth trajectory velocities from sampled positions.
        Solves the linear system A * V = B.
        '''
        
        S, T, D = sampled_pos.shape
        N = T - 1 
        time_steps = torch.tensor(self.all_timesteps_list, device=self.device, dtype=sampled_pos.dtype)
        dt = time_steps[1:] - time_steps[:-1] 
        alpha = 1.0 / dt

        pos_diff = sampled_pos[:, 1:, :] - sampled_pos[:, :-1, :] # [S, N, D]
        v_bar = pos_diff / dt.view(1, -1, 1) # Broadcast dt to [1, N, 1].


        A = torch.zeros((T, T), device=self.device, dtype=sampled_pos.dtype)
        diag_indices = torch.arange(1, T-1, device=self.device)
        A[diag_indices, diag_indices] = 2 * (alpha[diag_indices-1] + alpha[diag_indices])
        A[diag_indices, diag_indices-1] = alpha[diag_indices-1]
        A[diag_indices, diag_indices+1] = alpha[diag_indices]

        A[0, 0] = 2.0
        A[0, 1] = 1.0
        
        A[T-1, T-2] = 1.0
        A[T-1, T-1] = 2.0

        B = torch.zeros((S, T, D), device=self.device, dtype=sampled_pos.dtype)
        alpha_prev = alpha[:-1].view(1, -1, 1) # [1, N-1, 1]
        alpha_curr = alpha[1:].view(1, -1, 1)  # [1, N-1, 1]
        
        v_bar_prev = v_bar[:, :-1, :] # v_bar_1 ... v_bar_{N-1}
        v_bar_curr = v_bar[:, 1:, :]  # v_bar_2 ... v_bar_N
        
        B[:, 1:-1, :] = 3 * (alpha_prev * v_bar_prev + alpha_curr * v_bar_curr)
        B[:, 0, :] = 3 * v_bar[:, 0, :]
        B[:, -1, :] = 3 * v_bar[:, -1, :]
        B_reshaped = B.permute(1, 0, 2).reshape(T, -1)
        V_solution = torch.linalg.solve(A, B_reshaped)
        sampled_vel = V_solution.view(T, S, D).permute(1, 0, 2)
        return sampled_vel
        
    def reconstruct_point_velocity(self, x_list, sampled_vel, sampled_idx):
        '''
        Reconstruct pointwise velocities from trajectory velocities.
        '''
        T = len(x_list)
        reconstructed_v_list = []
        
        device = self.device
        
        for t in range(T):
            N_t = x_list[t].shape[0]
            Dim = x_list[t].shape[1]
            
            vel_t = sampled_vel[:, t, :] # [S, Dim]
            idx_t = sampled_idx[:, t, 0].long() # [S]
            
            vel_sum = torch.zeros((N_t, Dim), device=device, dtype=vel_t.dtype)
            count = torch.zeros((N_t, 1), device=device, dtype=vel_t.dtype)
            ones = torch.ones((idx_t.shape[0], 1), device=device, dtype=vel_t.dtype)
            
            vel_sum.index_add_(0, idx_t, vel_t)
            count.index_add_(0, idx_t, ones)
            
            avg_vel = torch.zeros_like(vel_sum)
            mask = count > 0
            valid_rows = mask.squeeze(-1) 
            
            if valid_rows.any():
                avg_vel[valid_rows] = vel_sum[valid_rows] / count[valid_rows]
            
            reconstructed_v_list.append(avg_vel)
            
        return reconstructed_v_list
    


    def interpolate_trajectory(self, sampled_x, sampled_v, dt, 
                               pos_noise_std=0.00, vel_noise_std=0.00):
        """
        Generate dense training data with cubic closed-form control.
        Noise injection is disabled.
        """
        batch_size, num_waypoints, dim = sampled_x.shape
        device = sampled_x.device
        
        all_timesteps = self.dataset.time_steps.tolist()
        
        segment_pos_list = []
        segment_vel_list = []
        segment_acc_list = []
        segment_time_list = []
        
        for i in range(num_waypoints - 1):
            x1 = sampled_x[:, i, :]
            v1 = sampled_v[:, i, :]
            x2 = sampled_x[:, i+1, :] 
            v2 = sampled_v[:, i+1, :] 
            
            t_start = all_timesteps[i]
            t_end = all_timesteps[i+1]
            T = t_end - t_start
            
            if T <= 1e-6:
                continue
                
            delta_x = x2 - x1
            T2 = T * T
            T3 = T2 * T
            
            b = (3 * delta_x) / T2 - (2 * v1 + v2) / T
            a = (v1 + v2) / T2 - (2 * delta_x) / T3
            tau = torch.arange(0, T, dt, device=device)
            if len(tau) == 0:
                continue

            seg_global_time = t_start + tau 
            segment_time_list.append(seg_global_time)
            
            t = tau.view(-1, 1, 1) 
            a_ = a.unsqueeze(0)
            b_ = b.unsqueeze(0)
            c_ = v1.unsqueeze(0)
            d_ = x1.unsqueeze(0)
            t2_pow = t * t
            t3_pow = t2_pow * t
            
            ref_pos = a_ * t3_pow + b_ * t2_pow + c_ * t + d_
            ref_vel = 3 * a_ * t2_pow + 2 * b_ * t + c_
            
            noise_scale = 4 * t * (T - t) / (T * T)
            
            raw_noise_x = torch.randn_like(ref_pos) * pos_noise_std
            raw_noise_v = torch.randn_like(ref_vel) * vel_noise_std
            
            noise_x = raw_noise_x * noise_scale
            noise_v = raw_noise_v * noise_scale
            noisy_pos = ref_pos + noise_x
            noisy_vel = ref_vel + noise_v

            t_go = T - t 
            epsilon = 1e-3
            t_go_safe = torch.clamp(t_go, min=epsilon)
            target_x = x2.unsqueeze(0)
            target_v = v2.unsqueeze(0)
            term1 = 6 * (target_x - noisy_pos) / (t_go_safe ** 2)
            term2 = (4 * noisy_vel + 2 * target_v) / t_go_safe
            
            closed_loop_acc = term1 - term2
            
            segment_pos_list.append(noisy_pos.permute(1, 0, 2))
            segment_vel_list.append(noisy_vel.permute(1, 0, 2))
            segment_acc_list.append(closed_loop_acc.permute(1, 0, 2))

        last_x = sampled_x[:, -1:, :]
        last_v = sampled_v[:, -1:, :]
        
        last_T = all_timesteps[-1] - all_timesteps[-2]
        last_acc_val = 6 * a * last_T + 2 * b 
        last_a = last_acc_val.unsqueeze(1)
        
        last_time = torch.tensor([all_timesteps[-1]], device=device, dtype=sampled_x.dtype)
        segment_time_list.append(last_time)
        
        segment_pos_list.append(last_x)
        segment_vel_list.append(last_v)
        segment_acc_list.append(last_a)
        
        dense_x = torch.cat(segment_pos_list, dim=1)
        dense_v = torch.cat(segment_vel_list, dim=1)
        dense_a = torch.cat(segment_acc_list, dim=1)
        dense_t = torch.cat(segment_time_list, dim=0)
        
        return dense_x, dense_v, dense_a, dense_t
    
    def velocity_acceleration_matching(self, transport_plans, curr_x_list, curr_v_list):
        """
        Train the initial-velocity and acceleration networks.
        Sampling and interpolation are refreshed every epoch.
        """
        self.ini_velocity_net.train()
        self.acceleration_net.train()

        for epoch in range(self.network_fit_epochs):
            sampled_x, sampled_v, sampled_idx = self.sample_from_ot_plan(
                transport_plans, curr_x_list, curr_v_list, self.train_traj_sample_num
            )
            dense_x, dense_v, dense_a, dense_t = self.interpolate_trajectory(
                sampled_x, sampled_v, self.train_integrate_dt
            )

            if not isinstance(dense_x, torch.Tensor):
                dense_x = torch.tensor(dense_x, dtype=torch.float32)
                dense_v = torch.tensor(dense_v, dtype=torch.float32)
                dense_a = torch.tensor(dense_a, dtype=torch.float32)
                dense_t = torch.tensor(dense_t, dtype=torch.float32)
            
            dense_x = dense_x.to(self.device)
            dense_v = dense_v.to(self.device)
            dense_a = dense_a.to(self.device)
            dense_t = dense_t.to(self.device)

            num_traj, num_time, dim = dense_x.shape

            x0_data = dense_x[:, 0, :] 
            v0_label = dense_v[:, 0, :] 
            
            pred_v0 = self.ini_velocity_net(x0_data)
            loss_v = self.criterion(pred_v0, v0_label)
            self.optimizer_v.zero_grad()
            loss_v.backward()
            self.optimizer_v.step()
            
            avg_loss_v = loss_v.item()
            x_flat = dense_x.reshape(-1, dim)
            v_flat = dense_v.reshape(-1, dim)
            a_flat = dense_a.reshape(-1, dim)
            t_expanded = dense_t.view(1, num_time, 1).repeat(num_traj, 1, 1).reshape(-1, 1)

            pred_a = self.acceleration_net(x_flat, v_flat, t_expanded)
            loss_a = self.criterion(pred_a, a_flat)
            self.optimizer_a.zero_grad()
            loss_a.backward()
            self.optimizer_a.step()
            
            avg_loss_a = loss_a.item()

            if (epoch + 1) % 10 == 0:
                print(f"Epoch [{epoch+1}/{self.network_fit_epochs}] | "
                      f"Loss V0: {avg_loss_v:.6f} | "
                      f"Loss Acc: {avg_loss_a:.6f}")
                
            # Debug visualization hook.
            # if (epoch + 1) % 100 == 0:
            #     vis_name = f"train_debug_dense_traj_epoch_{epoch+1}.png"
            #     print(f"Visualizing dense training trajectories -> {vis_name}")
                
            #     # dense_x: [Batch, Time, Dim] -> trajectory
            #     # dense_t: [Time] -> time_dense
            #     # sampled_x: [Batch, Waypoints, Dim] -> key points
            #     self.plot_trajectory_and_keys(
            #         trajectory=dense_x,
            #         time_dense=dense_t,
            #         key_points_tensor=sampled_x,
            #         save_name=vis_name,
            #         enable_label=False # Interpolation is usually unlabeled.
            #     )

    def train_an_epoch(self, enable_label=False):
        '''
        Run one full Flow Matching epoch.
        '''
        # First sample particles with mini-batching.
        if not enable_label:
            sample_particles = self.dataset.sample_particles_batch(self.minibatch_batchsize)
        else :
            sample_particles, sample_labels = self.dataset.sample_particles_batch(self.minibatch_batchsize, enable_label)
        
        # Initialize position and velocity lists.
        curr_x_list, curr_v_list = self.init_x_and_v_list(sample_particles)
        
        
        # Iterate between transport plans and velocities.
        for it in range(self.velocity_max_iter): 
            if not enable_label:
                transport_plans, tot_value = self.get_all_transport_plan(curr_x_list, curr_v_list) # Get transport plans.
            else :
                transport_plans, tot_value = self.get_all_transport_plan(curr_x_list, curr_v_list, enable_label=True, label_list=sample_labels)
            print(f"iteration {it} for velocity and transport plan, Total Cost {tot_value}")
            
            sampled_x, sampled_v, sampled_idx = self.sample_from_ot_plan(transport_plans, curr_x_list, curr_v_list, self.traj_sample_num) # Sample trajectories.
            traj_v = self.get_traj_velocity_from_sampled_traj(sampled_x) # Recover trajectory velocities.
            particle_v_list = self.reconstruct_point_velocity(curr_x_list, traj_v, sampled_idx) # Rebuild point velocities.
            curr_v_list = particle_v_list  # Update velocities.
            # self.visualize_transport_plan(transport_plans, curr_x_list, curr_v_list, save_name=f"plan_iter_{it}.png")
            # self.visualize_velocity_distribution(curr_x_list, curr_v_list, save_name=f"velocity_iter_{it}.png")
            # print(curr_x_list[4])
        
        # Train networks using the final transport plan.
        if not enable_label:
            transport_plans, _ = self.get_all_transport_plan(curr_x_list, curr_v_list) 
        else :
            transport_plans, _ = self.get_all_transport_plan(curr_x_list, curr_v_list, enable_label=True, label_list=sample_labels)
        
        # Train on sampled and interpolated trajectories.
        self.velocity_acceleration_matching(transport_plans, curr_x_list, curr_v_list)
        return 
    
    def train_tracing_flow(self, save_name, enable_label=False):
        for round in range(self.train_round):
            print(f"Training Round {round}...")
            self.train_an_epoch(enable_label)
        torch.save(self.ini_velocity_net.state_dict(), self.checkpoints_path + "ini_vel_" + save_name + ".pth")
        torch.save(self.acceleration_net.state_dict(), self.checkpoints_path + "acc_" + save_name + ".pth")
        
    def load_vel_acc_model(self, vel_model_name, acc_model_name):
        # Build full checkpoint paths.
        vel_path = self.checkpoints_path + vel_model_name
        state_dict = torch.load(vel_path)
        self.ini_velocity_net.load_state_dict(state_dict)
        self.ini_velocity_net.to(self.device)

        acc_path = self.checkpoints_path + acc_model_name
        state_dict = torch.load(acc_path)
        self.acceleration_net.load_state_dict(state_dict)
        self.acceleration_net.to(self.device)

    def generate_trajectory(self, enable_label=False, custom_time=False, custom_time_list=None):
        """
        Generate trajectories by integrating predicted velocity and acceleration.
            
        Returns:
            full_trajectory (Tensor): [Batchsize, Steps, Dim] full trajectory
            time_dense (Tensor): [Steps] dense time axis
            key_points_tensor (Tensor): [Batchsize, Num_Keys, Dim] key-point positions
        """
        self.ini_velocity_net.eval()
        self.acceleration_net.eval()
        
        if not enable_label:
            # initial_positions = self.dataset.sample_particles_batch(batch_size=self.visualize_batchsize)[self.all_timesteps_list[0]]
            # initial_positions = initial_positions.to(self.device)
            initial_positions =  self.dataset.get_certain_time_data(self.all_timesteps_list[0])
            initial_positions = torch.tensor(initial_positions, dtype=torch.float32)
            initial_positions = initial_positions.to(self.device)
        else :
            # all_positions, all_labels = self.dataset.sample_particles_batch(batch_size=self.visualize_batchsize, enable_label=True)
            initial_positions, initial_labels = self.dataset.get_certain_time_data(self.all_timesteps_list[0], enable_label=True)
            initial_positions = torch.tensor(initial_positions, dtype=torch.float32)
            initial_labels = torch.tensor(initial_labels, dtype=torch.long)
            # initial_positions = all_positions[self.all_timesteps_list[0]]
            # initial_labels = all_labels[self.all_timesteps_list[0]]
            initial_positions = initial_positions.to(self.device)
            initial_labels = initial_labels.to(self.device)
        
        if custom_time==False:
            key_timestamps = self.all_timesteps_list
        else :
            key_timestamps = custom_time_list
        dt = self.visualize_integrate_dt
        T_max = key_timestamps[-1]
        
        batch_size, dim = initial_positions.shape
        device = initial_positions.device
        

        with torch.no_grad():
            v = self.ini_velocity_net(initial_positions)
        x = initial_positions.clone()
        

        trajectory_list = [x.unsqueeze(1)] # List of [Batch, 1, Dim]
        num_steps = int(T_max / dt) + 1
        time_dense = torch.linspace(0, T_max, num_steps).to(device)
        

        curr_t_scalar = 0.0
        with torch.no_grad():
            for i in range(num_steps - 1):
                t_input = torch.full((batch_size, 1), curr_t_scalar, device=device)
                a = self.acceleration_net(x, v, t_input)
                v = v + a * dt
                x = x + v * dt
                trajectory_list.append(x.unsqueeze(1))
                curr_t_scalar += dt


        full_trajectory = torch.cat(trajectory_list, dim=1)
        key_points_list = []
        
        if not torch.is_tensor(key_timestamps):
            key_timestamps = torch.tensor(key_timestamps, device=device)
        for kt in key_timestamps:
            idx = torch.argmin(torch.abs(time_dense - kt))
            key_pos = full_trajectory[:, idx, :]
            key_points_list.append(key_pos.unsqueeze(1))
            
        key_points_tensor = torch.cat(key_points_list, dim=1)
        if not enable_label:
            return full_trajectory, time_dense, key_points_tensor, None
        else :
            return full_trajectory, time_dense, key_points_tensor, initial_labels
        

    ###################################################################################
    #                                Plotting utilities                               #
    ###################################################################################


    import torch
    import numpy as np
    import matplotlib.pyplot as plt
    import matplotlib.cm as cm
    import matplotlib.colors as mcolors
    from sklearn.decomposition import PCA
    from matplotlib.lines import Line2D

    def plot_trajectory_and_keys(self, trajectory, time_dense, key_points_tensor, save_name="trajectory_vis.png", enable_label=False, initial_labels=None):
        """
        Plot trajectories and key points.
        """
        
        # 1. Prepare predicted data.
        traj_np = trajectory.detach().cpu().numpy()       # (B, S, D)
        keys_np = key_points_tensor.detach().cpu().numpy() # (B, K, D)
        
        # Prepare labels for predicted points.
        labels_np = None
        if enable_label:
            if initial_labels is None:
                raise ValueError("initial_labels is required when enable_label=True")
            if isinstance(initial_labels, torch.Tensor):
                labels_np = initial_labels.detach().cpu().numpy()
            else:
                labels_np = np.array(initial_labels)

        # Sample particles for visualization.
        total_particles = traj_np.shape[0]
        target_size = self.visualize_batchsize

        if total_particles > target_size:
            # Sample without replacement.
            selected_indices = np.random.choice(total_particles, size=target_size, replace=False)
            
            # Apply the same selection to all arrays.
            traj_np = traj_np[selected_indices]
            keys_np = keys_np[selected_indices]
            
            if labels_np is not None:
                labels_np = labels_np[selected_indices]
                
            # print(f"Visualization: Sampled {target_size} particles from {total_particles}")

        # Build the time-step list.
        if hasattr(self, 'all_timesteps_list'):
            timesteps = self.all_timesteps_list
        else:
            timesteps = [f"T{i}" for i in range(keys_np.shape[1])]
        num_timesteps = len(timesteps)
        
        # 2. Load ground-truth background data.
        raw_output = self.dataset.get_all_particles_batch(enable_label=enable_label)
        
        gt_data_dict = {}
        gt_label_dict = {}

        # Handle dict or tuple return values.
        if isinstance(raw_output, tuple):
            # enable_label=True returns (particles_dict, labels_dict)
            gt_data_dict, gt_label_dict = raw_output
        else:
            # enable_label=False returns particles_dict
            gt_data_dict = raw_output
            gt_label_dict = None # No label dict.

        # Collect data for PCA and normalize the structure.
        gt_data_flat_list = []
        processed_gt_dict = {} 
        
        # Iterate over time-step keys.
        for t_val, data_batch in gt_data_dict.items():
            # Convert to numpy.
            if isinstance(data_batch, torch.Tensor): 
                data_batch = data_batch.detach().cpu().numpy()
                
            label_batch = None
            if gt_label_dict is not None and t_val in gt_label_dict:
                label_batch = gt_label_dict[t_val]
                if isinstance(label_batch, torch.Tensor): 
                    label_batch = label_batch.detach().cpu().numpy()
            
            processed_gt_dict[t_val] = (data_batch, label_batch)
            gt_data_flat_list.append(data_batch)

        if len(gt_data_flat_list) == 0:
            raise ValueError("No background particles were returned by the dataset.")

        gt_data_all = np.concatenate(gt_data_flat_list, axis=0)
        dim = traj_np.shape[-1]
        
        # 3. Fit a shared PCA space.
        if dim > 2:
            pca = PCA(n_components=2)
            pca.fit(gt_data_all) 
            
            # Project predicted data.
            b, s, d = traj_np.shape
            traj_vis = pca.transform(traj_np.reshape(-1, d)).reshape(b, s, 2)
            
            b, k, d = keys_np.shape
            keys_vis = pca.transform(keys_np.reshape(-1, d)).reshape(b, k, 2)
            
            def transform_data(data): return pca.transform(data)
        else:
            traj_vis = traj_np[:, :, :2]
            keys_vis = keys_np[:, :, :2]
            def transform_data(data): return data[:, :2]

        # 4. Build color maps.
        label_to_color_map = {} 
        time_colors = []
        
        if enable_label:
            # Label-based colors.
            unique_labels = np.unique(labels_np)
            
            valid_labels = unique_labels[unique_labels >= 0]
            num_valid = len(valid_labels)
            
            if num_valid <= 10: cmap = cm.get_cmap('tab10')
            elif num_valid <= 20: cmap = cm.get_cmap('tab20')
            else: cmap = cm.get_cmap('jet')
                
            for i, lbl in enumerate(valid_labels):
                c = cmap(i) if num_valid <= 20 else cmap(i / (num_valid - 1))
                label_to_color_map[lbl] = c
                
            # Negative labels use a muted color.
            neg_labels = unique_labels[unique_labels < 0]
            for neg_lbl in neg_labels:
                label_to_color_map[neg_lbl] = 'lightgray' # Negative label color.
        else:
            # Time-based colors.
            cmap = cm.get_cmap('viridis', num_timesteps)
            time_colors = [cmap(i) for i in range(num_timesteps)]

        # 5. Draw the figure.
        fig, ax = plt.subplots(figsize=(8, 8), dpi=150)
        
        # 5.1 Plot ground-truth background.
        
        sorted_keys = sorted(processed_gt_dict.keys()) 
        
        for i, t_key in enumerate(sorted_keys):
            data_batch, label_batch = processed_gt_dict[t_key]
            data_vis = transform_data(data_batch)
            
            if enable_label and label_batch is not None:
                # Label mode.
                point_colors = []
                sizes = []
                alphas = []
                
                for lbl in label_batch:
                    lbl = int(lbl)
                    if lbl < 0:
                        point_colors.append('lightgray')
                        sizes.append(60)
                        alphas.append(0.3)
                    else:
                        c = label_to_color_map.get(lbl, 'black')
                        point_colors.append(c)
                        sizes.append(60)
                        alphas.append(0.6)
                
                ax.scatter(data_vis[:, 0], data_vis[:, 1],
                        c=point_colors, s=sizes, marker='x', alpha=alphas, linewidths=2, 
                        zorder=0)
                        
            else:
                # Time mode.
                c = time_colors[i] if i < len(time_colors) else 'gray'
                ax.scatter(data_vis[:, 0], data_vis[:, 1],
                        color=c, s=80, marker='x', alpha=0.5, linewidths=2, 
                        zorder=0)

        
        # 5.2 Plot predicted key points.

        flat_keys_vis = keys_vis.reshape(-1, 2)
        batch_size = keys_np.shape[0] # Already sampled for plotting.

        # Build the key-point colors.
        color_array = []
        if enable_label:
            for b in range(batch_size):
                lbl = labels_np[b]
                c = label_to_color_map.get(lbl, 'gray')
                for _ in range(num_timesteps):
                    color_array.append(c)
        else:
            for b in range(batch_size):
                for t in range(num_timesteps):
                    color_array.append(time_colors[t])

        size_inner = 60
        size_outer = 120
        fill_alpha = 0.7

        # Layer A: black outer circle.
        ax.scatter(flat_keys_vis[:, 0], flat_keys_vis[:, 1],
                c='black', s=size_outer, marker='o', edgecolors='none', alpha=1.0, zorder=10)

        # Layer B: white inner mask.
        ax.scatter(flat_keys_vis[:, 0], flat_keys_vis[:, 1],
                c='white', s=size_inner, marker='o', edgecolors='none', alpha=1.0, zorder=10.5)

        # Layer C: colored fill.
        ax.scatter(flat_keys_vis[:, 0], flat_keys_vis[:, 1],
                c=color_array, s=size_inner, marker='o', edgecolors='none', alpha=fill_alpha, zorder=11)

        # 5.3 Plot a subset of trajectories.
        total_gen = traj_vis.shape[0]
        sample_size = max(1, total_gen // 10) # Plot only a subset.
        indices = np.random.choice(total_gen, size=sample_size, replace=False)
        
        for idx in indices:
            ax.plot(traj_vis[idx, :, 0], traj_vis[idx, :, 1],
                    color='black', alpha=0.25, linewidth=1.5, 
                    zorder=20)

        # 6. Legend.
        
        # 6.1 Color legend.
        main_handles = []
        # if enable_label:
        #     # Class legend.
        #     # Skip labels outside the color map.
        #     sorted_labels = sorted(label_to_color_map.keys(), key=lambda x: (x < 0, x))
        #     for lbl in sorted_labels:
        #         c = label_to_color_map[lbl]
        #         label_name = f"Class {int(lbl)}" if lbl >= 0 else f"Noise ({int(lbl)})"
        #         h = Line2D([0], [0], marker='o', color='w', markerfacecolor=c, 
        #                 markeredgecolor='black', markersize=10, label=label_name)
        #         main_handles.append(h)
        #     legend_title = "Barcodes"
        # else:
        #     # Time-step legend.
        #     for i, t_name in enumerate(timesteps):
        #         if i >= len(time_colors): break
        #         h = Line2D([0], [0], marker='o', color='w', markerfacecolor=time_colors[i], 
        #                 markeredgecolor='black', markersize=10, label=f"{t_name}")
        #         main_handles.append(h)
        #     legend_title = "Time Steps"

        # legend_main = ax.legend(handles=main_handles, loc='upper left', 
        #                         title=legend_title, framealpha=0.9, fontsize=10)
        # ax.add_artist(legend_main) # Keep the first legend visible.

        # 6.2 Shape legend.
        # shape_handles = [
        #     Line2D([0], [0], marker='x', color='w', markeredgecolor='gray', 
        #         label='Ground Truth', markersize=10, markeredgewidth=2),
        #     Line2D([0], [0], marker='o', color='w', markerfacecolor='white', 
        #         markeredgecolor='black', markeredgewidth=2,
        #         label='Predicted', markersize=10),
        #     Line2D([0], [0], color='dimgray', linewidth=1.5, label='Trajectory')
        # ]
        # ax.legend(handles=shape_handles, loc='lower left', framealpha=0.9)

        # 7. Save figure.
        ax.set_axis_off()
        plt.tight_layout()
        plt.savefig(save_name, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Trajectory visualization saved to {save_name}")

    def plot_keys_and_background(self, trajectory, time_dense, key_points_tensor, 
                             save_name="keys_vis.png", 
                             enable_label=False, 
                             initial_labels=None, 
                             reduction_method='pca'):
        """
        Plot ground-truth background and predicted key points.
        Fit the reducer on ground truth only when possible.
        
        Args:
            reduction_method (str): 'pca', 'umap', or 'tsne'. Default is 'pca'.
        """
        
        # 1. Prepare predicted data.
        traj_np = trajectory.detach().cpu().numpy()       
        keys_np = key_points_tensor.detach().cpu().numpy() # (B, K, D)
        
        # Prepare labels.
        labels_np = None
        if enable_label:
            if initial_labels is None:
                raise ValueError("initial_labels is required when enable_label=True")
            if isinstance(initial_labels, torch.Tensor):
                labels_np = initial_labels.detach().cpu().numpy()
            else:
                labels_np = np.array(initial_labels)

        # Sample key points for plotting.
        total_particles = keys_np.shape[0]
        target_size = self.visualize_batchsize

        if total_particles > target_size:
            selected_indices = np.random.choice(total_particles, size=target_size, replace=False)
            keys_np = keys_np[selected_indices]
            if labels_np is not None:
                labels_np = labels_np[selected_indices]
                
        # Build the time-step list.
        if hasattr(self, 'all_timesteps_list'):
            timesteps = self.all_timesteps_list
        else:
            timesteps = [f"T{i}" for i in range(keys_np.shape[1])]
        num_timesteps = len(timesteps)
        
        # 2. Load ground-truth background.
        raw_output = self.dataset.get_all_particles_batch(enable_label=enable_label)
        
        gt_data_dict = {}
        gt_label_dict = {}

        if isinstance(raw_output, tuple):
            gt_data_dict, gt_label_dict = raw_output
        else:
            gt_data_dict = raw_output
            gt_label_dict = None

        gt_data_flat_list = []
        processed_gt_dict = {} 
        gt_split_indices = {} 
        current_idx = 0
        sorted_gt_keys = sorted(gt_data_dict.keys())

        for t_val in sorted_gt_keys:
            data_batch = gt_data_dict[t_val]
            if isinstance(data_batch, torch.Tensor): 
                data_batch = data_batch.detach().cpu().numpy()
                
            label_batch = None
            if gt_label_dict is not None and t_val in gt_label_dict:
                label_batch = gt_label_dict[t_val]
                if isinstance(label_batch, torch.Tensor): 
                    label_batch = label_batch.detach().cpu().numpy()
            
            processed_gt_dict[t_val] = {
                'data': data_batch,
                'label': label_batch,
                'vis': None 
            }
            gt_data_flat_list.append(data_batch)
            batch_len = data_batch.shape[0]
            gt_split_indices[t_val] = (current_idx, current_idx + batch_len)
            current_idx += batch_len

        if len(gt_data_flat_list) == 0:
            raise ValueError("No background particles were returned by the dataset.")

        gt_data_all = np.concatenate(gt_data_flat_list, axis=0) # (N_gt, D)
        
        # Flatten key points.
        b, k, d = keys_np.shape
        keys_flat = keys_np.reshape(-1, d) # (N_keys, D)
        
        # 3. Dimensionality reduction.
        
        dim = gt_data_all.shape[-1]
        
        if dim > 2:
            print(f"Running dimensionality reduction: {reduction_method}...")
            
            # 3.1 t-SNE needs joint fitting.
            if reduction_method == 'tsne':
                print("Warning: sklearn.TSNE does not support 'transform' on new data.")
                print("Falling back to concatenating GT and Keys for joint t-SNE embedding.")
                
                # Fit on the concatenated data.
                all_data_to_reduce = np.concatenate([gt_data_all, keys_flat], axis=0)
                n_gt = gt_data_all.shape[0]
                
                reducer = TSNE(n_components=2, init='pca', learning_rate='auto')
                all_data_vis = reducer.fit_transform(all_data_to_reduce)
                
                gt_data_vis_all = all_data_vis[:n_gt]
                keys_vis_flat = all_data_vis[n_gt:]
                
            # 3.2 PCA and UMAP support fit on GT, transform on keys.
            else:
                if reduction_method == 'pca':
                    reducer = PCA(n_components=2)
                    # Fit on GT only.
                    reducer.fit(gt_data_all)
                    # Transform GT.
                    gt_data_vis_all = reducer.transform(gt_data_all)
                    # Project keys into the same space.
                    keys_vis_flat = reducer.transform(keys_flat)
                    
                elif reduction_method == 'umap':
                    if umap is None:
                        raise ImportError("Please install umap-learn to use UMAP visualization.")
                    reducer = umap.UMAP(n_components=2)
                    # Fit on GT only.
                    reducer.fit(gt_data_all)
                    # Transform GT.
                    gt_data_vis_all = reducer.transform(gt_data_all)
                    # Transform keys.
                    keys_vis_flat = reducer.transform(keys_flat)
                else:
                    raise ValueError(f"Unknown reduction method: {reduction_method}")

            # Restore the key-point shape.
            keys_vis = keys_vis_flat.reshape(b, k, 2)
            
        else:
            # Use the original coordinates when already low-dimensional.
            gt_data_vis_all = gt_data_all[:, :2]
            keys_vis = keys_np[:, :, :2]

        # Write reduced GT data back to the dict.
        for t_val in sorted_gt_keys:
            start, end = gt_split_indices[t_val]
            processed_gt_dict[t_val]['vis'] = gt_data_vis_all[start:end]

        # 4. Build color maps.
        label_to_color_map = {} 
        time_colors = []
        
        if enable_label:
            unique_labels = set()
            if labels_np is not None:
                unique_labels.update(np.unique(labels_np))
            for t_val in processed_gt_dict:
                l_batch = processed_gt_dict[t_val]['label']
                if l_batch is not None:
                    unique_labels.update(np.unique(l_batch))
            
            unique_labels = sorted(list(unique_labels))
            valid_labels = [l for l in unique_labels if l >= 0]
            num_valid = len(valid_labels)
            
            if num_valid <= 10: cmap = cm.get_cmap('tab10')
            elif num_valid <= 20: cmap = cm.get_cmap('tab20')
            else: cmap = cm.get_cmap('jet')
                
            for i, lbl in enumerate(valid_labels):
                c = cmap(i) if num_valid <= 20 else cmap(i / (num_valid - 1))
                label_to_color_map[lbl] = c
                
            for lbl in unique_labels:
                if lbl < 0: label_to_color_map[lbl] = 'lightgray'
        else:
            cmap = cm.get_cmap('viridis', num_timesteps)
            time_colors = [cmap(i) for i in range(num_timesteps)]

        # 5. Draw the figure.
        fig, ax = plt.subplots(figsize=(8, 8), dpi=150)
        
        # 5.1 Plot ground truth.
        for i, t_key in enumerate(sorted_gt_keys):
            item = processed_gt_dict[t_key]
            data_vis = item['vis']
            label_batch = item['label']
            
            if enable_label and label_batch is not None:
                point_colors = []
                sizes = []
                alphas = []
                for lbl in label_batch:
                    lbl = int(lbl)
                    if lbl < 0:
                        point_colors.append('lightgray')
                        sizes.append(40)
                        alphas.append(0.2)
                    else:
                        c = label_to_color_map.get(lbl, 'black')
                        point_colors.append(c)
                        sizes.append(40)
                        alphas.append(0.4)
                
                ax.scatter(data_vis[:, 0], data_vis[:, 1],
                        c=point_colors, s=sizes, marker='x', alpha=alphas, linewidths=1.5, 
                        zorder=0)
            else:
                # Time mode.
                c_idx = i % len(time_colors)
                c = time_colors[c_idx]
                ax.scatter(data_vis[:, 0], data_vis[:, 1],
                        color=c, s=50, marker='x', alpha=0.3, linewidths=1.5, 
                        zorder=0)

        # 5.2 Plot predicted key points.
        flat_keys_vis = keys_vis.reshape(-1, 2)
        batch_size = keys_np.shape[0]

        color_array = []
        if enable_label:
            for b in range(batch_size):
                lbl = labels_np[b]
                c = label_to_color_map.get(lbl, 'gray')
                for _ in range(num_timesteps):
                    color_array.append(c)
        else:
            for b in range(batch_size):
                for t in range(num_timesteps):
                    color_array.append(time_colors[t])

        size_inner = 80
        size_outer = 140
        fill_alpha = 0.9

        ax.scatter(flat_keys_vis[:, 0], flat_keys_vis[:, 1],
                c='black', s=size_outer, marker='o', edgecolors='none', alpha=1.0, zorder=10)

        ax.scatter(flat_keys_vis[:, 0], flat_keys_vis[:, 1],
                c='white', s=size_inner, marker='o', edgecolors='none', alpha=1.0, zorder=10.5)

        ax.scatter(flat_keys_vis[:, 0], flat_keys_vis[:, 1],
                c=color_array, s=size_inner, marker='o', edgecolors='none', alpha=fill_alpha, zorder=11)

        # 6. Legend.
        main_handles = []
        legend_title = ""
        
        # Build the color legend.
        if enable_label:
            sorted_labels = sorted(label_to_color_map.keys(), key=lambda x: (x < 0, x))
            for lbl in sorted_labels:
                if lbl < 0: continue
                c = label_to_color_map[lbl]
                label_name = f"Class {int(lbl)}"
                h = Line2D([0], [0], marker='o', color='w', markerfacecolor=c, 
                        markeredgecolor='black', markersize=10, label=label_name)
                main_handles.append(h)
            legend_title = "Classes"
        else:
            indices_to_show = np.linspace(0, num_timesteps-1, min(5, num_timesteps), dtype=int)
            for i in indices_to_show:
                t_name = timesteps[i] if hasattr(self, 'all_timesteps_list') else f"{float(i):.1f}"
                h = Line2D([0], [0], marker='o', color='w', markerfacecolor=time_colors[i], 
                        markeredgecolor='black', markersize=10, label=t_name)
                main_handles.append(h)
            legend_title = "Time Steps"

        # Build the shape legend.
        shape_handles = [
            Line2D([0], [0], marker='x', color='w', markeredgecolor='gray', 
                label='Ground Truth', markersize=10, markeredgewidth=2),
            Line2D([0], [0], marker='o', color='w', markerfacecolor='white', 
                markeredgecolor='black', markeredgewidth=2,
                label='Predicted Keys', markersize=10),
        ]

        # Put the color legend on the canvas.
        if main_handles:
            legend_main = ax.legend(
                handles=main_handles, 
                loc='upper left',
                title=legend_title, 
                framealpha=1.0,
                facecolor='white',
                edgecolor='gray',
                fontsize=10
            )
            legend_main.set_zorder(102) 
            ax.add_artist(legend_main)

        # Add the shape legend.
        legend_shape = ax.legend(
            handles=shape_handles, 
            loc='lower left',
            title="Data Type", 
            framealpha=1.0,
            facecolor='white',
            edgecolor='gray',
            fontsize=10
        )
        legend_shape.set_zorder(102)

        # 7. Save figure.
        title_suffix = " (Fit on GT)" if reduction_method != 'tsne' else " (Joint Fit)"
        # ax.set_title(f"Key Points Distribution ({reduction_method.upper()}){title_suffix}")
        ax.set_axis_off()
        plt.tight_layout()
        plt.savefig(save_name, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Key points visualization saved to {save_name} using {reduction_method}")

    def plot_background_only(self, 
                             save_name="background_vis.png", 
                             enable_label=False, 
                             reduction_method='pca'):
        """
        Plot only the ground-truth background.
        Fit and visualize the reducer on background data only.
        
        Args:
            reduction_method (str): 'pca', 'umap', or 'tsne'. Default is 'pca'.
        """
        
        # 1. Load all background particles.
        raw_output = self.dataset.get_all_particles_batch(enable_label=enable_label)
        
        gt_data_dict = {}
        gt_label_dict = {}

        if isinstance(raw_output, tuple):
            gt_data_dict, gt_label_dict = raw_output
        else:
            gt_data_dict = raw_output
            gt_label_dict = None

        gt_data_flat_list = []
        processed_gt_dict = {} 
        gt_split_indices = {} 
        current_idx = 0
        sorted_gt_keys = sorted(gt_data_dict.keys())

        # Normalize the data structure.
        for t_val in sorted_gt_keys:
            data_batch = gt_data_dict[t_val]
            if isinstance(data_batch, torch.Tensor): 
                data_batch = data_batch.detach().cpu().numpy()
                
            label_batch = None
            if gt_label_dict is not None and t_val in gt_label_dict:
                label_batch = gt_label_dict[t_val]
                if isinstance(label_batch, torch.Tensor): 
                    label_batch = label_batch.detach().cpu().numpy()
            
            processed_gt_dict[t_val] = {
                'data': data_batch,
                'label': label_batch,
                'vis': None 
            }
            gt_data_flat_list.append(data_batch)
            batch_len = data_batch.shape[0]
            gt_split_indices[t_val] = (current_idx, current_idx + batch_len)
            current_idx += batch_len

        if len(gt_data_flat_list) == 0:
            raise ValueError("No background particles were returned by the dataset.")

        gt_data_all = np.concatenate(gt_data_flat_list, axis=0) # (N_gt, D)
        
        # 2. Dimensionality reduction.
        
        dim = gt_data_all.shape[-1]
        
        if dim > 2:
            print(f"Running dimensionality reduction on Background Data: {reduction_method}...")
            
            if reduction_method == 'tsne':
                reducer = TSNE(n_components=2, init='pca', learning_rate='auto')
                gt_data_vis_all = reducer.fit_transform(gt_data_all)
                
            elif reduction_method == 'pca':
                reducer = PCA(n_components=2)
                gt_data_vis_all = reducer.fit_transform(gt_data_all)
                    
            elif reduction_method == 'umap':
                if umap is None:
                    raise ImportError("Please install umap-learn to use UMAP visualization.")
                reducer = umap.UMAP(n_components=2)
                gt_data_vis_all = reducer.fit_transform(gt_data_all)
            else:
                raise ValueError(f"Unknown reduction method: {reduction_method}")
            
        else:
            # Use the original coordinates when already low-dimensional.
            gt_data_vis_all = gt_data_all[:, :2]

        # Write reduced data back to the dict.
        for t_val in sorted_gt_keys:
            start, end = gt_split_indices[t_val]
            processed_gt_dict[t_val]['vis'] = gt_data_vis_all[start:end]

        # 3. Build color maps.
        timesteps = [f"T{i}" for i in range(len(sorted_gt_keys))]
        num_timesteps = len(timesteps)

        label_to_color_map = {} 
        time_colors = []
        
        if enable_label:
            unique_labels = set()
            for t_val in processed_gt_dict:
                l_batch = processed_gt_dict[t_val]['label']
                if l_batch is not None:
                    unique_labels.update(np.unique(l_batch))
            
            unique_labels = sorted(list(unique_labels))
            valid_labels = [l for l in unique_labels if l >= 0]
            num_valid = len(valid_labels)
            
            if num_valid <= 10: cmap = cm.get_cmap('tab10')
            elif num_valid <= 20: cmap = cm.get_cmap('tab20')
            else: cmap = cm.get_cmap('jet')
                
            for i, lbl in enumerate(valid_labels):
                c = cmap(i) if num_valid <= 20 else cmap(i / (num_valid - 1))
                label_to_color_map[lbl] = c
                
            for lbl in unique_labels:
                if lbl < 0: label_to_color_map[lbl] = 'lightgray'
        else:
            cmap = cm.get_cmap('viridis', num_timesteps)
            time_colors = [cmap(i) for i in range(num_timesteps)]

        # 4. Draw the figure.
        fig, ax = plt.subplots(figsize=(8, 8), dpi=150)
        
        # Plot ground truth.
        for i, t_key in enumerate(sorted_gt_keys):
            item = processed_gt_dict[t_key]
            data_vis = item['vis']
            label_batch = item['label']
            
            if enable_label and label_batch is not None:
                point_colors = []
                sizes = []
                alphas = []
                for lbl in label_batch:
                    lbl = int(lbl)
                    if lbl < 0:
                        point_colors.append('lightgray')
                        sizes.append(40)
                        alphas.append(0.2)
                    else:
                        c = label_to_color_map.get(lbl, 'black')
                        point_colors.append(c)
                        sizes.append(40)
                        alphas.append(0.4) # Slightly higher alpha for background-only plots.
                
                ax.scatter(data_vis[:, 0], data_vis[:, 1],
                        c=point_colors, s=sizes, marker='x', alpha=alphas, linewidths=1.5, 
                        zorder=0)
            else:
                # Time mode.
                c_idx = i % len(time_colors)
                c = time_colors[c_idx]
                ax.scatter(data_vis[:, 0], data_vis[:, 1],
                        color=c, s=50, marker='x', alpha=0.4, linewidths=1.5, 
                        zorder=0)

        # 5. Legend.
        main_handles = []
        legend_title = ""
        
        # Build the legend entries.
        if enable_label:
            sorted_labels = sorted(label_to_color_map.keys(), key=lambda x: (x < 0, x))
            for lbl in sorted_labels:
                if lbl < 0: continue
                c = label_to_color_map[lbl]
                label_name = f"Class {int(lbl)}"
                # Use 'x' to match the plot markers.
                h = Line2D([0], [0], marker='x', color='w', markeredgecolor=c, 
                           markersize=10, markeredgewidth=2, label=label_name, linestyle='None')
                main_handles.append(h)
            legend_title = "Classes"
        else:
            indices_to_show = np.linspace(0, num_timesteps-1, min(5, num_timesteps), dtype=int)
            for i in indices_to_show:
                t_name = timesteps[i] if hasattr(self, 'all_timesteps_list') else f"Step {i}"
                h = Line2D([0], [0], marker='x', color='w', markeredgecolor=time_colors[i], 
                           markersize=10, markeredgewidth=2, label=t_name, linestyle='None')
                main_handles.append(h)
            legend_title = "Time Steps"

        # Add the legend.
        if main_handles:
            legend_main = ax.legend(
                handles=main_handles, 
                loc='upper left',       
                title=legend_title, 
                framealpha=0.9,          
                facecolor='white',       
                edgecolor='gray',        
                fontsize=10
            )

        # 6. Save figure.
        # ax.set_title(f"Background Distribution ({reduction_method.upper()})")
        ax.set_axis_off()
        plt.tight_layout()
        plt.savefig(save_name, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Background visualization saved to {save_name} using {reduction_method}")

    def visualize_transport_plan(self, transport_plans, curr_x_list, curr_v_list, save_name="ot_plan_vis.png", threshold_ratio=0.0):
        '''
        Visualize transport plans in a shared 2D PCA space.
        Draw only edges above max_weight * threshold_ratio.
        '''
        print("Visualizing Transport Plan...")
        
        # 1. Prepare data and run PCA.
        x_list_np = [x.detach().cpu().numpy() for x in curr_x_list]
        # for item in x_list_np:
        #     print(f"Time step points shape: {item.shape}")
        #     print(x_list_np[4])
        
        # Fit one PCA for all time steps.
        all_points = np.concatenate(x_list_np, axis=0)
        total_dim = all_points.shape[1]
        
        if total_dim > 2:
            pca = PCA(n_components=2)
            all_points_2d = pca.fit_transform(all_points)
        else:
            all_points_2d = all_points

        # Split the reduced data back into time steps.
        x_list_2d = []
        start_idx = 0
        for x_np in x_list_np:
            end_idx = start_idx + x_np.shape[0]
            x_list_2d.append(all_points_2d[start_idx:end_idx])
            start_idx = end_idx

        # 2. Start plotting.
        fig, ax = plt.subplots(figsize=(12, 10))
        
        # Time-based colormap.
        num_timesteps = len(self.all_timesteps_list)
        cmap = cm.get_cmap('viridis', num_timesteps)

        # 3. Plot transport edges.
        for t in range(len(transport_plans)):
            plan = transport_plans[t] # Shape: [N_t, N_{t+1}]
            points_curr = x_list_2d[t]
            points_next = x_list_2d[t+1]
            
            # Normalize weights for alpha scaling.
            max_val = plan.max()
            if max_val == 0: continue
            
            # Keep only large enough edges.
            rows, cols = np.where(plan > (max_val * threshold_ratio))
            
            if len(rows) == 0: continue

            segments = []
            alphas = []
            
            for r, c in zip(rows, cols):
                p1 = points_curr[r]
                p2 = points_next[c]
                segments.append([p1, p2])
                # Alpha is proportional to the normalized weight.
                weight = plan[r, c] / max_val
                alphas.append(weight * 0.8) # Max alpha is 0.8.

            # Create a line collection for this step.
            lc = LineCollection(segments, colors='gray', linewidths=0.5, alpha=alphas, zorder=1)
            ax.add_collection(lc)

        # 4. Plot particles.
        for t, points in enumerate(x_list_2d):
            color = cmap(t)
            ax.scatter(points[:, 0], points[:, 1], 
                    color=color, 
                    s=20, 
                    label=f'T={self.all_timesteps_list[t]:.2f}', 
                    alpha=0.9, 
                    zorder=2,
                    edgecolors='k',
                    linewidth=0.3)

        # 5. Final styling.
        ax.set_title(f"Transport Plan Visualization (PCA 2D)\nThreshold={threshold_ratio}")
        ax.set_xlabel("PCA Dim 1")
        ax.set_ylabel("PCA Dim 2")
        
        # Simplify the legend when there are many time steps.
        handles, labels = ax.get_legend_handles_labels()
        if len(labels) > 10:
            indices = [0, len(labels)//2, len(labels)-1]
            selected_handles = [handles[i] for i in indices]
            selected_labels = [labels[i] for i in indices]
            ax.legend(selected_handles, selected_labels, loc='best')
        else:
            ax.legend(loc='best')

        ax.grid(True, linestyle='--', alpha=0.3)
        
        # Autoscale to the plotted data.
        ax.autoscale()
        
        plt.tight_layout()
        plt.savefig(save_name, dpi=300)
        plt.close()
        print(f"Transport plan visualization saved to {save_name}")

    def visualize_velocity_distribution(self, curr_x_list, curr_v_list, save_name="velocity_vis.png", arrow_scale=None):
        '''
        Visualize pointwise velocities in a shared 2D PCA space.
        '''
        print("Visualizing Velocity Distribution...")
        
        # 1. Convert tensors to numpy.
        x_list_np = [x.detach().cpu().numpy() for x in curr_x_list]
        v_list_np = [v.detach().cpu().numpy() for v in curr_v_list]
        
        # 2. Fit a shared PCA space.
        all_x = np.concatenate(x_list_np, axis=0)
        all_v = np.concatenate(v_list_np, axis=0)
        
        total_dim = all_x.shape[1]
        
        if total_dim > 2:
            pca = PCA(n_components=2)
            pca.fit(all_x)
            
            # A. Transform positions.
            all_x_2d = pca.transform(all_x)
            
            # B. Project velocities.
            all_v_2d = np.dot(all_v, pca.components_.T)
        else:
            # Use the original coordinates when already low-dimensional.
            if total_dim == 1:
                # Pad 1D data to 2D.
                all_x_2d = np.hstack([all_x, np.zeros_like(all_x)])
                all_v_2d = np.hstack([all_v, np.zeros_like(all_v)])
            else:
                all_x_2d = all_x
                all_v_2d = all_v

        # Split reduced arrays back into per-step lists.
        x_list_2d = []
        v_list_2d = []
        start_idx = 0
        for x_np in x_list_np:
            end_idx = start_idx + x_np.shape[0]
            x_list_2d.append(all_x_2d[start_idx:end_idx])
            v_list_2d.append(all_v_2d[start_idx:end_idx])
            start_idx = end_idx

        # 3. Start plotting.
        fig, ax = plt.subplots(figsize=(12, 10))
        
        # Time-based colormap.
        if hasattr(self, 'all_timesteps_list'):
            timesteps = self.all_timesteps_list
        else:
            timesteps = list(range(len(curr_x_list)))
            
        num_timesteps = len(timesteps)
        cmap = cm.get_cmap('viridis', num_timesteps)

        # Plot each time step.
        for t in range(num_timesteps):
            points = x_list_2d[t]   # Current positions [N, 2]
            velocities = v_list_2d[t] # Current velocities [N, 2]
            
            color = cmap(t)
            
            # A. Plot particle positions.
            ax.scatter(points[:, 0], points[:, 1], 
                    color=color, 
                    s=15, 
                    alpha=0.6, 
                    edgecolors='none',
                label=f'T={timesteps[t]:.2f}' if num_timesteps <= 10 else None) # Show all labels only for small T.

            # B. Plot velocity arrows.
            q = ax.quiver(points[:, 0], points[:, 1], 
                        velocities[:, 0], velocities[:, 1],
                        color=color,
                        angles='xy', scale_units='xy', scale=arrow_scale,
                        width=0.0025, 
                        headwidth=3, 
                        headlength=4,
                        alpha=0.8)

        # 4. Final styling.
        ax.set_title(f"Velocity Field Visualization (PCA 2D)")
        ax.set_xlabel("PCA Dim 1")
        ax.set_ylabel("PCA Dim 2")
        
        # Show only a small summary legend.
        if num_timesteps > 1:
            # Build a simple legend from scatter colors.
            from matplotlib.lines import Line2D
            legend_indices = [0, num_timesteps//2, num_timesteps-1]
            custom_lines = [Line2D([0], [0], marker='o', color='w', markerfacecolor=cmap(i), markersize=8) for i in legend_indices]
            custom_labels = [f'T={timesteps[i]:.2f}' for i in legend_indices]
            ax.legend(custom_lines, custom_labels, loc='best', title="Time")
        
        ax.grid(True, linestyle='--', alpha=0.3)
        ax.autoscale()
        
        plt.tight_layout()
        plt.savefig(save_name, dpi=300)
        plt.close()
        print(f"Velocity visualization saved to {save_name}")


