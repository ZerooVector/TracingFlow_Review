import numpy as np 
import torch 
from config import Config
import pandas as pd 
    


class SimLineage():
    def __init__(self):
        self.csv_path = "datasets/Lineage_Simulation.csv"
        self.df = pd.read_csv(self.csv_path)
        self.cfg = Config()
        self.time_steps = np.array([0.00, 1.00, 2.00, 3, 4])
        self.max_time = np.max(self.time_steps)

    def get_certain_time_data(self, t, enable_label=False):
        if not enable_label:
            return self.df[self.df["samples"] == t].iloc[:,1:-1].values
        else :
            return self.df[self.df["samples"] == t].iloc[:,1:-1].values, self.df[self.df["samples"] == t].iloc[:,-1].values
        
    
    def sample_batch(self, x, batch_size, enable_label=False, label=None):
        sample_len = min(batch_size, len(x))
        indices = torch.randperm(len(x))[:sample_len]
        

        idx_np = indices.numpy()
        if not enable_label:
            return torch.tensor(x[idx_np], dtype=torch.float32)
        else:
            return torch.tensor(x[idx_np], dtype=torch.float32), torch.tensor(label[idx_np])
    
    def sample_particles_batch(self, batch_size, enable_label=False):
        particles_dict = {}
        labels_dict = {}
        if not enable_label:
            for time in self.time_steps:
                this_batch = self.sample_batch(self.get_certain_time_data(time), batch_size)
                particles_dict[time] = this_batch.to(self.cfg.device)
            return particles_dict
        else:
            for time in self.time_steps:
                all_data, all_label = self.get_certain_time_data(time, enable_label)
                this_batch_data, this_batch_label = self.sample_batch(all_data, batch_size, enable_label, all_label)
                particles_dict[time] = this_batch_data.to(self.cfg.device)
                labels_dict[time] = this_batch_label.to(self.cfg.device)
            return particles_dict, labels_dict

    
    def get_all_particles_batch(self, enable_label=False):
        particles_dict = {}
        labels_dict = {}
        if not enable_label:
            for time in self.time_steps:
                this_batch = torch.tensor(self.get_certain_time_data(time), dtype=torch.float32)
                particles_dict[time] = this_batch.to(self.cfg.device)
            return particles_dict
        else:
            for time in self.time_steps:
                all_data, all_label = self.get_certain_time_data(time, enable_label)
                this_batch_data = torch.tensor(all_data, dtype=torch.float32)
                this_batch_label = torch.tensor(all_label)
                particles_dict[time] = this_batch_data.to(self.cfg.device)
                labels_dict[time] = this_batch_label.to(self.cfg.device)
            return particles_dict, labels_dict
        



class SimLineage3D():
    def __init__(self):
        self.csv_path = "datasets/SimLineage3D.csv"
        self.df = pd.read_csv(self.csv_path)
        self.cfg = Config()
        self.time_steps = np.array([0.00, 1.00, 2.00,])
        self.max_time = np.max(self.time_steps)

    def get_certain_time_data(self, t, enable_label=False):
        if not enable_label:
            return self.df[self.df["time"] == t][["x1", "x2","x3"]].values
        else :
            return self.df[self.df["time"] == t].iloc[:,1:-1].values, self.df[self.df["time"] == t].iloc[:,-1].values
        
    
    def sample_batch(self, x, batch_size, enable_label=False, label=None):
        sample_len = min(batch_size, len(x))
        indices = torch.randperm(len(x))[:sample_len]
        

        idx_np = indices.numpy()
        if not enable_label:
            return torch.tensor(x[idx_np], dtype=torch.float32)
        else:
            return torch.tensor(x[idx_np], dtype=torch.float32), torch.tensor(label[idx_np])
    
    def sample_particles_batch(self, batch_size, enable_label=False):
        particles_dict = {}
        labels_dict = {}
        if not enable_label:
            for time in self.time_steps:
                this_batch = self.sample_batch(self.get_certain_time_data(time), batch_size)
                particles_dict[time] = this_batch.to(self.cfg.device)
            return particles_dict
        else:
            for time in self.time_steps:
                all_data, all_label = self.get_certain_time_data(time, enable_label)
                this_batch_data, this_batch_label = self.sample_batch(all_data, batch_size, enable_label, all_label)
                particles_dict[time] = this_batch_data.to(self.cfg.device)
                labels_dict[time] = this_batch_label.to(self.cfg.device)
            return particles_dict, labels_dict

    
    def get_all_particles_batch(self, enable_label=False):
        particles_dict = {}
        labels_dict = {}
        if not enable_label:
            for time in self.time_steps:
                this_batch = torch.tensor(self.get_certain_time_data(time), dtype=torch.float32)
                particles_dict[time] = this_batch.to(self.cfg.device)
            return particles_dict
        else:
            for time in self.time_steps:
                all_data, all_label = self.get_certain_time_data(time, enable_label)
                this_batch_data = torch.tensor(all_data, dtype=torch.float32)
                this_batch_label = torch.tensor(all_label)
                particles_dict[time] = this_batch_data.to(self.cfg.device)
                labels_dict[time] = this_batch_label.to(self.cfg.device)
            return particles_dict, labels_dict
        


class Cite5D():
    def __init__(self):
        self.csv_path = "datasets/cite_5d.csv"
        self.df = pd.read_csv(self.csv_path)
        self.cfg = Config()
        self.time_steps = np.array([0.00, 1.00, 2.00, 3,])
        self.max_time = np.max(self.time_steps)

    def get_certain_time_data(self, t, enable_label=False):
        if not enable_label:
            return self.df[self.df["samples"] == t].iloc[:,1:-1].values
        else :
            return self.df[self.df["samples"] == t].iloc[:,1:-1].values, self.df[self.df["samples"] == t].iloc[:,-1].values
        
    
    def sample_batch(self, x, batch_size, enable_label=False, label=None):
        sample_len = min(batch_size, len(x))
        indices = torch.randperm(len(x))[:sample_len]
        

        idx_np = indices.numpy()
        if not enable_label:
            return torch.tensor(x[idx_np], dtype=torch.float32)
        else:
            return torch.tensor(x[idx_np], dtype=torch.float32), torch.tensor(label[idx_np])
    
    def sample_particles_batch(self, batch_size, enable_label=False):
        particles_dict = {}
        labels_dict = {}
        if not enable_label:
            for time in self.time_steps:
                this_batch = self.sample_batch(self.get_certain_time_data(time), batch_size)
                particles_dict[time] = this_batch.to(self.cfg.device)
            return particles_dict
        else:
            for time in self.time_steps:
                all_data, all_label = self.get_certain_time_data(time, enable_label)
                this_batch_data, this_batch_label = self.sample_batch(all_data, batch_size, enable_label, all_label)
                particles_dict[time] = this_batch_data.to(self.cfg.device)
                labels_dict[time] = this_batch_label.to(self.cfg.device)
            return particles_dict, labels_dict

    
    def get_all_particles_batch(self, enable_label=False):
        particles_dict = {}
        labels_dict = {}
        if not enable_label:
            for time in self.time_steps:
                this_batch = torch.tensor(self.get_certain_time_data(time), dtype=torch.float32)
                particles_dict[time] = this_batch.to(self.cfg.device)
            return particles_dict
        else:
            for time in self.time_steps:
                all_data, all_label = self.get_certain_time_data(time, enable_label)
                this_batch_data = torch.tensor(all_data, dtype=torch.float32)
                this_batch_label = torch.tensor(all_label)
                particles_dict[time] = this_batch_data.to(self.cfg.device)
                labels_dict[time] = this_batch_label.to(self.cfg.device)
            return particles_dict, labels_dict
        


class Cite100D():
    def __init__(self):
        self.csv_path = "datasets/cite.csv"
        self.df = pd.read_csv(self.csv_path)
        self.cfg = Config()
        self.time_steps = np.array([0.00, 1.00, 2.00, 3,])
        self.max_time = np.max(self.time_steps)

    def get_certain_time_data(self, t, enable_label=False):
        if not enable_label:
            return self.df[self.df["samples"] == t].iloc[:,1:-1].values
        else :
            return self.df[self.df["samples"] == t].iloc[:,1:-1].values, self.df[self.df["samples"] == t].iloc[:,-1].values
        
    
    def sample_batch(self, x, batch_size, enable_label=False, label=None):
        sample_len = min(batch_size, len(x))
        indices = torch.randperm(len(x))[:sample_len]
        

        idx_np = indices.numpy()
        if not enable_label:
            return torch.tensor(x[idx_np], dtype=torch.float32)
        else:
            return torch.tensor(x[idx_np], dtype=torch.float32), torch.tensor(label[idx_np])
    
    def sample_particles_batch(self, batch_size, enable_label=False):
        particles_dict = {}
        labels_dict = {}
        if not enable_label:
            for time in self.time_steps:
                this_batch = self.sample_batch(self.get_certain_time_data(time), batch_size)
                particles_dict[time] = this_batch.to(self.cfg.device)
            return particles_dict
        else:
            for time in self.time_steps:
                all_data, all_label = self.get_certain_time_data(time, enable_label)
                this_batch_data, this_batch_label = self.sample_batch(all_data, batch_size, enable_label, all_label)
                particles_dict[time] = this_batch_data.to(self.cfg.device)
                labels_dict[time] = this_batch_label.to(self.cfg.device)
            return particles_dict, labels_dict

    
    def get_all_particles_batch(self, enable_label=False):
        particles_dict = {}
        labels_dict = {}
        if not enable_label:
            for time in self.time_steps:
                this_batch = torch.tensor(self.get_certain_time_data(time), dtype=torch.float32)
                particles_dict[time] = this_batch.to(self.cfg.device)
            return particles_dict
        else:
            for time in self.time_steps:
                all_data, all_label = self.get_certain_time_data(time, enable_label)
                this_batch_data = torch.tensor(all_data, dtype=torch.float32)
                this_batch_label = torch.tensor(all_label)
                particles_dict[time] = this_batch_data.to(self.cfg.device)
                labels_dict[time] = this_batch_label.to(self.cfg.device)
            return particles_dict, labels_dict
        

class RealLineage():
    def __init__(self):
        self.csv_path = "datasets/Real_Lineage.csv"
        self.df = pd.read_csv(self.csv_path)
        self.cfg = Config()
        self.time_steps = np.array([0.00, 1.00, 2.00,])
        self.max_time = np.max(self.time_steps)

    def get_certain_time_data(self, t, enable_label=False):
        if not enable_label:
            return self.df[self.df["samples"] == t].iloc[:,1:-1].values
        else :
            return self.df[self.df["samples"] == t].iloc[:,1:-1].values, self.df[self.df["samples"] == t].iloc[:,-1].values
        
    
    def sample_batch(self, x, batch_size, enable_label=False, label=None):
        sample_len = min(batch_size, len(x))
        indices = torch.randperm(len(x))[:sample_len]
        

        idx_np = indices.numpy()
        if not enable_label:
            return torch.tensor(x[idx_np], dtype=torch.float32)
        else:
            return torch.tensor(x[idx_np], dtype=torch.float32), torch.tensor(label[idx_np])
    
    def sample_particles_batch(self, batch_size, enable_label=False):
        particles_dict = {}
        labels_dict = {}
        if not enable_label:
            for time in self.time_steps:
                this_batch = self.sample_batch(self.get_certain_time_data(time), batch_size)
                particles_dict[time] = this_batch.to(self.cfg.device)
            return particles_dict
        else:
            for time in self.time_steps:
                all_data, all_label = self.get_certain_time_data(time, enable_label)
                this_batch_data, this_batch_label = self.sample_batch(all_data, batch_size, enable_label, all_label)
                particles_dict[time] = this_batch_data.to(self.cfg.device)
                labels_dict[time] = this_batch_label.to(self.cfg.device)
            return particles_dict, labels_dict

    
    def get_all_particles_batch(self, enable_label=False):
        particles_dict = {}
        labels_dict = {}
        if not enable_label:
            for time in self.time_steps:
                this_batch = torch.tensor(self.get_certain_time_data(time), dtype=torch.float32)
                particles_dict[time] = this_batch.to(self.cfg.device)
            return particles_dict
        else:
            for time in self.time_steps:
                all_data, all_label = self.get_certain_time_data(time, enable_label)
                this_batch_data = torch.tensor(all_data, dtype=torch.float32)
                this_batch_label = torch.tensor(all_label)
                particles_dict[time] = this_batch_data.to(self.cfg.device)
                labels_dict[time] = this_batch_label.to(self.cfg.device)
            return particles_dict, labels_dict



class Cite5D_wo_1():
    def __init__(self):
        self.csv_path = "datasets/cite_5d.csv"
        self.df = pd.read_csv(self.csv_path)
        self.cfg = Config()
        self.time_steps = np.array([0.00, 2.00, 3,])
        self.max_time = np.max(self.time_steps)

    def get_certain_time_data(self, t, enable_label=False):
        if not enable_label:
            return self.df[self.df["samples"] == t].iloc[:,1:-1].values
        else :
            return self.df[self.df["samples"] == t].iloc[:,1:-1].values, self.df[self.df["samples"] == t].iloc[:,-1].values
        
    
    def sample_batch(self, x, batch_size, enable_label=False, label=None):
        sample_len = min(batch_size, len(x))
        indices = torch.randperm(len(x))[:sample_len]
        

        idx_np = indices.numpy()
        if not enable_label:
            return torch.tensor(x[idx_np], dtype=torch.float32)
        else:
            return torch.tensor(x[idx_np], dtype=torch.float32), torch.tensor(label[idx_np])
    
    def sample_particles_batch(self, batch_size, enable_label=False):
        particles_dict = {}
        labels_dict = {}
        if not enable_label:
            for time in self.time_steps:
                this_batch = self.sample_batch(self.get_certain_time_data(time), batch_size)
                particles_dict[time] = this_batch.to(self.cfg.device)
            return particles_dict
        else:
            for time in self.time_steps:
                all_data, all_label = self.get_certain_time_data(time, enable_label)
                this_batch_data, this_batch_label = self.sample_batch(all_data, batch_size, enable_label, all_label)
                particles_dict[time] = this_batch_data.to(self.cfg.device)
                labels_dict[time] = this_batch_label.to(self.cfg.device)
            return particles_dict, labels_dict

    
    def get_all_particles_batch(self, enable_label=False):
        particles_dict = {}
        labels_dict = {}
        if not enable_label:
            for time in self.time_steps:
                this_batch = torch.tensor(self.get_certain_time_data(time), dtype=torch.float32)
                particles_dict[time] = this_batch.to(self.cfg.device)
            return particles_dict
        else:
            for time in self.time_steps:
                all_data, all_label = self.get_certain_time_data(time, enable_label)
                this_batch_data = torch.tensor(all_data, dtype=torch.float32)
                this_batch_label = torch.tensor(all_label)
                particles_dict[time] = this_batch_data.to(self.cfg.device)
                labels_dict[time] = this_batch_label.to(self.cfg.device)
            return particles_dict, labels_dict
        

class Cite5D_wo_2():
    def __init__(self):
        self.csv_path = "datasets/cite_5d.csv"
        self.df = pd.read_csv(self.csv_path)
        self.cfg = Config()
        self.time_steps = np.array([0.00, 1.00, 3,])
        self.max_time = np.max(self.time_steps)

    def get_certain_time_data(self, t, enable_label=False):
        if not enable_label:
            return self.df[self.df["samples"] == t].iloc[:,1:-1].values
        else :
            return self.df[self.df["samples"] == t].iloc[:,1:-1].values, self.df[self.df["samples"] == t].iloc[:,-1].values
        
    
    def sample_batch(self, x, batch_size, enable_label=False, label=None):
        sample_len = min(batch_size, len(x))
        indices = torch.randperm(len(x))[:sample_len]
        

        idx_np = indices.numpy()
        if not enable_label:
            return torch.tensor(x[idx_np], dtype=torch.float32)
        else:
            return torch.tensor(x[idx_np], dtype=torch.float32), torch.tensor(label[idx_np])
    
    def sample_particles_batch(self, batch_size, enable_label=False):
        particles_dict = {}
        labels_dict = {}
        if not enable_label:
            for time in self.time_steps:
                this_batch = self.sample_batch(self.get_certain_time_data(time), batch_size)
                particles_dict[time] = this_batch.to(self.cfg.device)
            return particles_dict
        else:
            for time in self.time_steps:
                all_data, all_label = self.get_certain_time_data(time, enable_label)
                this_batch_data, this_batch_label = self.sample_batch(all_data, batch_size, enable_label, all_label)
                particles_dict[time] = this_batch_data.to(self.cfg.device)
                labels_dict[time] = this_batch_label.to(self.cfg.device)
            return particles_dict, labels_dict

    
    def get_all_particles_batch(self, enable_label=False):
        particles_dict = {}
        labels_dict = {}
        if not enable_label:
            for time in self.time_steps:
                this_batch = torch.tensor(self.get_certain_time_data(time), dtype=torch.float32)
                particles_dict[time] = this_batch.to(self.cfg.device)
            return particles_dict
        else:
            for time in self.time_steps:
                all_data, all_label = self.get_certain_time_data(time, enable_label)
                this_batch_data = torch.tensor(all_data, dtype=torch.float32)
                this_batch_label = torch.tensor(all_label)
                particles_dict[time] = this_batch_data.to(self.cfg.device)
                labels_dict[time] = this_batch_label.to(self.cfg.device)
            return particles_dict, labels_dict
        

class Cite5D_wo_3():
    def __init__(self):
        self.csv_path = "datasets/cite_5d.csv"
        self.df = pd.read_csv(self.csv_path)
        self.cfg = Config()
        self.time_steps = np.array([0.00, 1.00, 2,])
        self.max_time = np.max(self.time_steps)

    def get_certain_time_data(self, t, enable_label=False):
        if not enable_label:
            return self.df[self.df["samples"] == t].iloc[:,1:-1].values
        else :
            return self.df[self.df["samples"] == t].iloc[:,1:-1].values, self.df[self.df["samples"] == t].iloc[:,-1].values
        
    
    def sample_batch(self, x, batch_size, enable_label=False, label=None):
        sample_len = min(batch_size, len(x))
        indices = torch.randperm(len(x))[:sample_len]
        

        idx_np = indices.numpy()
        if not enable_label:
            return torch.tensor(x[idx_np], dtype=torch.float32)
        else:
            return torch.tensor(x[idx_np], dtype=torch.float32), torch.tensor(label[idx_np])
    
    def sample_particles_batch(self, batch_size, enable_label=False):
        particles_dict = {}
        labels_dict = {}
        if not enable_label:
            for time in self.time_steps:
                this_batch = self.sample_batch(self.get_certain_time_data(time), batch_size)
                particles_dict[time] = this_batch.to(self.cfg.device)
            return particles_dict
        else:
            for time in self.time_steps:
                all_data, all_label = self.get_certain_time_data(time, enable_label)
                this_batch_data, this_batch_label = self.sample_batch(all_data, batch_size, enable_label, all_label)
                particles_dict[time] = this_batch_data.to(self.cfg.device)
                labels_dict[time] = this_batch_label.to(self.cfg.device)
            return particles_dict, labels_dict

    
    def get_all_particles_batch(self, enable_label=False):
        particles_dict = {}
        labels_dict = {}
        if not enable_label:
            for time in self.time_steps:
                this_batch = torch.tensor(self.get_certain_time_data(time), dtype=torch.float32)
                particles_dict[time] = this_batch.to(self.cfg.device)
            return particles_dict
        else:
            for time in self.time_steps:
                all_data, all_label = self.get_certain_time_data(time, enable_label)
                this_batch_data = torch.tensor(all_data, dtype=torch.float32)
                this_batch_label = torch.tensor(all_label)
                particles_dict[time] = this_batch_data.to(self.cfg.device)
                labels_dict[time] = this_batch_label.to(self.cfg.device)
            return particles_dict, labels_dict
        

class EB5D():
    def __init__(self):
        self.csv_path = "datasets/eb_5d.csv"
        self.df = pd.read_csv(self.csv_path)
        self.cfg = Config()
        self.time_steps = np.array([0.00,1, 2.00, 3,4])
        self.max_time = np.max(self.time_steps)

    def get_certain_time_data(self, t, enable_label=False):
        if not enable_label:
            return self.df[self.df["samples"] == t].iloc[:,1:-1].values
        else :
            return self.df[self.df["samples"] == t].iloc[:,1:-1].values, self.df[self.df["samples"] == t].iloc[:,-1].values
        
    
    def sample_batch(self, x, batch_size, enable_label=False, label=None):
        sample_len = min(batch_size, len(x))
        indices = torch.randperm(len(x))[:sample_len]
        

        idx_np = indices.numpy()
        if not enable_label:
            return torch.tensor(x[idx_np], dtype=torch.float32)
        else:
            return torch.tensor(x[idx_np], dtype=torch.float32), torch.tensor(label[idx_np])
    
    def sample_particles_batch(self, batch_size, enable_label=False):
        particles_dict = {}
        labels_dict = {}
        if not enable_label:
            for time in self.time_steps:
                this_batch = self.sample_batch(self.get_certain_time_data(time), batch_size)
                particles_dict[time] = this_batch.to(self.cfg.device)
            return particles_dict
        else:
            for time in self.time_steps:
                all_data, all_label = self.get_certain_time_data(time, enable_label)
                this_batch_data, this_batch_label = self.sample_batch(all_data, batch_size, enable_label, all_label)
                particles_dict[time] = this_batch_data.to(self.cfg.device)
                labels_dict[time] = this_batch_label.to(self.cfg.device)
            return particles_dict, labels_dict

    
    def get_all_particles_batch(self, enable_label=False):
        particles_dict = {}
        labels_dict = {}
        if not enable_label:
            for time in self.time_steps:
                this_batch = torch.tensor(self.get_certain_time_data(time), dtype=torch.float32)
                particles_dict[time] = this_batch.to(self.cfg.device)
            return particles_dict
        else:
            for time in self.time_steps:
                all_data, all_label = self.get_certain_time_data(time, enable_label)
                this_batch_data = torch.tensor(all_data, dtype=torch.float32)
                this_batch_label = torch.tensor(all_label)
                particles_dict[time] = this_batch_data.to(self.cfg.device)
                labels_dict[time] = this_batch_label.to(self.cfg.device)
            return particles_dict, labels_dict



class EB5D_wo_1():
    def __init__(self):
        self.csv_path = "datasets/eb_5d.csv"
        self.df = pd.read_csv(self.csv_path)
        self.cfg = Config()
        self.time_steps = np.array([0.00, 2.00, 3,4])
        self.max_time = np.max(self.time_steps)

    def get_certain_time_data(self, t, enable_label=False):
        if not enable_label:
            return self.df[self.df["samples"] == t].iloc[:,1:-1].values
        else :
            return self.df[self.df["samples"] == t].iloc[:,1:-1].values, self.df[self.df["samples"] == t].iloc[:,-1].values
        
    
    def sample_batch(self, x, batch_size, enable_label=False, label=None):
        sample_len = min(batch_size, len(x))
        indices = torch.randperm(len(x))[:sample_len]
        

        idx_np = indices.numpy()
        if not enable_label:
            return torch.tensor(x[idx_np], dtype=torch.float32)
        else:
            return torch.tensor(x[idx_np], dtype=torch.float32), torch.tensor(label[idx_np])
    
    def sample_particles_batch(self, batch_size, enable_label=False):
        particles_dict = {}
        labels_dict = {}
        if not enable_label:
            for time in self.time_steps:
                this_batch = self.sample_batch(self.get_certain_time_data(time), batch_size)
                particles_dict[time] = this_batch.to(self.cfg.device)
            return particles_dict
        else:
            for time in self.time_steps:
                all_data, all_label = self.get_certain_time_data(time, enable_label)
                this_batch_data, this_batch_label = self.sample_batch(all_data, batch_size, enable_label, all_label)
                particles_dict[time] = this_batch_data.to(self.cfg.device)
                labels_dict[time] = this_batch_label.to(self.cfg.device)
            return particles_dict, labels_dict

    
    def get_all_particles_batch(self, enable_label=False):
        particles_dict = {}
        labels_dict = {}
        if not enable_label:
            for time in self.time_steps:
                this_batch = torch.tensor(self.get_certain_time_data(time), dtype=torch.float32)
                particles_dict[time] = this_batch.to(self.cfg.device)
            return particles_dict
        else:
            for time in self.time_steps:
                all_data, all_label = self.get_certain_time_data(time, enable_label)
                this_batch_data = torch.tensor(all_data, dtype=torch.float32)
                this_batch_label = torch.tensor(all_label)
                particles_dict[time] = this_batch_data.to(self.cfg.device)
                labels_dict[time] = this_batch_label.to(self.cfg.device)
            return particles_dict, labels_dict
        

class EB5D_wo_2():
    def __init__(self):
        self.csv_path = "datasets/eb_5d.csv"
        self.df = pd.read_csv(self.csv_path)
        self.cfg = Config()
        self.time_steps = np.array([0.00, 1.00, 3,4])
        self.max_time = np.max(self.time_steps)

    def get_certain_time_data(self, t, enable_label=False):
        if not enable_label:
            return self.df[self.df["samples"] == t].iloc[:,1:-1].values
        else :
            return self.df[self.df["samples"] == t].iloc[:,1:-1].values, self.df[self.df["samples"] == t].iloc[:,-1].values
        
    
    def sample_batch(self, x, batch_size, enable_label=False, label=None):
        sample_len = min(batch_size, len(x))
        indices = torch.randperm(len(x))[:sample_len]
        

        idx_np = indices.numpy()
        if not enable_label:
            return torch.tensor(x[idx_np], dtype=torch.float32)
        else:
            return torch.tensor(x[idx_np], dtype=torch.float32), torch.tensor(label[idx_np])
    
    def sample_particles_batch(self, batch_size, enable_label=False):
        particles_dict = {}
        labels_dict = {}
        if not enable_label:
            for time in self.time_steps:
                this_batch = self.sample_batch(self.get_certain_time_data(time), batch_size)
                particles_dict[time] = this_batch.to(self.cfg.device)
            return particles_dict
        else:
            for time in self.time_steps:
                all_data, all_label = self.get_certain_time_data(time, enable_label)
                this_batch_data, this_batch_label = self.sample_batch(all_data, batch_size, enable_label, all_label)
                particles_dict[time] = this_batch_data.to(self.cfg.device)
                labels_dict[time] = this_batch_label.to(self.cfg.device)
            return particles_dict, labels_dict

    
    def get_all_particles_batch(self, enable_label=False):
        particles_dict = {}
        labels_dict = {}
        if not enable_label:
            for time in self.time_steps:
                this_batch = torch.tensor(self.get_certain_time_data(time), dtype=torch.float32)
                particles_dict[time] = this_batch.to(self.cfg.device)
            return particles_dict
        else:
            for time in self.time_steps:
                all_data, all_label = self.get_certain_time_data(time, enable_label)
                this_batch_data = torch.tensor(all_data, dtype=torch.float32)
                this_batch_label = torch.tensor(all_label)
                particles_dict[time] = this_batch_data.to(self.cfg.device)
                labels_dict[time] = this_batch_label.to(self.cfg.device)
            return particles_dict, labels_dict
        

class EB5D_wo_3():
    def __init__(self):
        self.csv_path = "datasets/eb_5d.csv"
        self.df = pd.read_csv(self.csv_path)
        self.cfg = Config()
        self.time_steps = np.array([0.00, 1.00, 2,4])
        self.max_time = np.max(self.time_steps)

    def get_certain_time_data(self, t, enable_label=False):
        if not enable_label:
            return self.df[self.df["samples"] == t].iloc[:,1:-1].values
        else :
            return self.df[self.df["samples"] == t].iloc[:,1:-1].values, self.df[self.df["samples"] == t].iloc[:,-1].values
        
    
    def sample_batch(self, x, batch_size, enable_label=False, label=None):
        sample_len = min(batch_size, len(x))
        indices = torch.randperm(len(x))[:sample_len]
        

        idx_np = indices.numpy()
        if not enable_label:
            return torch.tensor(x[idx_np], dtype=torch.float32)
        else:
            return torch.tensor(x[idx_np], dtype=torch.float32), torch.tensor(label[idx_np])
    
    def sample_particles_batch(self, batch_size, enable_label=False):
        particles_dict = {}
        labels_dict = {}
        if not enable_label:
            for time in self.time_steps:
                this_batch = self.sample_batch(self.get_certain_time_data(time), batch_size)
                particles_dict[time] = this_batch.to(self.cfg.device)
            return particles_dict
        else:
            for time in self.time_steps:
                all_data, all_label = self.get_certain_time_data(time, enable_label)
                this_batch_data, this_batch_label = self.sample_batch(all_data, batch_size, enable_label, all_label)
                particles_dict[time] = this_batch_data.to(self.cfg.device)
                labels_dict[time] = this_batch_label.to(self.cfg.device)
            return particles_dict, labels_dict

    
    def get_all_particles_batch(self, enable_label=False):
        particles_dict = {}
        labels_dict = {}
        if not enable_label:
            for time in self.time_steps:
                this_batch = torch.tensor(self.get_certain_time_data(time), dtype=torch.float32)
                particles_dict[time] = this_batch.to(self.cfg.device)
            return particles_dict
        else:
            for time in self.time_steps:
                all_data, all_label = self.get_certain_time_data(time, enable_label)
                this_batch_data = torch.tensor(all_data, dtype=torch.float32)
                this_batch_label = torch.tensor(all_label)
                particles_dict[time] = this_batch_data.to(self.cfg.device)
                labels_dict[time] = this_batch_label.to(self.cfg.device)
            return particles_dict, labels_dict
        

class EB5D_wo_4():
    def __init__(self):
        self.csv_path = "datasets/eb_5d.csv"
        self.df = pd.read_csv(self.csv_path)
        self.cfg = Config()
        self.time_steps = np.array([0.00, 1.00, 2, 3])
        self.max_time = np.max(self.time_steps)

    def get_certain_time_data(self, t, enable_label=False):
        if not enable_label:
            return self.df[self.df["samples"] == t].iloc[:,1:-1].values
        else :
            return self.df[self.df["samples"] == t].iloc[:,1:-1].values, self.df[self.df["samples"] == t].iloc[:,-1].values
        
    
    def sample_batch(self, x, batch_size, enable_label=False, label=None):
        sample_len = min(batch_size, len(x))
        indices = torch.randperm(len(x))[:sample_len]
        

        idx_np = indices.numpy()
        if not enable_label:
            return torch.tensor(x[idx_np], dtype=torch.float32)
        else:
            return torch.tensor(x[idx_np], dtype=torch.float32), torch.tensor(label[idx_np])
    
    def sample_particles_batch(self, batch_size, enable_label=False):
        particles_dict = {}
        labels_dict = {}
        if not enable_label:
            for time in self.time_steps:
                this_batch = self.sample_batch(self.get_certain_time_data(time), batch_size)
                particles_dict[time] = this_batch.to(self.cfg.device)
            return particles_dict
        else:
            for time in self.time_steps:
                all_data, all_label = self.get_certain_time_data(time, enable_label)
                this_batch_data, this_batch_label = self.sample_batch(all_data, batch_size, enable_label, all_label)
                particles_dict[time] = this_batch_data.to(self.cfg.device)
                labels_dict[time] = this_batch_label.to(self.cfg.device)
            return particles_dict, labels_dict

    
    def get_all_particles_batch(self, enable_label=False):
        particles_dict = {}
        labels_dict = {}
        if not enable_label:
            for time in self.time_steps:
                this_batch = torch.tensor(self.get_certain_time_data(time), dtype=torch.float32)
                particles_dict[time] = this_batch.to(self.cfg.device)
            return particles_dict
        else:
            for time in self.time_steps:
                all_data, all_label = self.get_certain_time_data(time, enable_label)
                this_batch_data = torch.tensor(all_data, dtype=torch.float32)
                this_batch_label = torch.tensor(all_label)
                particles_dict[time] = this_batch_data.to(self.cfg.device)
                labels_dict[time] = this_batch_label.to(self.cfg.device)
            return particles_dict, labels_dict
        

class Gulf_data():
    def __init__(self):
        self.csv_path = "datasets/GoMvortex_data.csv"
        self.df = pd.read_csv(self.csv_path)
        self.cfg = Config()
        self.time_steps = np.array([0.00, 1.00, 2, 3, 4, 5 , 6, 7 ,8])
        self.max_time = np.max(self.time_steps)

    def get_certain_time_data(self, t, enable_label=False):
        if not enable_label:
            return self.df[self.df["samples"] == t].iloc[:,1:-1].values
        else :
            return self.df[self.df["samples"] == t].iloc[:,1:-1].values, self.df[self.df["samples"] == t].iloc[:,-1].values
        
    
    def sample_batch(self, x, batch_size, enable_label=False, label=None):
        sample_len = min(batch_size, len(x))
        indices = torch.randperm(len(x))[:sample_len]
        

        idx_np = indices.numpy()
        if not enable_label:
            return torch.tensor(x[idx_np], dtype=torch.float32)
        else:
            return torch.tensor(x[idx_np], dtype=torch.float32), torch.tensor(label[idx_np])
    
    def sample_particles_batch(self, batch_size, enable_label=False):
        particles_dict = {}
        labels_dict = {}
        if not enable_label:
            for time in self.time_steps:
                this_batch = self.sample_batch(self.get_certain_time_data(time), batch_size)
                particles_dict[time] = this_batch.to(self.cfg.device)
            return particles_dict
        else:
            for time in self.time_steps:
                all_data, all_label = self.get_certain_time_data(time, enable_label)
                this_batch_data, this_batch_label = self.sample_batch(all_data, batch_size, enable_label, all_label)
                particles_dict[time] = this_batch_data.to(self.cfg.device)
                labels_dict[time] = this_batch_label.to(self.cfg.device)
            return particles_dict, labels_dict

    
    def get_all_particles_batch(self, enable_label=False):
        particles_dict = {}
        labels_dict = {}
        if not enable_label:
            for time in self.time_steps:
                this_batch = torch.tensor(self.get_certain_time_data(time), dtype=torch.float32)
                particles_dict[time] = this_batch.to(self.cfg.device)
            return particles_dict
        else:
            for time in self.time_steps:
                all_data, all_label = self.get_certain_time_data(time, enable_label)
                this_batch_data = torch.tensor(all_data, dtype=torch.float32)
                this_batch_label = torch.tensor(all_label)
                particles_dict[time] = this_batch_data.to(self.cfg.device)
                labels_dict[time] = this_batch_label.to(self.cfg.device)
            return particles_dict, labels_dict
        


class Molecular_data():
    def __init__(self):
        self.csv_path = "datasets/molecular_data_flat.csv"
        self.df = pd.read_csv(self.csv_path)
        self.cfg = Config()
        self.time_steps = np.array([0.00, 1.00, 2])
        self.max_time = np.max(self.time_steps)

    def get_certain_time_data(self, t, enable_label=False):
        if not enable_label:
            return self.df[self.df["samples"] == t].iloc[:,1:-1].values
        else :
            return self.df[self.df["samples"] == t].iloc[:,1:-1].values, self.df[self.df["samples"] == t].iloc[:,-1].values
        
    
    def sample_batch(self, x, batch_size, enable_label=False, label=None):
        sample_len = min(batch_size, len(x))
        indices = torch.randperm(len(x))[:sample_len]
        

        idx_np = indices.numpy()
        if not enable_label:
            return torch.tensor(x[idx_np], dtype=torch.float32)
        else:
            return torch.tensor(x[idx_np], dtype=torch.float32), torch.tensor(label[idx_np])
    
    def sample_particles_batch(self, batch_size, enable_label=False):
        particles_dict = {}
        labels_dict = {}
        if not enable_label:
            for time in self.time_steps:
                this_batch = self.sample_batch(self.get_certain_time_data(time), batch_size)
                particles_dict[time] = this_batch.to(self.cfg.device)
            return particles_dict
        else:
            for time in self.time_steps:
                all_data, all_label = self.get_certain_time_data(time, enable_label)
                this_batch_data, this_batch_label = self.sample_batch(all_data, batch_size, enable_label, all_label)
                particles_dict[time] = this_batch_data.to(self.cfg.device)
                labels_dict[time] = this_batch_label.to(self.cfg.device)
            return particles_dict, labels_dict

    
    def get_all_particles_batch(self, enable_label=False):
        particles_dict = {}
        labels_dict = {}
        if not enable_label:
            for time in self.time_steps:
                this_batch = torch.tensor(self.get_certain_time_data(time), dtype=torch.float32)
                particles_dict[time] = this_batch.to(self.cfg.device)
            return particles_dict
        else:
            for time in self.time_steps:
                all_data, all_label = self.get_certain_time_data(time, enable_label)
                this_batch_data = torch.tensor(all_data, dtype=torch.float32)
                this_batch_label = torch.tensor(all_label)
                particles_dict[time] = this_batch_data.to(self.cfg.device)
                labels_dict[time] = this_batch_label.to(self.cfg.device)
            return particles_dict, labels_dict