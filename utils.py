import numpy as np 
import pandas as pd  
import torch  



def save_keypoints(keypoints : torch.Tensor, filepath, initial_labels=None):
    """
    Save key points to the target path.
    """
    keypoints = keypoints.permute(1, 0, 2)
    keypoints =  keypoints[1:,:,:] 
    keypoints_np = keypoints.cpu().numpy()

    weight = np.ones_like(keypoints_np[:,:,0]) / keypoints_np.shape[1]

    np.save(filepath + "_position_time_1.npy", keypoints_np)
    np.save(filepath + "_weight_time_1.npy", weight)
    if initial_labels is not None:
        initial_labels_np = initial_labels.cpu().numpy()
        np.save(filepath + "_barcode_time_1.npy", initial_labels_np)
