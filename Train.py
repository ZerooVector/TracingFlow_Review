import numpy as np  
import pandas as pd 
import torch 
from tracingflow import TracingFlow
from dataset import SimLineage
from models import InitialVelocityNet,AccelerationNet
from utils import save_keypoints

if __name__ == "__main__":
    my_dataset = SimLineage()
    dim = 2
    my_ini_vel_net = InitialVelocityNet(dim=2)
    my_acc_net = AccelerationNet(dim=2)

    my_tf = TracingFlow(my_dataset, my_ini_vel_net, my_acc_net)
    # my_tf.load_vel_acc_model("ini_vel_SimLineage_TF.pth","acc_SimLineage_TF.pth")
    my_tf.train_tracing_flow("SimLineage_TF", enable_label=False)
    traj, times, keypoints, initial_labels = my_tf.generate_trajectory(enable_label=False)
    print(keypoints.shape)
    # print(initial_labels.shape)
    my_tf.plot_trajectory_and_keys(traj, times, keypoints, enable_label=False, initial_labels=initial_labels, save_name="SimLineage_TF")
    save_keypoints(keypoints, "output_data/SimLineage_TF")
