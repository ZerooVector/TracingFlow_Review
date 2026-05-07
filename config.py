class Config:
    device = "cuda"
    minibatch_batchsize = 20086
    ot_reg = 1e-3
    traj_sample_num = 200000
    train_traj_sample_num = 2000
    train_net_batchsize = 1024
    velocity_max_iter = 5
    train_integrate_dt = 0.05
    network_fit_epochs = 5000
    ini_vel_lr = 2e-3
    acc_lr=2e-3 
    train_round = 1

    visualize_batchsize = 20000
    visualize_integrate_dt = 0.02

    extra_transport_cost = 25

    ot_batchsize = 114514

    checkpoints_path = "./checkpoints/"

