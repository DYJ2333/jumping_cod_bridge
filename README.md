# Jumping CoD (Jumping Continuously over Discontinuities)

This repository contains the code for the paper ["Agile Continuous Jumping over Discontinuous Terrains"](https://yxyang.github.io/jumping_cod).

The main contents of the repo includes:

* The simulation environment to train the terrain-aware jumping controller.
* The code to deploy the trained controller to a real Unitree Go1 robot.
* Additional utilities to inspect robot logs and record data for real-to-sim study.

Please see our [read_the_docs](https://jumping-cod.readthedocs.io/en/latest/) site for detailed documentation.



*********************
modification: when using multiple_desk terrain for training, only use one terrain block, each robot example (num_envs) will be initialized on it; Increase the robot's trunk weight to 11+kg to consider the weight of loading; The centroid position was slightly shifted upwards, and centroid randomization and mass randomization were enabled; disable the random initializaton of gaps, fixed at 0.15m; Increase surface roughness by 25%.

training command:
python -m src.agents.ppo.train --load_checkpoint=logs/go1_single_jump/2025_11_23_16_14_41/model_4200.pt --num_envs=1024 --show_gui=False --use_gpu=True --terrain=multiple_desk

playing command: 
python -m src.agents.ppo.eval --logdir=logs/go1_single_jump/2025_11_27_13_48_22/model_5500.pt --num_ens=1 --show_gui=True --use_real_robot=False --save_traj=False --terrain=multiple_desk
