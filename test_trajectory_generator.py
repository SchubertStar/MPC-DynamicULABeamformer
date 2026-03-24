# %%

import matplotlib.pyplot as plt
import numpy as np
from utils import TrajectoryGenerator

t_vec = np.linspace(0, 20, 400)
initpos = [0, 2.5]
initposMPC = [-2, 2]
traj_gen = TrajectoryGenerator(initpos, t_vec)
traj_gen_mpc = TrajectoryGenerator(initposMPC, t_vec)

# traj = traj_gen.generate_linear(speed=[-0.05, 0])
# traj = traj_gen.generate_circular(radius=2, speed=1)
# traj = traj_gen.generate_square(side_length=3, speed=1.1)
# traj = traj_gen.generate_figure_eight(radius=2, speed=2)
# traj = traj_gen.generate_random_walk(step_size=0.1)
traj = traj_gen_mpc.generate_mpc_text_trajectory(scale=1.34, num_points=t_vec.size)

trajnoise = traj_gen.add_randomness(traj, noise_std=0.005)
trajsq = traj_gen.add_random_sidequest(traj, noise_std=0.005, sidequest_prob=0.05)

trajsqn = traj_gen.add_random_sidequest(trajnoise, noise_std=0.005, sidequest_prob=0.05)

fig, axes = plt.subplots(figsize=(12, 9))

# XY paths
# axes.plot(traj[:, 0], traj[:, 1], label="Target Trajectory", color="blue")
# axes.plot(trajnoise[:, 0], trajnoise[:, 1], label="Noisy Trajectory", color="red", alpha=0.7)
# axes.plot(trajsq[:, 0], trajsq[:, 1], label="Trajectory with Sidequests", color="green", alpha=0.7)
axes.plot(
    trajsqn[:, 0],
    trajsqn[:, 1],
    label="Noisy Trajectory with Sidequests",
    color="purple",
    alpha=0.7,
)
axes.set_title("Trajectories in XY")
axes.set_xlabel("X")
axes.set_ylabel("Y")
axes.set_xlim((-2.5, 2.5))
axes.set_ylim((0, 5))
axes.set_aspect("equal", adjustable="box")
axes.grid(True, alpha=0.3)
axes.legend()

plt.tight_layout()
plt.show()
