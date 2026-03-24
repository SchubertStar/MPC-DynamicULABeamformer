# %%

import matplotlib.pyplot as plt
import numpy as np
from controllers import MPCController
from models import ULAModeld
from utils import *
from utilsMPC import *

# SUMMARY: Basic simulation loop to test MPC regulation to a static target.
# Initializes the LTI kinematic model and MPC, runs the loop, and plots histories.

# --- Setup ---
dt = 0.01
time_end = 10
time_steps = int(time_end / dt)
t_vec = np.linspace(0, time_end, time_steps)

# System and Constraints
model = ULAModeld(dt)
u_max = 3  # Max acceleration limit
pos_bounds = [-2.5, 2.5, 0.0, 5.0]  # [x_min, x_max, y_min, y_max]

# MPC Tuning
N = 15  # Prediction horizon
Q = np.diag([100.0, 1.0, 100.0, 1.0])  # State Penalty
R = np.diag([0.1, 0.1])  # Control Effort Penalty

mpc = MPCController(model, N, Q, R, u_max, pos_bounds)

# Gmin, gmin = compute_mpi_set(
#     mpc.Ad,
#     mpc.Bd,
#     mpc.Q,
#     mpc.R,
#     mpc.D,
#     mpc.c_lb,
#     mpc.c_ub,
#     mpc.u_lb,
#     mpc.u_ub,
# )
# mpc.set_terminal_set(Gmin, gmin)

# Trajectory Generation

target_pos = np.array([1.5, 2.5])  # Static target for initial testing
target_pos_MPCtext = np.array([-2, 2])
traj_gen = TrajectoryGenerator(target_pos, t_vec)

speed = 1  # Speed of the target's movement
traj_gen = TrajectoryGenerator(target_pos, t_vec)
traj_gen_mpc = TrajectoryGenerator(target_pos_MPCtext, t_vec)

# target_trajectory = traj_gen.generate_linear(speed=[-0.05, 0])
# target_trajectory = traj_gen.generate_circular(radius=2, speed=1)
# target_trajectory = traj_gen.generate_square(side_length=3, speed=1.1)
# target_trajectory = traj_gen.generate_figure_eight(radius=2, speed=2)
# target_trajectory = traj_gen.generate_random_walk(step_size=0.1)
target_trajectory = traj_gen_mpc.generate_mpc_text_trajectory(scale=1.34, num_points=time_steps)

target_steps = target_trajectory.shape[0]
t_target = np.linspace(t_vec[0], t_vec[-1], target_steps)

# true_trajectory = traj_gen.add_random_sidequest(target_trajectory, noise_std=0.01, sidequest_prob=0.1)
# true_trajectory = traj_gen.add_randomness(target_trajectory, noise_std=0.01)

# Logging
x_hist = np.zeros((time_steps, 4))
u_hist = np.zeros((time_steps, 2))

# --- Simulation Loop ---
for i in range(time_steps):
    # Grab current state: [px, vx, py, vy]
    current_state = model.x.copy()

    xN_pred = np.zeros((N, 2))
    for j in range(N):
        idx = min(i + j, target_steps - 1)
        xN_pred[j, :] = target_trajectory[idx, :]

    u = mpc.compute(xN_pred, current_state)

    u_hist[i, :] = u
    x_hist[i, :] = model.update(u)

# --- Plotting ---
fig, axs = plt.subplots(2, 1, figsize=(8, 8))

# Positions
axs[0].plot(t_vec, x_hist[:, 0], label="px")
axs[0].plot(t_vec, x_hist[:, 2], label="py")
# # For fixed target, plot horizontal lines.
# axs[0].axhline(target_pos[0], color='blue', linestyle='--', alpha=0.5, label='px (Target)')
# axs[0].axhline(target_pos[1], color='orange', linestyle='--', alpha=0.5, label='py (Target)')
# For dynamic target, plot the trajectory.
axs[0].plot(
    t_target,
    target_trajectory[:, 0],
    color="blue",
    linestyle="--",
    alpha=0.5,
    label="px (Target)",
)
axs[0].plot(
    t_target,
    target_trajectory[:, 1],
    color="orange",
    linestyle="--",
    alpha=0.5,
    label="py (Target)",
)
axs[0].set_ylabel("Position (m)")
axs[0].set_title("MPC")
axs[0].legend()
axs[0].grid(True)

# Control Inputs
axs[1].plot(t_vec, u_hist[:, 0], label="ux (ax)")
axs[1].plot(t_vec, u_hist[:, 1], label="uy (ay)")
axs[1].axhline(u_max, color="red", linestyle="--", alpha=0.5, label="Constraint")
axs[1].axhline(-u_max, color="red", linestyle="--", alpha=0.5)
axs[1].set_ylabel("Acceleration (m/s²)")
axs[1].set_xlabel("Time (s)")
axs[1].legend()
axs[1].grid(True)

plt.tight_layout()
plt.show()

# TO ADD:
# - Implement a Kalman Filter for state estimation and test MPC performance with noisy measurements.
# - Acoustic metrics tracking: Compute and plot target pressure and PSLL over time to see how they evolve as the MPC tracks the target.
# - Animation for MPC
# - 2D Trajectory tracking plot (x vs y) to visualize the path of the target and the MPC's response in the spatial plane.

#%%

