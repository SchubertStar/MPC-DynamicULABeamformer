# %%

# Possible extension: Distributed LTV MPC where we partition the array into sub-arrays,
# each with its own local MPC controller. The local controllers coordinate to achieve
# the global objective while reducing computational load.

# Not finished yet - need to implement solve_condensed_mpc_ltv() and test the full loop.

import matplotlib.pyplot as plt
import numpy as np
from controllers import MPCController
from models import ULAModelAL
from utils import *
from utilsMPC import *

# --- Simulation Setup ---
dt = 0.1
time_end = 20
time_steps = int(time_end / dt)
t_vec = np.linspace(0, time_end, time_steps)

# Hardware & Acoustic Parameters
msr = 2.0
N_elements = 256
spacing = 0.0004
frequency = 40000.0
c = 343.0
k = 2 * np.pi / (c / frequency)

ula_x = np.linspace(-N_elements / 2 * spacing, N_elements / 2 * spacing, N_elements)
ula_y = np.zeros_like(ula_x)

# Trajectory Generation
target_pos = np.array([1.5, 2.5])  # Static target for initial testing
target_pos_MPCtext = np.array([-2, 2])
traj_gen = TrajectoryGenerator(target_pos, t_vec)

speed = 1  # Speed of the target's movement
traj_gen = TrajectoryGenerator(target_pos, t_vec)
traj_gen_mpc = TrajectoryGenerator(target_pos_MPCtext, t_vec)

# target_trajectory = traj_gen.generate_linear(speed_mps=0.05, direction=[-1, 0])
# target_trajectory = traj_gen.generate_circular(speed_mps=0.5, radius=2.0)
# target_trajectory = traj_gen.generate_square(side_length=3, speed=1.1)
# target_trajectory = traj_gen.generate_figure_eight(speed_mps=0.5, radius=2.0)
# target_trajectory = traj_gen.generate_random_walk(step_size=0.1)
target_trajectory = traj_gen_mpc.generate_mpc_text_trajectory(speed_mps=0.5, scale=1.34)

target_steps = target_trajectory.shape[0]
t_target = np.linspace(t_vec[0], t_vec[-1], target_steps)

# true_trajectory = traj_gen.add_random_sidequest(target_trajectory, noise_std=0.01, sidequest_prob=0.1)
# true_trajectory = traj_gen.add_randomness(target_trajectory, noise_std=0.01)

# System and Constraints
model = ULAModelAL(ula_x, ula_y, k)
pos_bounds = [-2.5, 2.5, 0.0, 5.0]  # [x_min, x_max, y_min, y_max]

# MPC Tuning
N = 1000  # Prediction horizon
Q = np.diag([100.0, 1.0, 100.0, 1.0])  # State Penalty
R = np.diag([0.1, 0.1])  # Control Effort Penalty

mpc = MPCController(model, dt, N, Q, R, msr, pos_bounds)

# --- LTV MPC Execution Loop ---
for i in range(time_steps - N):
    current_state = model.get_position()

    # 1. Extract the N-step future reference sequence
    ref_slice = target_trajectory[i : i + N + 1]
    x_ref_seq = ref_slice.flatten()

    # 2. Generate B_seq by linearizing along the future reference trajectory
    B_seq = []
    for j in range(N):
        # Calculate B_j at the upcoming target coordinate
        B_j = model._compute_jacobian(ref_slice[j])
        B_seq.append(B_j)

    # 3. Solve LTV MPC
    # Note: R is now a 256x256 matrix penalizing the individual phase shifts
    x_bar, u_bar = solve_condensed_mpc_ltv(
        x0=current_state,
        A=model.A,
        B_seq=B_seq,
        Q=Q,
        R=R,
        P=P,
        N=N,
        u_lb=-msr,
        u_ub=msr,
        x_ref_seq=x_ref_seq,
    )

    # 4. Apply optimal 256-dimensional phase shift input
    if u_bar is not None:
        delta_phi_optimal = u_bar[0, :]
        model.update(delta_phi_optimal)
    else:
        print(f"QP Infeasible at step {i}")
        break

# %%
