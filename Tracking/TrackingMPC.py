# %%
import matplotlib.pyplot as plt
import numpy as np
from controllers import KalmanFilter, MPCController
from models import ULAModeld
from utils import *
from utilsMPC import *
# ^^^ NEED TO CLEAN UP IMPORTS (remove unused ones, and organize)

# SUMMARY: Basic simulation loop to test MPC regulation to a static target.
# Initializes the LTI kinematic model and MPC, runs the loop, and plots histories.

# Simulation Setup:
dt = 0.1
time_end = 20
time_steps = int(time_end / dt)
t_vec = np.linspace(0, time_end, time_steps)

# Model Setup: Parameters, and Constraints
model = ULAModeld(dt)
msr = 5  # Max acceleration limit
pos_bounds = [-2.5, 2.5, 0.0, 5.0]  # [x_min, x_max, y_min, y_max]

# MPC Setup/Tuning:
N = 30  # Prediction horizon
Q = np.diag([100.0, 1.0, 100.0, 1.0])  # State Penalty
R = np.diag([0.1, 0.1])  # Control Effort Penalty
mpc = MPCController(model, N, Q, R, msr, pos_bounds)

# MPI as Terminal Set (for guaranteed stability under constraints)(Not Feasible?)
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

# Trajectory Generation: 
speed = 1.2 # Meters per second
initpos = np.array([-2, 2])  # Initial target position
model.x = np.array([initpos[0], 0.0, initpos[1], 0.0])
# traj_gen = TrajectoryGenerator(initpos, t_vec)
traj_gen = TrajectoryGenerator(initpos, t_vec)

# traj = traj_gen.generate_linear(speed_mps=0.05, direction=[-1, 0])
# traj = traj_gen.generate_circular(speed_mps=1, radius=1)
# traj = traj_gen.generate_figure_eight(speed_mps=0.5, radius=2.0)
traj = traj_gen.generate_mpc_text_trajectory(speed_mps=speed, scale=1.34)

# Trajectory Noise Generation:
traj = traj_gen.add_random_sidequest(traj,
                                     noise_std=0.005,
                                     sidequest_prob=0.05,
                                     min_duration=12,
                                     max_duration=35,
                                     min_deviation=0.01,
                                     max_deviation=0.05,
                                     seed=None)
# traj = traj_gen.add_randomness(traj, noise_std=0.01)

target_steps = traj.shape[0]
t_target = np.linspace(t_vec[0], t_vec[-1], target_steps)

# Observer (Kalman Filter)
# Measure only positions [px, py] and estimate full state [px, vx, py, vy].
Cd = np.array([[1, 0, 0, 0], [0, 0, 1, 0]])
Q_kf = np.diag([1e-5, 5e-4, 1e-5, 5e-4])
R_kf = np.diag([5e-3, 5e-3])
x0_hat = np.array([initpos[0], 0.0, initpos[1], 0.0])
kf = KalmanFilter(model.Ad, model.Bd, Cd, Q_kf, R_kf, x0_hat)

# Logging
x_hist = np.zeros((time_steps, 4))
xhat_hist = np.zeros((time_steps, 4))
y_hist = np.zeros((time_steps, 2))
u_hist = np.zeros((time_steps, 2))

# --- Simulation Loop ---
for i in range(time_steps):

    # Observer-based feedback: MPC sees only estimated state.
    current_state_est = kf.x_hat.copy()

    xN_pred = np.zeros((N, 2))
    for j in range(N):
        idx = min(i + j, traj.shape[0] - 1)
        xN_pred[j, :] = traj[idx, :]

    u = mpc.compute(xN_pred, current_state_est)

    u_hist[i, :] = u
    x_hist[i, :] = model.update(u)

    # Noisy position measurement at k+1.
    y_meas = Cd @ x_hist[i, :] + np.random.multivariate_normal(np.zeros(2), R_kf)
    y_hist[i, :] = y_meas

    # Predict/update observer with applied control and new measurement.
    xhat_hist[i, :] = kf.step(u, y_meas)

# --- Plotting ---
fig, axs = plt.subplots(2, 1, figsize=(8, 8))

# Positions
axs[0].step(t_vec, x_hist[:, 0], where="post", label="px")
axs[0].step(t_vec, x_hist[:, 2], where="post", label="py")
# # For fixed target, plot horizontal lines.
# axs[0].axhline(target_pos[0], color='blue', linestyle='--', alpha=0.5, label='px (Target)')
# axs[0].axhline(target_pos[1], color='orange', linestyle='--', alpha=0.5, label='py (Target)')
# For dynamic target, plot the trajectory.
axs[0].step(
    t_target,
    traj[:, 0],
    where="post",
    color="blue",
    linestyle="--",
    alpha=0.5,
    label="px (Target)",
)
axs[0].step(
    t_target,
    traj[:, 1],
    where="post",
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
axs[1].step(t_vec, u_hist[:, 0], where="post", label="ux (ax)")
axs[1].step(t_vec, u_hist[:, 1], where="post", label="uy (ay)")
axs[1].axhline(msr, color="red", linestyle="--", alpha=0.5, label="Constraint")
axs[1].axhline(-msr, color="red", linestyle="--", alpha=0.5)
axs[1].set_ylabel("Acceleration (m/s²)")
axs[1].set_xlabel("Time (s)")
axs[1].legend()
axs[1].grid(True)

plt.tight_layout()
plt.show()


# --- 2D Trajectory Plot (x-y) ---
fig_xy, ax_xy = plt.subplots(figsize=(8, 6))
ax_xy.plot(traj[:, 0], traj[:, 1], "--", alpha=0.7, label="Target Trajectory")
ax_xy.plot(x_hist[:, 0], x_hist[:, 2], label="Controlled Trajectory")
ax_xy.scatter(traj[0, 0], traj[0, 1], marker="o", s=50, label="Target Start")
ax_xy.scatter(x_hist[0, 0], x_hist[0, 2], marker="x", s=60, label="Controlled Start")
ax_xy.set_xlabel("x (m)")
ax_xy.set_ylabel("y (m)")
ax_xy.set_title("2D Trajectory Tracking")
ax_xy.set_xlim(-2.5, 2.5)
ax_xy.set_ylim(0.0, 5.0)
ax_xy.set_aspect("equal", adjustable="box")
ax_xy.grid(True)
ax_xy.legend()
plt.tight_layout()
plt.show()

# TO ADD:
# - Animation for MPC

# %%

# Hardware & Acoustic Parameters
N_elements = 256
spacing = 0.0004
frequency = 40000.0
c = 343.0
k = 2 * np.pi / (c / frequency)

ula_x = np.linspace(-N_elements / 2 * spacing, N_elements / 2 * spacing, N_elements)
ula_y = np.zeros_like(ula_x)

# Spatial Grid Setup (for metric evaluation)
grid_res = 120
grid_x = np.linspace(-2.5, 2.5, grid_res)
grid_y = np.linspace(0.05, 5.05, grid_res)
X, Y = np.meshgrid(grid_x, grid_y)
R = np.sqrt(
    (X[np.newaxis, :, :] - ula_x[:, np.newaxis, np.newaxis]) ** 2
    + (Y[np.newaxis, :, :] - ula_y[:, np.newaxis, np.newaxis]) ** 2
)

# Metric logging
target_pressure_hist = np.zeros(time_steps)
psll_hist = np.zeros(time_steps)
spatial_error_hist = np.zeros(time_steps)

for i in range(time_steps):
    idx = min(i, traj.shape[0] - 1)
    target_pos_i = traj[idx, :]
    current_state = x_hist[i, :]

    pressure_magnitude = compute_acoustic_field(current_state, ula_x, ula_y, k, R)
    target_pressure_hist[i] = compute_target_pressure(
        pressure_magnitude, target_pos_i, grid_x, grid_y
    )
    psll_hist[i] = compute_psll(pressure_magnitude, X, Y)
    spatial_error_hist[i] = np.linalg.norm(current_state[[0, 2]] - target_pos_i)

# Plotting Acoustic Metrics
fig_metrics, axs_metrics = plt.subplots(3, 1, figsize=(10, 10))

axs_metrics[0].plot(t_vec, target_pressure_hist, color="purple", label="Pressure at Target")
axs_metrics[0].set_ylabel("Magnitude")
axs_metrics[0].set_title("Target Pressure Magnitude")
axs_metrics[0].grid(True)
axs_metrics[0].legend()

axs_metrics[1].plot(t_vec, psll_hist, color="orange", label="Max Sidelobe Pressure")
axs_metrics[1].set_ylabel("Magnitude")
axs_metrics[1].set_title("Peak Side-Lobe Level (PSLL)")
axs_metrics[1].grid(True)
axs_metrics[1].legend()

axs_metrics[2].plot(t_vec, spatial_error_hist, color="green", label="Spatial Error")
axs_metrics[2].set_ylabel("Error (m)")
axs_metrics[2].set_xlabel("Time (s)")
axs_metrics[2].set_title("Target Tracking Spatial Error")
axs_metrics[2].grid(True)
axs_metrics[2].legend()

plt.tight_layout()
plt.show()
