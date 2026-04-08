# %%

import matplotlib.animation as animation
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.markers import MarkerStyle
from matplotlib.patches import Circle

# %matplotlib widget

from controllers import KalmanFilter
from controllers import MPCController
from models import ULAModel

from utils import (
    Trajectorygenerator,
    compute_acoustic_field,
)
from utilsMPC import gen_acoustic_null_state_constraint


# %% Simulation setup (edit these in interactive mode)
dt = 0.1
time_end = 20
time_steps = int(time_end / dt)
t_vec = np.arange(0.0, time_end, dt)

# Hardware and acoustic parameters
num_elements = 128
spacing = 0.0004
frequency = 40000.0
c = 343.0
tau = 0.02
wavelength = c / frequency

# Trajectory generation parameters
speed = 0.1  # Meters per second
initpos = np.array([2.0, 2.0])  # Initial target position

# Controller tuning
msr = 25.0  # Maximum phase rate (rad/s)
mpc_horizon = 30

# Kalman observer tuning
kf_process_var = 5e-3
kf_meas_var = 0.03

# Acoustic field visualization / keep-out zone setup
grid_res = 120
grid_x = np.linspace(-2.5, 2.5, grid_res)
grid_y = np.linspace(0.0, 5.0, grid_res)
keepout_center = np.array([0.25, 1.20], dtype=float)
keepout_radius = 0.20
null_epsilon = 5e-2


# %% Build model and simulation vectors
ula_x = np.linspace(
    -num_elements / 2 * spacing, num_elements / 2 * spacing, num_elements
)
ula_y = np.zeros_like(ula_x)

model = ULAModel(
    ula_x=ula_x,
    ula_y=ula_y,
    tau=tau,
    dt=dt,
    wavelength=wavelength,
)

Q_mpc = np.eye(model.N) * 100.0
R_mpc = np.eye(model.N) * 0.1
controller = MPCController(
    model=model,
    N=mpc_horizon,
    Q=Q_mpc,
    R=R_mpc,
    max_slew_rate=msr,
)

# Trajectory Generation
traj_gen = Trajectorygenerator(initpos, t_vec)

traj = traj_gen.gen_linear(speed_mps=0.05, direction=[-1, 0])
# traj = traj_gen.gen_circular(speed_mps=1, radius=1)
# traj = traj_gen.gen_figure_eight(speed_mps=0.5, radius=2.0)
# traj = traj_gen.gen_mpc_text_trajectory(speed_mps=speed, scale=1.34)

# Trajectory Noise Generation
traj = traj_gen.add_random_sidequest(
    traj,
    noise_std=0.005,
    sidequest_prob=0.05,
    min_duration=12,
    max_duration=35,
    min_deviation=0.01,
    max_deviation=0.05,
    seed=None,
)
# traj = traj_gen.add_randomness(traj, noise_std=0.01)

X, Y = np.meshgrid(grid_x, grid_y)
R = (
    np.sqrt(
        (X[np.newaxis, :, :] - ula_x[:, np.newaxis, np.newaxis]) ** 2
        + (Y[np.newaxis, :, :] - ula_y[:, np.newaxis, np.newaxis]) ** 2
    )
    + 1e-9
)
keepout_mask = (
    (X - keepout_center[0]) ** 2 + (Y - keepout_center[1]) ** 2
) <= keepout_radius**2

# Observer (Kalman Filter)
kf = KalmanFilter(
    dt=dt,
    process_var=kf_process_var,
    meas_var=kf_meas_var,
    x0_hat=np.array([initpos[0], 0.0, initpos[1], 0.0]),
)

# History arrays
time = t_vec
phase_state_hist = np.zeros((time_steps, model.N))
phase_error_norm_hist = np.zeros(time_steps)
delta_cmd_norm_hist = np.zeros(time_steps)
target_true_hist = np.zeros((time_steps, 2))
target_meas_hist = np.zeros((time_steps, 2))
target_est_hist = np.zeros((time_steps, 2))
target_est_err_hist = np.zeros(time_steps)
keepout_energy_hist = np.zeros(time_steps)
null_violation_hist = np.zeros(time_steps)
pressure_mag_hist = np.zeros((time_steps, grid_res, grid_res))
phi_ref_center_hist = np.zeros(time_steps)
phi_ref_edge_hist = np.zeros(time_steps)


# %% Simulation loop
for i, _ in enumerate(t_vec):
    # Kalman observer step: measure noisy position and update state estimate.
    target_true = traj[i]
    target_meas = target_true + np.random.normal(0.0, np.sqrt(kf_meas_var), size=2)
    x_hat = kf.step(target_meas)
    target_est = np.array([x_hat[0], x_hat[2]])

    # Compute phase reference and wrapped phase error
    phi_ref = model.compute_nearfield_reference(px=target_est[0], py=target_est[1])
    wrapped_phase_error = np.angle(np.exp(1j * (phi_ref - model.x)))

    # Feed reference/current state to MPC controller
    delta_cmd, u_cmd = controller.compute(
        phi_ref=phi_ref,
        x_current=model.x,
        keepout_point=keepout_center,
        null_epsilon=null_epsilon,
    )
    model.update(u_cmd)

    # Acoustic field from current hardware phases
    pressure_mag = compute_acoustic_field(
        phase_state=model.x,
        wavelength=wavelength,
        R=R,
    )

    # Keep-out zone acoustic energy and linearized null constraint residual
    keepout_energy = float(np.mean(np.square(pressure_mag[keepout_mask])))

    # Recompute linearized constraint only for diagnostics
    D_keepout, c_lb_keepout, c_ub_keepout = gen_acoustic_null_state_constraint(
        x_ref=phi_ref,
        px_int=keepout_center[0],
        py_int=keepout_center[1],
        ula_x=ula_x,
        ula_y=ula_y,
        wavelength=wavelength,
        epsilon_thresh=null_epsilon,
    )
    lhs_keepout = D_keepout @ model.x
    ub_violation = np.maximum(lhs_keepout - c_ub_keepout, 0.0)
    lb_violation = np.maximum(c_lb_keepout - lhs_keepout, 0.0)
    null_violation = float(np.max(np.hstack((ub_violation, lb_violation))))

    # Store history
    phase_state_hist[i, :] = model.x
    phase_error_norm_hist[i] = np.linalg.norm(wrapped_phase_error)
    delta_cmd_norm_hist[i] = np.linalg.norm(delta_cmd)
    target_true_hist[i, :] = target_true
    target_meas_hist[i, :] = target_meas
    target_est_hist[i, :] = target_est
    target_est_err_hist[i] = np.linalg.norm(target_true - target_est)
    keepout_energy_hist[i] = keepout_energy
    null_violation_hist[i] = null_violation
    pressure_mag_hist[i, :, :] = pressure_mag
    phi_ref_center_hist[i] = phi_ref[model.N // 2]
    phi_ref_edge_hist[i] = phi_ref[0]


# %% Plot results
fig, axes = plt.subplots(4, 1, figsize=(11, 12))

center_idx = model.N // 2
edge_idx = 0

axes[0].step(time, phase_state_hist[:, center_idx], where="post", label="Center Element Phase")
axes[0].step(time, phase_state_hist[:, edge_idx], where="post", label="Edge Element Phase")
axes[0].step(time, phi_ref_center_hist, where="post", color="k", linestyle="--", alpha=0.7, label="Center Ref")
axes[0].step(time, phi_ref_edge_hist, where="post", color="gray", linestyle="--", alpha=0.7, label="Edge Ref")
axes[0].set_ylabel("Phase (rad)")
axes[0].set_title("LTI Beamformer Hardware Phase Tracking (MPC)")
axes[0].grid(True)
axes[0].legend()

axes[1].step(time, phase_error_norm_hist, where="post", color="tab:red", label="||Phase Error||2")
axes[1].set_ylabel("Error Norm")
axes[1].grid(True)
axes[1].legend()

axes[2].step(time, delta_cmd_norm_hist, where="post", color="tab:green", label="||Delta Command||2")
axes[2].set_xlabel("Time (s)")
axes[2].set_ylabel("Delta Command Norm")
axes[2].grid(True)
axes[2].legend()

axes[3].step(time, target_true_hist[:, 0], where="post", color="tab:blue", label="px true")
axes[3].step(time, target_true_hist[:, 1], where="post", color="tab:orange", label="py true")
axes[3].step(time, target_est_hist[:, 0], where="post", color="tab:blue", linestyle="--", alpha=0.8, label="px estimate")
axes[3].step(time, target_est_hist[:, 1], where="post", color="tab:orange", linestyle="--", alpha=0.8, label="py estimate")
axes[3].step(time, target_est_err_hist, where="post", color="tab:purple", linewidth=1.5, label="||target error||2")
axes[3].set_xlabel("Time (s)")
axes[3].set_ylabel("Position / Error")
axes[3].grid(True)
axes[3].legend(ncol=2)

plt.tight_layout()
plt.show()


# %% XY map of trajectory and keep-out region
fig, ax = plt.subplots(1, 1, figsize=(8, 7))
ax.step(target_true_hist[:, 0], target_true_hist[:, 1], where="post", color="tab:blue", label="Target True Path")
ax.step(target_est_hist[:, 0], target_est_hist[:, 1], where="post", color="tab:orange", linestyle="--", label="Target Estimated Path")
ax.scatter([target_true_hist[0, 0]], [target_true_hist[0, 1]], color="tab:green", marker=MarkerStyle("o"), s=60, label="Start")
ax.scatter([target_true_hist[-1, 0]], [target_true_hist[-1, 1]], color="tab:red", marker=MarkerStyle("x"), s=80, label="End")
ax.scatter(ula_x, ula_y, c="k", s=8, alpha=0.35, marker=MarkerStyle("."), label="Array Elements")

keepout_circle = Circle(
    (keepout_center[0], keepout_center[1]),
    keepout_radius,
    color="red",
    fill=False,
    linestyle="--",
    linewidth=2,
    label="Keep-Out Zone",
)
ax.add_patch(keepout_circle)

ax.set_title("XY Target Path and Keep-Out Zone (MPC)")
ax.set_xlabel("X Position (m)")
ax.set_ylabel("Y Position (m)")
ax.set_xlim(-2.5, 2.5)
ax.set_ylim(0.0, 5.0)
ax.grid(True)
ax.legend(loc="best")
ax.set_aspect("equal", adjustable="box")
plt.tight_layout()
plt.show()


# %% Keep-out constraint / energy monitoring
fig, ax = plt.subplots(2, 1, figsize=(11, 8), sharex=True)

ax[0].step(time, keepout_energy_hist, where="post", color="tab:red", label="Keep-Out Energy")
ax[0].set_ylabel("Mean Energy")
ax[0].set_title("Keep-Out Zone Acoustic Energy (MPC)")
ax[0].grid(True)
ax[0].legend()

ax[1].step(time, null_violation_hist, where="post", color="tab:purple", label="Null Constraint Violation")
ax[1].set_xlabel("Time (s)")
ax[1].set_ylabel("Violation Magnitude")
ax[1].set_title("Linearized Null-Constraint Violation (MPC)")
ax[1].grid(True)
ax[1].legend()

plt.tight_layout()
plt.show()


# %% Animation: dynamic near-field pressure map with trajectory and keep-out zone
frame_step = max(1, len(time) // 180)
frames = list(range(0, len(time), frame_step))

fig, ax = plt.subplots(figsize=(9, 7))
ax.set_xlabel("X Position (m)")
ax.set_ylabel("Y Position (m)")
ax.set_title("Dynamic Near-Field Acoustic Pressure Field (MPC + Observer)")
ax.set_xlim(-2.5, 2.5)
ax.set_ylim(0.0, 5.0)

vmax = np.percentile(pressure_mag_hist, 99)
heatmap = ax.pcolormesh(X, Y, pressure_mag_hist[0], cmap="inferno", shading="auto", vmin=0.0, vmax=vmax)
plt.colorbar(heatmap, ax=ax, label="Pressure Magnitude")

ax.scatter(ula_x, ula_y, c="cyan", marker=MarkerStyle("s"), edgecolors="k", s=20, label="ULA Elements")
target_true_marker, = ax.plot([], [], "ro", markersize=7, label="Target True")
target_est_marker, = ax.plot([], [], "wx", markersize=9, markeredgewidth=2, label="Target Estimate")

traj_true_line, = ax.step([], [], where="post", color="red", alpha=0.45, linewidth=1.5, label="True Trajectory")
traj_est_line, = ax.step([], [], where="post", color="white", alpha=0.6, linewidth=1.2, linestyle="--", label="Estimated Trajectory")

keepout_circle_anim = Circle(
    (keepout_center[0], keepout_center[1]),
    keepout_radius,
    color="lime",
    fill=False,
    linestyle="--",
    linewidth=2,
    label="Keep-Out Zone",
)
ax.add_patch(keepout_circle_anim)

status_text = ax.text(
    0.02,
    0.98,
    "",
    transform=ax.transAxes,
    va="top",
    ha="left",
    fontsize=10,
    color="white",
    bbox=dict(facecolor="black", alpha=0.45, edgecolor="none"),
)

ax.legend(loc="upper right")


def init_animation():
    target_true_marker.set_data([], [])
    target_est_marker.set_data([], [])
    traj_true_line.set_data([], [])
    traj_est_line.set_data([], [])
    heatmap.set_array(pressure_mag_hist[0].ravel())
    status_text.set_text("")
    return (
        heatmap,
        target_true_marker,
        target_est_marker,
        traj_true_line,
        traj_est_line,
        status_text,
    )


def animate(frame_idx):
    i = frames[frame_idx]

    heatmap.set_array(pressure_mag_hist[i].ravel())
    target_true_marker.set_data([target_true_hist[i, 0]], [target_true_hist[i, 1]])
    target_est_marker.set_data([target_est_hist[i, 0]], [target_est_hist[i, 1]])

    traj_true_line.set_data(target_true_hist[: i + 1, 0], target_true_hist[: i + 1, 1])
    traj_est_line.set_data(target_est_hist[: i + 1, 0], target_est_hist[: i + 1, 1])

    status_text.set_text(
        f"t={time[i]:.2f}s\n"
        f"keep-out energy={keepout_energy_hist[i]:.2f}\n"
        f"null violation={null_violation_hist[i]:.3e}"
    )

    return (
        heatmap,
        target_true_marker,
        target_est_marker,
        traj_true_line,
        traj_est_line,
        status_text,
    )


ani = animation.FuncAnimation(
    fig,
    animate,
    init_func=init_animation,
    frames=len(frames),
    interval=50,
    blit=True,
)

plt.tight_layout()
plt.show()
