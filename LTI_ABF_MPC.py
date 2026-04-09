#%%

import matplotlib.animation as animation
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.markers import MarkerStyle
from matplotlib.patches import Circle
%matplotlib widget

from controllers import KalmanFilter
from controllers import MPCController
from models import ULAModel

from utils import (
    Trajectorygenerator,
    compute_acoustic_field,
    compute_target_pressure,
    compute_psll,
)

from utilsMPC import (
	gen_acoustic_null_state_constraint,
	gen_msr_constraints,
	solve_condensed_mpc,
)

# %% Simulation setup (edit these in interactive mode)
dt = 0.05
time_end = 10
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
initpos = np.array([0.0, 2.5])  # Initial target position
speed = 1.5 # Meters per second
radius = 2.0 # For circular/figure-eight trajectory
direction = [0, -1] # For linear trajectory
text_scale = 1.34 # For MPC-text trajectory

# MPC controller tuning
Q_mpc= 100
R_mpc = 1
msr = 15  # Maximum phase rate (rad/s)

# Kalman observer tuning
kf_process_var = 5e-3
kf_meas_var = 0.03

# Acoustic field visualization / keep-out zone setup
grid_res = 120
grid_x = np.linspace(-2.5, 2.5, grid_res)
grid_y = np.linspace(0.0, 5.0, grid_res)
keepout_center = np.array([1.50, 2.50], dtype=float)
keepout_radius = 0.2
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
controller = MPCController(
    model,
    N=5,
    Q=np.eye(model.N) * Q_mpc,
    R=np.eye(model.N) * R_mpc,
    pos_bounds=[-2.5, 2.5, 0.05, 5.0],
    soften_state_constraints=True,  # Enables slack variables
    slack_weight_linear=1e4,        # Cost for crossing the boundary
    slack_weight_quadratic=1e6      # Heavier cost for deep violations
)

# Trajectory Generation: 
traj_gen = Trajectorygenerator(initpos, t_vec)

# traj = traj_gen.gen_linear(speed_mps=0.2, direction=[-1, 0])
traj = traj_gen.gen_circular(speed_mps=speed, radius=radius)
# traj = traj_gen.gen_figure_eight(speed_mps=0.5, radius=2.0)
# traj = traj_gen.gen_mpc_text_trajectory(speed_mps=speed, scale=1.34)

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

num_frames = len(t_vec)
pressure_history = np.zeros((num_frames, grid_res, grid_res), dtype=float)
target_history = np.zeros((num_frames, 2), dtype=float)
target_est_history = np.zeros((num_frames, 2), dtype=float)
keepout_energy_history = np.zeros(num_frames, dtype=float)
null_violation_history = np.zeros(num_frames, dtype=float)
linearized_violation_history = np.zeros(num_frames, dtype=float)
error_rms_history = np.zeros(num_frames, dtype=float)
state_rms_history = np.zeros(num_frames, dtype=float)
delta_cmd_rms_history = np.zeros(num_frames, dtype=float)
delta_cmd_maxabs_history = np.zeros(num_frames, dtype=float)
target_pressure_history = np.zeros(num_frames, dtype=float)
psll_history = np.zeros(num_frames, dtype=float)
psll_db_history = np.zeros(num_frames, dtype=float)
x_state_history = np.zeros((num_frames, model.N), dtype=float)

# Observer (Kalman Filter)
kf = KalmanFilter(
    dt=dt,
    process_var=kf_process_var,
    meas_var=kf_meas_var,
    x0_hat=np.array([initpos[0], 0.0, initpos[1], 0.0]),
)


# %% Simulation loop (observer + MPC)
for i, _ in enumerate(t_vec):

	# Kalman observer step: measure noisy position and update state estimate.
	target_true = traj[i]
	target_meas = target_true + np.random.normal(0.0, np.sqrt(kf_meas_var), size=2)
	x_hat = kf.step(target_meas)
	target_est = np.array([x_hat[0], x_hat[2]])

	phi_ref = model.compute_nearfield_reference(px=target_est[0], py=target_est[1])
	raw_phase_error = phi_ref - model.x
	phase_error = np.angle(np.exp(1j * raw_phase_error))

	# MPC solves in error-input coordinates v = u - x_ref0, so use bounds around zero.
	u_lb_tilde, u_ub_tilde = gen_msr_constraints(
		u_max=msr * dt,
		u_ref=np.zeros(model.N),
		M=model.N,
	)

	D_keepout, c_lb_keepout, c_ub_keepout = gen_acoustic_null_state_constraint(
		x_ref=phi_ref,
		px_int=keepout_center[0],
		py_int=keepout_center[1],
		ula_x=ula_x,
		ula_y=ula_y,
		wavelength=wavelength,
		epsilon_thresh=null_epsilon,
	)

	u_cmd = controller.compute(
		target=target_est,
		current_state=model.x,
		msr_bounds=(u_lb_tilde, u_ub_tilde),
		acoustic_constraints=(D_keepout, c_lb_keepout, c_ub_keepout),
	)

	delta_cmd = u_cmd - model.x
	model.update(u_cmd)

	pressure_mag = compute_acoustic_field(
        phase_state=model.x,
        wavelength=wavelength,
        R=R,
    )
    # Keep-out zone acoustic energy (mean squared pressure inside zone).
	keepout_energy = float(np.mean(np.square(pressure_mag[keepout_mask])))

	lhs_keepout = D_keepout @ model.x
	ub_violation = np.maximum(lhs_keepout - c_ub_keepout, 0.0)
	lb_violation = np.maximum(c_lb_keepout - lhs_keepout, 0.0)
	linearized_violation = float(np.max(np.hstack((ub_violation, lb_violation))))

	# Physical keep-out violation proxy (set floor from safe periods later).
	null_violation = keepout_energy

	wrapped_phase_error = np.angle(np.exp(1j * (phi_ref - model.x)))
	target_pressure = compute_target_pressure(
		pressure_magnitude=pressure_mag,
		target_pos=target_true,
		grid_x=grid_x,
		grid_y=grid_y,
	)
	psll = compute_psll(pressure_magnitude=pressure_mag, X=X, Y=Y)
	psll_db = 20.0 * np.log10((psll + 1e-12) / (target_pressure + 1e-12))

	pressure_history[i] = pressure_mag
	target_history[i] = target_true
	target_est_history[i] = target_est
	keepout_energy_history[i] = keepout_energy
	null_violation_history[i] = null_violation
	linearized_violation_history[i] = linearized_violation
	error_rms_history[i] = np.sqrt(np.mean(wrapped_phase_error**2))
	state_rms_history[i] = np.sqrt(np.mean(model.x**2))
	delta_cmd_rms_history[i] = np.sqrt(np.mean(delta_cmd**2))
	delta_cmd_maxabs_history[i] = np.max(np.abs(delta_cmd))
	target_pressure_history[i] = target_pressure
	psll_history[i] = psll
	psll_db_history[i] = psll_db
	x_state_history[i] = model.x
	max_idx = np.unravel_index(np.argmax(pressure_mag), pressure_mag.shape)

# Re-scale physical violation metric so safe operation maps to near-zero.
target_dist_history = np.linalg.norm(target_history - keepout_center[np.newaxis, :], axis=1)
safe_mask = target_dist_history > (keepout_radius + 0.3)
if np.any(safe_mask):
	keepout_energy_floor = float(np.percentile(keepout_energy_history[safe_mask], 90.0))
else:
	keepout_energy_floor = float(np.percentile(keepout_energy_history, 5.0))
null_violation_history = np.maximum(keepout_energy_history - keepout_energy_floor, 0.0)

# One-sample horizon prediction: demonstrates convergence over controller horizon.
report_idx = num_frames // 2
x_abs_report = x_state_history[report_idx]
target_est_report = target_est_history[report_idx]
x_ref0_report = model.compute_nearfield_reference(
	px=target_est_report[0], py=target_est_report[1]
)
x0_err_report = x_abs_report - x_ref0_report
x_ref_seq_err_report = np.zeros((controller.N + 1) * controller.dim_x)
u_lb_rep, u_ub_rep = gen_msr_constraints(
	u_max=msr * dt,
	u_ref=np.zeros(model.N),
	M=model.N,
)
D_rep, c_lb_abs_rep, c_ub_abs_rep = gen_acoustic_null_state_constraint(
	x_ref=x_ref0_report,
	px_int=keepout_center[0],
	py_int=keepout_center[1],
	ula_x=ula_x,
	ula_y=ula_y,
	wavelength=wavelength,
	epsilon_thresh=null_epsilon,
)
c_lb_err_rep = c_lb_abs_rep - D_rep @ x_ref0_report
c_ub_err_rep = c_ub_abs_rep - D_rep @ x_ref0_report
x_bar_rep, u_bar_rep = solve_condensed_mpc(
	x0=x0_err_report,
	A=controller.Ad,
	B=controller.Bd,
	Q=controller.Q,
	R=controller.R,
	P=controller.P,
	N=controller.N,
	u_lb=u_lb_rep,
	u_ub=u_ub_rep,
	x_ref_seq=x_ref_seq_err_report,
	D=D_rep,
	c_lb=c_lb_err_rep,
	c_ub=c_ub_err_rep,
	soften_state_constraints=controller.soften_state_constraints,
	slack_weight_linear=controller.slack_weight_linear,
	slack_weight_quadratic=controller.slack_weight_quadratic,
)
if x_bar_rep is not None:
	pred_err_rms = np.sqrt(np.mean(x_bar_rep**2, axis=1))
else:
	pred_err_rms = np.full(controller.N + 1, np.nan)


# %% Animation
fig, ax = plt.subplots(figsize=(8, 6))
ax.set_xlabel("X Position (m)")
ax.set_ylabel("Y Position (m)")
ax.set_title("LTI ABF MPC: Dynamic Near-Field Acoustic Pressure Field")

vmax = float(np.percentile(pressure_history, 99.0))
heatmap = ax.pcolormesh(
	X,
	Y,
	pressure_history[0],
	cmap="inferno",
	shading="auto",
	vmin=0.0,
	vmax=vmax,
)

ax.scatter(
	ula_x,
	ula_y,
	c="cyan",
	marker=MarkerStyle("s"),
	edgecolors="k",
	label="ULA Elements",
)
target_scatter, = ax.plot(
	target_history[0, 0], target_history[0, 1], "ro", markersize=8, label="Target"
)
keepout_patch = Circle(
	tuple(keepout_center.tolist()),
	keepout_radius,
	fill=False,
	ec="white",
	lw=1.2,
	ls="--",
	label="Keep-Out Zone",
)
ax.add_patch(keepout_patch)
time_text = ax.text(0.88, 0.96, "", transform=ax.transAxes, color="white")
ax.legend(loc="upper left")


def initani1():
	heatmap.set_array(pressure_history[0].ravel())
	target_scatter.set_data([target_history[0, 0]], [target_history[0, 1]])
	time_text.set_text(f"t = {t_vec[0]:.2f} s")
	return heatmap, target_scatter, time_text


def animate(i):
	heatmap.set_array(pressure_history[i].ravel())
	target_scatter.set_data([target_history[i, 0]], [target_history[i, 1]])
	time_text.set_text(f"t = {t_vec[i]:.2f} s")
	return heatmap, target_scatter, time_text


ani = animation.FuncAnimation(
	fig,
	animate,
	init_func=initani1,
	frames=num_frames,
	interval=max(1, int(dt * 1000)),
	blit=True,
)
plt.show()


# %% Classic control plots (time-domain only)
fig_ctrl, axes_ctrl = plt.subplots(3, 1, figsize=(10, 9), sharex=True)

axes_ctrl[0].plot(t_vec, error_rms_history, color="tab:blue", linewidth=1.6)
axes_ctrl[0].set_title("Wrapped Error RMS vs Time")
axes_ctrl[0].set_ylabel("RMS Error (rad)")
axes_ctrl[0].grid(True, alpha=0.3)

axes_ctrl[1].plot(t_vec, state_rms_history, color="tab:purple", linewidth=1.6)
axes_ctrl[1].set_title("State RMS vs Time")
axes_ctrl[1].set_ylabel("RMS State (rad)")
axes_ctrl[1].grid(True, alpha=0.3)

axes_ctrl[2].plot(t_vec, delta_cmd_rms_history, color="tab:green", linewidth=1.6, label="RMS(Delta u)")
axes_ctrl[2].plot(t_vec, delta_cmd_maxabs_history, color="tab:orange", linewidth=1.2, label="max|Delta u|")
axes_ctrl[2].axhline(msr * dt, color="tab:red", linestyle="--", linewidth=1.2, label="Input limit +")
axes_ctrl[2].axhline(-msr * dt, color="tab:red", linestyle="--", linewidth=1.2, label="Input limit -")
axes_ctrl[2].set_title("Control Effort and Input Limits")
axes_ctrl[2].set_xlabel("Time (s)")
axes_ctrl[2].set_ylabel("Delta Command (rad)")
axes_ctrl[2].grid(True, alpha=0.3)
axes_ctrl[2].legend(loc="upper right")

fig_ctrl.suptitle("MPC Classic Control Reporting", y=0.98)
plt.tight_layout()
plt.show()


# %% One-sample horizon prediction plot
fig_horizon, ax_horizon = plt.subplots(figsize=(8, 4.5))
ax_horizon.plot(np.arange(controller.N + 1), pred_err_rms, marker="o", color="tab:brown")
ax_horizon.set_title(f"Predicted Error RMS over Horizon (sample t={t_vec[report_idx]:.2f}s)")
ax_horizon.set_xlabel("Prediction step k")
ax_horizon.set_ylabel("Predicted RMS Error")
ax_horizon.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()


# %% PSLL reporting
fig_psll, axes_psll = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
axes_psll[0].plot(t_vec, target_pressure_history, color="tab:blue", linewidth=1.4, label="Target Pressure")
axes_psll[0].plot(t_vec, psll_history, color="tab:orange", linewidth=1.4, label="PSLL")
axes_psll[0].set_ylabel("Pressure Magnitude")
axes_psll[0].set_title("Target Pressure and PSLL")
axes_psll[0].grid(True, alpha=0.3)
axes_psll[0].legend(loc="upper right")

axes_psll[1].plot(t_vec, psll_db_history, color="tab:red", linewidth=1.6)
axes_psll[1].set_xlabel("Time (s)")
axes_psll[1].set_ylabel("PSLL / Target (dB)")
axes_psll[1].set_title("Relative Side-Lobe Level")
axes_psll[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()


# %% Four discrete snapshots of field behavior
snapshot_idx = [0, num_frames // 3, (2 * num_frames) // 3, num_frames - 1]
fig_snap, axes_snap = plt.subplots(2, 2, figsize=(12, 9), sharex=True, sharey=True)
for ax_snap, idx in zip(axes_snap.ravel(), snapshot_idx):
	mesh = ax_snap.pcolormesh(
		X,
		Y,
		pressure_history[idx],
		cmap="inferno",
		shading="auto",
		vmin=0.0,
		vmax=vmax,
	)
	ax_snap.scatter(ula_x, ula_y, c="cyan", s=10, edgecolors="k")
	ax_snap.plot(target_history[idx, 0], target_history[idx, 1], "wo", markersize=6)
	ax_snap.add_patch(
		Circle(tuple(keepout_center.tolist()), keepout_radius, fill=False, ec="white", lw=1.0, ls="--")
	)
	ax_snap.set_title(f"t = {t_vec[idx]:.2f} s")
	ax_snap.set_xlim(grid_x[0], grid_x[-1])
	ax_snap.set_ylim(grid_y[0], grid_y[-1])
	ax_snap.grid(False)

fig_snap.suptitle("MPC Field Snapshots (4 Discrete Times)", y=0.98)
for ax_snap in axes_snap[1, :]:
	ax_snap.set_xlabel("X Position (m)")
for ax_snap in axes_snap[:, 0]:
	ax_snap.set_ylabel("Y Position (m)")
plt.tight_layout()
plt.show()


# %% Trajectory in environment
fig_traj, ax_traj = plt.subplots(figsize=(8, 6))
ax_traj.plot(target_history[:, 0], target_history[:, 1], color="tab:blue", linewidth=1.6, label="True trajectory")
ax_traj.plot(target_est_history[:, 0], target_est_history[:, 1], color="tab:orange", linewidth=1.2, alpha=0.8, label="Estimated trajectory")
ax_traj.scatter(ula_x, ula_y, c="black", s=10, label="ULA elements")
ax_traj.add_patch(
	Circle(tuple(keepout_center.tolist()), keepout_radius, fill=False, ec="tab:red", lw=1.8, ls="--", label="Keep-Out Zone")
)
ax_traj.set_title("Target Trajectory in Simulated Environment")
ax_traj.set_xlabel("X Position (m)")
ax_traj.set_ylabel("Y Position (m)")
ax_traj.set_xlim(grid_x[0], grid_x[-1])
ax_traj.set_ylim(grid_y[0], grid_y[-1])
ax_traj.grid(True, alpha=0.3)
ax_traj.legend(loc="upper left")
plt.tight_layout()
plt.show()


# %% Keep-out energy plot
fig_energy, ax_energy = plt.subplots(figsize=(8, 4))
ax_energy.plot(t_vec, keepout_energy_history, color="tab:red", linewidth=1.8, label="Keep-Out Energy")
ax_energy.plot(
	t_vec,
	null_violation_history,
	color="tab:blue",
	linewidth=1.4,
	label="Null Violation (Energy Excess)",
)
ax_energy.plot(
	t_vec,
	linearized_violation_history,
	color="tab:gray",
	linewidth=1.1,
	linestyle="--",
	alpha=0.8,
	label="Linearized Violation (Reference)",
)
ax_energy.set_title("MPC Keep-Out Zone Acoustic Energy")
ax_energy.set_xlabel("Time (s)")
ax_energy.set_ylabel("Mean Squared Pressure")
ax_energy.grid(True, alpha=0.3)
ax_energy.legend(loc="upper right")
stats_text = (
	f"mean={np.mean(keepout_energy_history):.3f}\n"
	f"max={np.max(keepout_energy_history):.3f}\n"
	f"p95={np.percentile(keepout_energy_history, 95):.3f}"
)
ax_energy.text(0.02, 0.98, stats_text, transform=ax_energy.transAxes, va="top", ha="left")
plt.tight_layout()
plt.show()


# %%
