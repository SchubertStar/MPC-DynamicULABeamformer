# %%

import matplotlib.animation as animation
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.markers import MarkerStyle
from matplotlib.patches import Circle
%matplotlib widget

from controllers import KalmanFilter
from controllers import PIDController

from models import ULAModel

from utils import (
    Trajectorygenerator,
    compute_acoustic_field,
)

from utilsMPC import (
	gen_acoustic_null_state_constraint,
	gen_msr_constraints
)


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
speed = 0.1 # Meters per second
initpos = np.array([1.0, 2.0])  # Initial target position

# PID controller tuning
Kp, Ki, Kd = 8.0, 0.5, 3.0
msr = 25.0  # Maximum phase rate (rad/s)
derivative_alpha = 0.3  # Low-pass filter coefficient [0, 1]: higher = more responsive

# Kalman observer tuning
kf_process_var = 5e-3
kf_meas_var = 0.03

# Acoustic field visualization / keep-out zone setup
grid_res = 120
grid_x = np.linspace(-2.5, 2.5, grid_res)
grid_y = np.linspace(0.0, 5.0, grid_res)
keepout_center = np.array([1.50, 2.50], dtype=float)
keepout_radius = 0.2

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
controller = PIDController(msr, Kp, Ki, Kd, dt, derivative_alpha)

# Trajectory Generation: 
traj_gen = Trajectorygenerator(initpos, t_vec)

# traj = traj_gen.gen_linear(speed_mps=0.2, direction=[-1, 0])
traj = traj_gen.gen_circular(speed_mps=1.5, radius=1)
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
focal_peak_history = np.zeros((num_frames, 2), dtype=float)
keepout_energy_history = np.zeros(num_frames, dtype=float)


# Observer (Kalman Filter)
kf = KalmanFilter(
    dt=dt,
    process_var=kf_process_var,
    meas_var=kf_meas_var,
    x0_hat=np.array([initpos[0], 0.0, initpos[1], 0.0]),
)


# %% Simulation loop
for i, _ in enumerate(t_vec):

    # Kalman observer step: measure noisy position and update state estimate.
    target_true = traj[i]
    target_meas = target_true + np.random.normal(0.0, np.sqrt(kf_meas_var), size=2)
    x_hat = kf.step(target_meas)
    target_est = np.array([x_hat[0], x_hat[2]])

    # Compute error state 
    phi_ref = model.compute_nearfield_reference(px=target_est[0], py=target_est[1])
    raw_phase_error = phi_ref - model.x
    phase_error = np.angle(np.exp(1j * raw_phase_error))

    # Feed error to PID controller
    delta_cmd = controller.compute(phase_error)
    u_cmd = model.x + delta_cmd
    model.update(u_cmd)

    # Acoustic field from current hardware phases.
    pressure_mag = compute_acoustic_field(
        phase_state=model.x,
        wavelength=wavelength,
        R=R,
    )
    # Keep-out zone acoustic energy (mean squared pressure inside zone).
    keepout_energy = float(np.mean(np.square(pressure_mag[keepout_mask])))

    pressure_history[i] = pressure_mag
    target_history[i] = target_true
    max_idx = np.unravel_index(np.argmax(pressure_mag), pressure_mag.shape)
    focal_peak_history[i] = np.array([X[max_idx], Y[max_idx]], dtype=float)
    keepout_energy_history[i] = keepout_energy


# %% Animation
fig, ax = plt.subplots(figsize=(8, 6))
ax.set_xlabel("X Position (m)")
ax.set_ylabel("Y Position (m)")
ax.set_title("LTI ABF PID: Dynamic Near-Field Acoustic Pressure Field")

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
time_text = ax.text(0.02, 0.96, "", transform=ax.transAxes, color="white")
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


# %% Keep-out energy plot
fig_energy, ax_energy = plt.subplots(figsize=(8, 4))
ax_energy.plot(t_vec, keepout_energy_history, color="tab:red", linewidth=1.8, label="Keep-Out Energy")
ax_energy.set_title("PID Keep-Out Zone Acoustic Energy")
ax_energy.set_xlabel("Time (s)")
ax_energy.set_ylabel("Mean Squared Pressure")
ax_energy.grid(True, alpha=0.3)
ax_energy.legend(loc="upper right")
plt.tight_layout()
plt.show()