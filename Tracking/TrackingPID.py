# %%

import numpy as np
import matplotlib.pyplot as plt

from models import *
from controllers import *
from utils import *

# SUMMARY: Simulates a dynamic near-field acoustic tracking scenario. 
# Calculates and logs the control states, as well as spatial acoustic metrics:
# Target Pressure, Spatial Error, and Peak Side-Lobe Level (PSLL).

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

ula_x = np.linspace(-N_elements/2 * spacing, N_elements/2 * spacing, N_elements)
ula_y = np.zeros_like(ula_x)

# Controller Init
Kp, Ki, Kd = 8.0, 0.5, 3.0

# Model and Controller Initialization
model = TrackingModeld(dt)
controller = PIDController(msr, Kp, Ki, Kd, dt)

# Dynamic Target Trajectory (Figure-8 pattern)
target_pos = np.array([1.5, 2.5]) # Initial target position (can be static or dynamic)

speed = 1  # Speed of the target's movement
target_trajectory = np.array([
    [target_pos[0] + 0.5 * np.sin(speed * np.pi * t / 10), target_pos[1] + 0.3 * np.cos(speed * np.pi * t / 10)] 
    for t in t_vec
])

# Spatial Grid Setup (for metric evaluation)
grid_res = 120
grid_x = np.linspace(-2.5, 2.5, grid_res)
grid_y = np.linspace(0.05, 5.05, grid_res)
X, Y = np.meshgrid(grid_x, grid_y)
R = np.sqrt((X[np.newaxis, :, :] - ula_x[:, np.newaxis, np.newaxis])**2 + 
            (Y[np.newaxis, :, :] - ula_y[:, np.newaxis, np.newaxis])**2)

# Data logging
x_history = np.zeros((time_steps, 4)) # [px, vx, py, vy]
u_history = np.zeros((time_steps, 2)) # [ux, uy]
target_pressure_hist = np.zeros(time_steps)
psll_hist = np.zeros(time_steps)
spatial_error_hist = np.zeros(time_steps)

# --- Execution Loop ---
for i in range(time_steps):
    # target_pos = target_trajectory[i] # Comment for fixed target, uncomment for trajectory
    
    u_history[i, :] = controller.compute(target_pos, model.get_position())
    current_state = model.update(u_history[i, :])
    x_history[i, :] = current_state

    pressure_magnitude = compute_acoustic_field(current_state, ula_x, ula_y, k, R)
    
    target_pressure_hist[i] = compute_target_pressure(pressure_magnitude, target_pos, grid_x, grid_y)
    psll_hist[i] = compute_psll(pressure_magnitude, X, Y)


# Plotting Control States 
fig, axs = plt.subplots(3, 1, figsize=(10, 10))

# Plot 1: Position Tracking
axs[0].plot(t_vec, x_history[:, 0], label='px (Current)')
axs[0].plot(t_vec, x_history[:, 2], label='py (Current)')
# # For fixed target, plot horizontal lines.
# axs[0].axhline(target_pos[0], color='blue', linestyle='--', alpha=0.5, label='px (Target)')
# axs[0].axhline(target_pos[1], color='orange', linestyle='--', alpha=0.5, label='py (Target)')
# For dynamic target, plot the trajectory.
axs[0].plot(t_vec, target_trajectory[:, 0], color='blue', linestyle='--', alpha=0.5, label='px (Target)')
axs[0].plot(t_vec, target_trajectory[:, 1], color='orange', linestyle='--', alpha=0.5, label='py (Target)')
axs[0].set_ylabel('Position (m)')
axs[0].set_title('Spatial Tracking Convergence')
axs[0].legend()
axs[0].grid(True)

# Plot 2: Velocity Decay
axs[1].plot(t_vec, x_history[:, 1], label='vx')
axs[1].plot(t_vec, x_history[:, 3], label='vy')
axs[1].set_ylabel('Velocity (m/s)')
axs[1].set_title('Velocity States')
axs[1].legend()
axs[1].grid(True)

# Plot 3: Control Input / Slew Rate Saturation
axs[2].plot(t_vec, u_history[:, 0], label='ux (Cmd Accel)')
axs[2].plot(t_vec, u_history[:, 1], label='uy (Cmd Accel)')
axs[2].axhline(msr, color='red', linestyle='--', alpha=0.5, label='Constraint')
axs[2].axhline(-msr, color='red', linestyle='--', alpha=0.5)
axs[2].set_ylabel('Acceleration (m/s²)')
axs[2].set_xlabel('Time (s)')
axs[2].set_title('Control Effort & Slew Rate Saturation')
axs[2].legend()
axs[2].grid(True)

plt.tight_layout()
plt.show()

# Plotting Acoustic Metrics 
fig, axs = plt.subplots(2, 1, figsize=(10, 10))

axs[0].plot(t_vec, target_pressure_hist, color='purple', label='Pressure at Target')
axs[0].set_ylabel('Magnitude')
axs[0].set_title('Target Pressure Magnitude')
axs[0].grid(True)
axs[0].legend()

axs[1].plot(t_vec, psll_hist, color='orange', label='Max Sidelobe Pressure')
axs[1].set_ylabel('Magnitude')
axs[1].set_xlabel('Time (s)')
axs[1].set_title('Peak Side-Lobe Level (PSLL)')
axs[1].grid(True)
axs[1].legend()

plt.tight_layout()
plt.show()
    

#%%
import matplotlib.pyplot as plt
import matplotlib.animation as animation
%matplotlib widget
import numpy as np

from models import *
from controllers import *
from utils import *

frames = 150

# --- Set up Plot ---
fig, ax = plt.subplots(figsize=(8, 6))
ax.set_xlabel('X Position (m)')
ax.set_ylabel('Y Position (m)')
ax.set_title('Dynamic Near-Field Acoustic Pressure Field')

# Initialize heatmap plot (pcolormesh)
# vmin/vmax manually scaled for visual contrast
heatmap = ax.pcolormesh(X, Y, np.zeros_like(X), cmap='inferno', shading='auto', vmin=0, vmax=N_elements/1.5)

# Plot array elements and markers
ax.scatter(ula_x, ula_y, c='cyan', marker='s', edgecolors='k', label='ULA Elements')
target_scatter, = ax.plot(target_pos[0], target_pos[1], 'ro', markersize=8, label='Target (Fixed)')
focal_scatter, = ax.plot([], [], 'cx', markersize=10, markeredgewidth=2, label='Current Focal Point')

ax.legend(loc='upper left')

def initani1():
    focal_scatter.set_data([], [])
    heatmap.set_array(np.zeros(grid_res**2))
    return heatmap, focal_scatter

def animate(i):
    target_pos = target_trajectory[i] # Comment for stating trajectory, uncomment for fixed target
    target_scatter.set_data([target_pos[0]], [target_pos[1]])

    # 1. Update controller state to move focal point towards fixed target
    u = controller.compute(target_pos, model.get_position())
    current_state = model.update(u)
    focal_pos = np.array([current_state[0], current_state[2]])
    
    # 2. Calculate the required phase shifts to focus at the current focal_pos
    focal_distances = np.sqrt((focal_pos[0] - ula_x)**2 + (focal_pos[1] - ula_y)**2)
    phase_shifts = -k * focal_distances 
    
    # 3. Compute complex pressure field over the grid
    # Broadcasting phase_shifts to match the grid shape
    phase_matrix = phase_shifts[:, np.newaxis, np.newaxis]
    
    # Superposition of spherical waves: Sum( (1/r) * e^(j*(kr + phi)) )
    complex_pressure = np.sum((1 / R) * np.exp(1j * (k * R + phase_matrix)), axis=0)
    
    # Calculate magnitude for the heatmap
    pressure_magnitude = np.abs(complex_pressure)
    
    # Update visual elements
    heatmap.set_array(pressure_magnitude.ravel())
    focal_scatter.set_data([focal_pos[0]], [focal_pos[1]])
    
    return heatmap, focal_scatter, target_scatter

ani = animation.FuncAnimation(fig, animate, init_func=initani1, frames=frames, interval=50, blit=True)
plt.show()
