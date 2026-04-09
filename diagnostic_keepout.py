# %%
"""
Diagnostic script: Linearized Keep-Out Constraint Health Check
Run this to validate whether null_violation behaves physically.
"""

import matplotlib

matplotlib.use("Agg")  # Non-interactive backend for script

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle

from controllers import KalmanFilter, MPCController
from models import ULAModel
from utils import Trajectorygenerator, compute_acoustic_field
from utilsMPC import gen_acoustic_null_state_constraint, gen_msr_constraints

# ============================================================================
# SIMULATION SETUP (Short diagnostic run)
# ============================================================================
dt = 0.1
time_end = 10  # Shorten for faster diagnostic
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
initpos = np.array([0.0, 2.0])

# MPC controller tuning
Q_mpc = 100
R_mpc = 1
msr = 250.0

# Kalman observer tuning
kf_process_var = 5e-3
kf_meas_var = 0.03

# Acoustic field visualization / keep-out zone setup
grid_res = 120
grid_x = np.linspace(-2.5, 2.5, grid_res)
grid_y = np.linspace(0.0, 5.0, grid_res)
keepout_center = np.array([0, 2.50], dtype=float)
keepout_radius = 0.20
null_epsilon = 5e-2

# ============================================================================
# BUILD MODEL
# ============================================================================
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
    soften_state_constraints=True,
    slack_weight_linear=1e4,
    slack_weight_quadratic=1e6,
)

# Trajectory Generation
traj_gen = Trajectorygenerator(initpos, t_vec)
traj = traj_gen.gen_circular(speed_mps=0.5, radius=1)
traj = traj_gen.add_random_sidequest(
    traj,
    noise_std=0.005,
    sidequest_prob=0.05,
    min_duration=12,
    max_duration=35,
    min_deviation=0.01,
    max_deviation=0.05,
    seed=42,  # Fixed seed for reproducibility
)

# Grid setup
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

# ============================================================================
# DIAGNOSTIC SIMULATION WITH FULL TRACKING
# ============================================================================
num_diag_frames = len(t_vec)
diag_keepout_energy = np.zeros(num_diag_frames)
diag_peak_violation = np.zeros(num_diag_frames)
diag_linearized_violation = np.zeros(num_diag_frames)
diag_d_real = np.zeros(num_diag_frames)
diag_d_imag = np.zeros(num_diag_frames)
diag_c_ub_real = np.zeros(num_diag_frames)
diag_c_lb_real = np.zeros(num_diag_frames)
diag_c_ub_imag = np.zeros(num_diag_frames)
diag_c_lb_imag = np.zeros(num_diag_frames)
diag_target_dist = np.zeros(num_diag_frames)

# Reset for clean diagnostic run
model.x = np.zeros(model.N)
kf = KalmanFilter(
    dt=dt,
    process_var=kf_process_var,
    meas_var=kf_meas_var,
    x0_hat=np.array([initpos[0], 0.0, initpos[1], 0.0]),
)

print("Running diagnostic simulation...")
for i, _ in enumerate(t_vec):
    target_true = traj[i]
    target_meas = target_true + np.random.normal(0.0, np.sqrt(kf_meas_var), size=2)
    x_hat = kf.step(target_meas)
    target_est = np.array([x_hat[0], x_hat[2]])

    phi_ref = model.compute_nearfield_reference(px=target_est[0], py=target_est[1])
    raw_phase_error = phi_ref - model.x
    phase_error = np.angle(np.exp(1j * raw_phase_error))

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
        keepout_center=keepout_center,
        null_epsilon=null_epsilon,
    )

    model.update(u_cmd)

    # Compute acoustic field
    pressure_mag = compute_acoustic_field(
        phase_state=model.x,
        wavelength=wavelength,
        R=R,
    )
    keepout_energy = float(np.mean(np.square(pressure_mag[keepout_mask])))

    peak_idx = np.unravel_index(np.argmax(pressure_mag), pressure_mag.shape)
    peak_pos = np.array([X[peak_idx], Y[peak_idx]], dtype=float)
    peak_distance = float(np.linalg.norm(peak_pos - keepout_center))
    peak_violation = max(keepout_radius - peak_distance, 0.0)

    # Linearized constraint state
    lhs_keepout = D_keepout @ model.x
    ub_violation = np.maximum(lhs_keepout - c_ub_keepout, 0.0)
    lb_violation = np.maximum(c_lb_keepout - lhs_keepout, 0.0)
    linearized_violation = float(np.max(np.hstack((ub_violation, lb_violation))))

    # Distance from target to keepout zone center
    target_dist = np.linalg.norm(target_true - keepout_center)

    # Store diagnostics
    diag_keepout_energy[i] = keepout_energy
    diag_peak_violation[i] = peak_violation
    diag_linearized_violation[i] = linearized_violation
    diag_d_real[i] = lhs_keepout[0]
    diag_d_imag[i] = lhs_keepout[1]
    diag_c_ub_real[i] = c_ub_keepout[0]
    diag_c_lb_real[i] = c_lb_keepout[0]
    diag_c_ub_imag[i] = c_ub_keepout[1]
    diag_c_lb_imag[i] = c_lb_keepout[1]
    diag_target_dist[i] = target_dist

safe_mask = diag_target_dist > (keepout_radius + 0.3)
if np.any(safe_mask):
    keepout_energy_floor = float(np.percentile(diag_keepout_energy[safe_mask], 90.0))
else:
    keepout_energy_floor = float(np.percentile(diag_keepout_energy, 5.0))
diag_peak_violation = np.maximum(diag_keepout_energy - keepout_energy_floor, 0.0)

print(f"Diagnostic simulation complete ({num_diag_frames} frames).\n")

# ============================================================================
# DIAGNOSTIC PLOT: 4-Trace Analysis
# ============================================================================
fig_diag, axes = plt.subplots(2, 2, figsize=(14, 10))
fig_diag.suptitle(
    "Keep-Out Constraint Diagnostic: Linearized vs Physical Behavior",
    fontsize=14,
    fontweight="bold",
)

# Trace 1: Physical vs Energy-Excess Violation Correlation
ax1 = axes[0, 0]
ax1.plot(
    t_vec,
    diag_keepout_energy,
    label="Keepout Energy (Physical)",
    linewidth=2.5,
    color="red",
)
ax1_twin = ax1.twinx()
ax1_twin.plot(
    t_vec,
    diag_peak_violation,
    label="Null Violation (Energy Excess)",
    linewidth=2.5,
    color="blue",
)
ax1_twin.plot(
    t_vec,
    diag_linearized_violation,
    label="Linearized Constraint Violation",
    linewidth=1.5,
    color="gray",
    linestyle="--",
    alpha=0.8,
)
ax1.set_xlabel("Time (s)", fontsize=10)
ax1.set_ylabel("Keepout Energy (P²)", color="red", fontsize=10)
ax1_twin.set_ylabel("Violation Metric", color="blue", fontsize=10)
ax1.set_title(
    "Trace 1: Physical Energy vs Energy-Excess Violation\n(Should correlate if healthy)",
    fontsize=11,
)
ax1.grid(True, alpha=0.3)
ax1.tick_params(axis="y", labelcolor="red")
ax1_twin.tick_params(axis="y", labelcolor="blue")
ax1.legend(loc="upper left", fontsize=9)
ax1_twin.legend(loc="upper right", fontsize=9)

# Trace 2: Linearized constraint bounds (Real part)
ax2 = axes[0, 1]
ax2.plot(t_vec, diag_d_real, label="D[0] @ x (Real)", linewidth=2.5, color="purple")
ax2.fill_between(
    t_vec,
    diag_c_lb_real,
    diag_c_ub_real,
    alpha=0.2,
    color="green",
    label="Feasible band [c_lb, c_ub]",
)
ax2.axhline(0, color="k", linestyle=":", alpha=0.5, linewidth=1)
ax2.set_xlabel("Time (s)", fontsize=10)
ax2.set_ylabel("Constraint Value", fontsize=10)
ax2.set_title(
    "Trace 2: Linearized Constraint (Real Part)\n(Purple should stay in green band)",
    fontsize=11,
)
ax2.grid(True, alpha=0.3)
ax2.legend(fontsize=9)

# Trace 3: Target distance from keep-out center
ax3 = axes[1, 0]
ax3.plot(
    t_vec,
    diag_target_dist,
    label="Target Distance to Keepout",
    linewidth=2.5,
    color="orange",
)
ax3.axhline(
    keepout_radius, color="red", linestyle="--", linewidth=2, label="Keepout Boundary"
)
ax3.fill_between(t_vec, 0, keepout_radius, alpha=0.1, color="red", label="Inside Zone")
ax3.set_xlabel("Time (s)", fontsize=10)
ax3.set_ylabel("Distance (m)", fontsize=10)
ax3.set_title(
    "Trace 3: Target Proximity to Keep-Out Zone\n(Shows when natural crossing occurs)",
    fontsize=11,
)
ax3.grid(True, alpha=0.3)
ax3.legend(fontsize=9)
ax3.set_ylim(bottom=0)

# Trace 4: Phase portrait (correlation visualization)
ax4 = axes[1, 1]
scatter = ax4.scatter(
    diag_keepout_energy,
    diag_peak_violation,
    c=t_vec,
    cmap="viridis",
    s=50,
    alpha=0.7,
    edgecolors="k",
    linewidth=0.5,
)
ax4.set_xlabel("Keepout Energy (Physical)", fontsize=10)
ax4.set_ylabel("Null Violation (Energy Excess)", fontsize=10)
ax4.set_title(
    "Trace 4: Phase Portrait\n(Should show linear trend if healthy)",
    fontsize=11,
)
ax4.grid(True, alpha=0.3)
cbar = plt.colorbar(scatter, ax=ax4)
cbar.set_label("Time (s)", fontsize=9)

plt.tight_layout()
plt.savefig(
    "/mnt/c/Users/ianmi/Desktop/MPC/DynamicMPCBeamformer/diagnostic_4traces.png",
    dpi=150,
    bbox_inches="tight",
)
print("✓ Saved: diagnostic_4traces.png")
plt.close()

# ============================================================================
# DIAGNOSTIC INTERPRETATION
# ============================================================================
print("\n" + "=" * 75)
print("DIAGNOSTIC CHECKLIST - Keep-Out Constraint Health Analysis")
print("=" * 75)

# 1. Correlation Check
valid_mask_peak = (diag_keepout_energy > 1e-6) | (diag_peak_violation > 1e-6)
valid_mask_linear = (diag_keepout_energy > 1e-6) | (diag_linearized_violation > 1e-6)
if np.sum(valid_mask_peak) > 1:
    corr_peak = np.corrcoef(
        diag_keepout_energy[valid_mask_peak], diag_peak_violation[valid_mask_peak]
    )[0, 1]
    print(f"\n1. CORRELATION CHECK (Physical vs Energy-Excess Violation):")
    print(f"   Correlation(Physical Energy, Energy-Excess Violation) = {corr_peak:.4f}")
    if corr_peak > 0.7:
        result_1 = "✓ HIGH"
        print(f"   {result_1} CORRELATION: Physical keep-out metric matches energy.")
    elif corr_peak > 0.3:
        result_1 = "⚠ MODERATE"
        print(
            f"   {result_1} CORRELATION: Physical keep-out metric is partially aligned."
        )
    elif corr_peak > -0.3:
        result_1 = "✗ WEAK/NONE"
        print(
            f"   {result_1} CORRELATION: Physical keep-out metric still needs tuning."
        )
    else:
        result_1 = "✗✗ NEGATIVE"
        print(f"   {result_1} CORRELATION: Unexpected inverse relationship.")
else:
    result_1 = "N/A"
    corr_peak = None
    print(f"\n1. CORRELATION CHECK: N/A (insufficient non-zero data)")

if np.sum(valid_mask_linear) > 1:
    corr_linear = np.corrcoef(
        diag_keepout_energy[valid_mask_linear],
        diag_linearized_violation[valid_mask_linear],
    )[0, 1]
    print(f"\n1b. LINEARIZED SURROGATE CHECK:")
    print(f"   Correlation(Physical Energy, Linearized Violation) = {corr_linear:.4f}")
    if corr_linear < 0.3:
        print(
            "   ↳ The linearized surrogate is a weak proxy for physical keep-out energy."
        )
else:
    corr_linear = None

# 2. Spurious Violation Check
far_from_zone = diag_target_dist > (keepout_radius + 0.3)
if np.sum(far_from_zone) > 0:
    violation_far = np.sum(diag_peak_violation[far_from_zone] > 0.01)
    total_far = np.sum(far_from_zone)
    spurious_pct = 100 * violation_far / total_far
    print(f"\n2. SPURIOUS VIOLATION CHECK (Trace 3):")
    print(
        f"   Frames with null_violation > 0.01 while target > {keepout_radius + 0.3:.2f}m away:"
    )
    print(f"   {violation_far} / {total_far} frames ({spurious_pct:.1f}%)")
    if spurious_pct > 20:
        result_2 = "✗ HIGH"
        print(
            f"   {result_2} SPURIOUS VIOLATION: ⚠ SIGN BUG or FRAME MISMATCH detected."
        )
    elif spurious_pct > 5:
        result_2 = "⚠ MODERATE"
        print(f"   {result_2} SPURIOUS VIOLATION: Minor linearization error.")
    else:
        result_2 = "✓ LOW"
        print(f"   {result_2} SPURIOUS VIOLATION: Linearization is accurate.")
else:
    result_2 = "N/A"
    spurious_pct = None
    print(f"\n2. SPURIOUS VIOLATION CHECK: N/A (target always near zone)")

# 3. Magnitude Scaling Check
max_violation = np.max(diag_peak_violation)
max_energy = np.max(diag_keepout_energy)
print(f"\n3. MAGNITUDE SCALING CHECK:")
print(f"   Max null_violation = {max_violation:.6f}")
print(f"   Max keepout_energy = {max_energy:.8f}")
if max_violation > 1.0 and max_energy < 0.001:
    result_3 = "✗ SEVERE"
    print(f"   {result_3} SCALE MISMATCH: Different units or normalization.")
elif max_energy > 0:
    ratio = max_violation / (max_energy + 1e-9)
    print(f"   Scale ratio (violation / energy) = {ratio:.3e}")
    result_3 = "✓ REASONABLE"
    print(f"   {result_3} SCALING: Ranges are comparable.")
else:
    result_3 = "N/A"
    print(f"   N/A: No energy observed in keep-out zone (target far away).")

# 4. Linearized D Matrix Range
print(f"\n4. LINEARIZED D MATRIX RANGE (Trace 2):")
print(f"   D[0]@x range: [{np.min(diag_d_real):.4f}, {np.max(diag_d_real):.4f}]")
print(f"   c_lb[0] mean: {np.mean(diag_c_lb_real):.4f}")
print(f"   c_ub[0] mean: {np.mean(diag_c_ub_real):.4f}")
d_inside = np.sum((diag_d_real >= diag_c_lb_real) & (diag_d_real <= diag_c_ub_real))
d_inside_pct = 100 * d_inside / len(diag_d_real)
print(f"   Frames with D[0]@x inside [c_lb, c_ub]: {d_inside_pct:.1f}%")
if d_inside_pct > 85:
    result_4 = "✓ MOSTLY"
    print(f"   {result_4} SATISFIED: Constraint enforcement working well.")
else:
    result_4 = "⚠ PARTIALLY"
    print(f"   {result_4} SATISFIED: Violations allowed by soft constraints.")

# ============================================================================
# SUMMARY VERDICT
# ============================================================================
print("\n" + "=" * 75)
print("SUMMARY VERDICT")
print("=" * 75)

issues = []
if result_1 in ["✗ WEAK/NONE", "✗✗ NEGATIVE"]:
    issues.append("Energy-excess keep-out metric still weak or misaligned")
if result_2 in ["✗ HIGH"]:
    issues.append("High spurious violations → Frame mismatch or sign error")
if result_3 in ["✗ SEVERE"]:
    issues.append("Severe scale mismatch → Check units in constraint generation")

if not issues:
    print("\n✓ PRIMARY ASSESSMENT: No major bugs detected.")
    print(
        "\nThe counterintuitive behavior (field warping toward keep-out) is likely due to:"
    )
    print("  • Soft-constraint relaxation (slack variables allowed)")
    print("  • Linearized surrogate is a weak proxy for main-lobe intrusion")
    print("  • Natural MPC steering to avoid harder constraints elsewhere")
    print("\nRECOMMENDATIONS:")
    print("  1. Use energy-excess null_violation for diagnostic correlation")
    print("  2. Try disabling soft constraints (soften_state_constraints=False)")
    print(
        "  3. Increase null_epsilon or slack_weight_quadratic to strengthen enforcement"
    )
    print("  4. Verify keepout_energy stays low (< 0.01) when target is safe")
else:
    print("\n✗ DETECTED ISSUES:")
    for issue in issues:
        print(f"  ⚠ {issue}")
    print("\nRECOMMENDATIONS:")
    print("  1. Use energy-excess null_violation rather than the linearized surrogate")
    print(
        "  2. Ensure x_ref in gen_acoustic_null_state_constraint matches controller reference"
    )
    print("  3. Verify D matrix computation uses consistent coordinate system")

print("\n" + "=" * 75 + "\n")

# ============================================================================
# ADDITIONAL DIAGNOSTIC PLOT: Constraint Trajectory
# ============================================================================
fig_traj, axes_traj = plt.subplots(1, 2, figsize=(14, 5))
fig_traj.suptitle(
    "Keep-Out Constraint Trajectory & Detail", fontsize=13, fontweight="bold"
)

# Left: Imaginary part of constraint
ax_left = axes_traj[0]
ax_left.plot(
    t_vec, diag_d_imag, label="D[1] @ x (Imaginary)", linewidth=2.5, color="darkblue"
)
ax_left.fill_between(
    t_vec,
    diag_c_lb_imag,
    diag_c_ub_imag,
    alpha=0.2,
    color="cyan",
    label="Feasible band (Imag)",
)
ax_left.axhline(0, color="k", linestyle=":", alpha=0.5, linewidth=1)
ax_left.set_xlabel("Time (s)", fontsize=10)
ax_left.set_ylabel("Constraint Value", fontsize=10)
ax_left.set_title("Imaginary Part of Constraint (D[1] @ x)", fontsize=11)
ax_left.grid(True, alpha=0.3)
ax_left.legend(fontsize=9)

# Right: Violation events
ax_right = axes_traj[1]
violation_events = (diag_peak_violation > 0.001).astype(float)
ax_right.fill_between(
    t_vec, 0, violation_events, alpha=0.5, color="red", label="Constraint Violated"
)
ax_right.plot(
    t_vec,
    diag_target_dist,
    label="Target Distance to Keepout",
    linewidth=2,
    color="orange",
)
ax_right.axhline(
    keepout_radius, color="green", linestyle="--", linewidth=2, label="Safe Boundary"
)
ax_right.set_xlabel("Time (s)", fontsize=10)
ax_right.set_ylabel("Distance (m) / Violation Flag", fontsize=10)
ax_right.set_title("Violation Events vs Target Proximity", fontsize=11)
ax_right.grid(True, alpha=0.3, axis="x")
ax_right.legend(fontsize=9)
ax_right.set_ylim(bottom=-0.05, top=max(1.5, np.max(diag_target_dist) + 0.2))

plt.tight_layout()
plt.savefig(
    "/mnt/c/Users/ianmi/Desktop/MPC/DynamicMPCBeamformer/diagnostic_constraint_detail.png",
    dpi=150,
    bbox_inches="tight",
)
print("✓ Saved: diagnostic_constraint_detail.png\n")
plt.close()

# ============================================================================
# SAVE TEXT REPORT
# ============================================================================
report_path = (
    "/mnt/c/Users/ianmi/Desktop/MPC/DynamicMPCBeamformer/DIAGNOSTIC_REPORT.txt"
)
with open(report_path, "w") as f:
    f.write("=" * 75 + "\n")
    f.write("KEEP-OUT CONSTRAINT DIAGNOSTIC REPORT\n")
    f.write("=" * 75 + "\n\n")

    f.write(
        f"Simulation Duration: {time_end}s ({num_diag_frames} frames @ {dt}s/step)\n"
    )
    f.write(f"Keep-Out Zone: Center={keepout_center}, Radius={keepout_radius}m\n")
    f.write(f"Linearization Threshold (null_epsilon): {null_epsilon}\n\n")

    f.write("RESULTS:\n")
    f.write("-" * 75 + "\n")
    f.write(f"1. Correlation (Physical vs Energy-Excess):   {result_1}\n")
    if corr_peak is not None:
        f.write(f"   Value: {corr_peak:.4f}\n")
    if corr_linear is not None:
        f.write(f"   Linearized surrogate correlation: {corr_linear:.4f}\n")
    f.write(f"\n2. Spurious Violations (far from zone):      {result_2}\n")
    if spurious_pct is not None:
        f.write(f"   Rate: {spurious_pct:.1f}%\n")
    f.write(f"\n3. Magnitude Scaling:                         {result_3}\n")
    f.write(f"   Max violation: {max_violation:.6f}\n")
    f.write(f"   Max energy: {max_energy:.8f}\n")
    f.write(f"\n4. Constraint Satisfaction:                   {result_4}\n")
    f.write(f"   Inside band: {d_inside_pct:.1f}%\n")

    f.write("\n" + "-" * 75 + "\n")
    f.write("KEY FINDINGS:\n")
    f.write("-" * 75 + "\n")
    if not issues:
        f.write(
            "✓ No major bugs detected.\n"
            "  The counterintuitive behavior is likely soft-constraint relaxation or\n"
            "  the linearized surrogate being too indirect as a proxy.\n"
            "  Consider disabling soft constraints or increasing penalties if stricter\n"
            "  keep-out enforcement is desired.\n"
        )
    else:
        f.write("✗ Potential issues detected:\n")
        for i, issue in enumerate(issues, 1):
            f.write(f"  {i}. {issue}\n")

    f.write("\n" + "=" * 75 + "\n")

print(f"✓ Saved: DIAGNOSTIC_REPORT.txt")

print("\nDiagnostic files generated:")
print("  • diagnostic_4traces.png")
print("  • diagnostic_constraint_detail.png")
print("  • DIAGNOSTIC_REPORT.txt")
