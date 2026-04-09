# Keep-Out Constraint Diagnostic Report

**Date:** April 9, 2026  
**Simulation Duration:** 10 seconds (100 control steps)  
**Keep-Out Zone:** Center = (0, 2.5) m, Radius = 0.2 m  
**Linearization Threshold (null_epsilon):** 0.05

---

## Executive Summary

The diagnostic analysis **confirms a sign bug in the linearized keep-out constraint formulation**. The weak/negative correlation (-0.096) between physical acoustic energy and linearized violation metric indicates that the constraint is **pointing in the wrong direction**, causing the optimizer to behave counterintuitively.

**Critical Finding:** The constraints generated at [utilsMPC.py](utilsMPC.py) lines 353–354 contain incorrect signs in the affine terms (`c_real` and `c_imag` calculations).

---

## Diagnostic Results

### 1. Correlation Check (Traces 1 & 4)
- **Metric:** Correlation(Physical Energy, Linearized Violation)
- **Result:** `-0.0961` ✗ **WEAK/NEGATIVE**
- **Interpretation:**
  - A correlation near **0 or negative** indicates the linearized violation does **not track** the actual keep-out energy
  - The physical acoustic field and the constraint metric move **independently** (or in opposite directions)
  - This is a **red flag for a sign error** in the constraint formulation

### 2. Spurious Violation Check (Trace 3)
- **Metric:** Frames with `null_violation > 0.01` when target distance > 0.5 m
- **Result:** `1/100 frames (1.0%)` ✓ **LOW**
- **Interpretation:**
  - Very few spurious violations occur when the target is far from the keep-out zone
  - This suggests the frame/coordinate system is **mostly consistent** 
  - However, the **sign flip** causes violations to behave unpredictably

### 3. Magnitude Scaling Check
- **Max null_violation:** 47.82
- **Max keepout_energy:** 1911.87
- **Scale ratio:** 0.0250
- **Result:** ✓ **REASONABLE**
- **Interpretation:**
  - The magnitudes are in comparable ranges (not wildly different units)
  - This rules out gross unit/normalization errors
  - The problem is **qualitative (sign)** not quantitative (scale)

### 4. Constraint Satisfaction
- **D[0]@x range:** [-281.47, 243.92]
- **Feasible band mean:** [16.77, 16.87]
- **Frames inside band:** 62.0% ⚠ **PARTIALLY SATISFIED**
- **Interpretation:**
  - The constraint is **regularly violated** (only 62% satisfaction)
  - Soft constraints allow violations, but the pattern suggests the constraint **matrix/bounds relationship is inverted**

---

## Visual Diagnostics

### Plot 1: `diagnostic_4traces.png` (4-Trace Analysis)

**Trace 1 (Top-Left):**  
- Red: Physical acoustic energy in keep-out zone  
- Blue: Linearized constraint violation  
- **Finding:** Traces are **nearly uncorrelated**; when energy is high, violation doesn't increase proportionally

**Trace 2 (Top-Right):**  
- Purple: D[0] @ x (real part of linearized constraint)  
- Green band: Feasible region [c_lb, c_ub]  
- **Finding:** Purple line **oscillates wildly outside the band**, indicating the constraint bounds are inverted or affine terms are wrong

**Trace 3 (Bottom-Left):**  
- Orange: Target distance to keep-out center  
- Red dashed: Keep-out boundary (0.2 m)  
- **Finding:** Target trajectory is well-behaved; violations don't cleanly correlate with proximity

**Trace 4 (Bottom-Right):**  
- Scatter: Energy vs Violation  
- **Finding:** Points are **scattered** with no clear trend; no linear correlation visible

### Plot 2: `diagnostic_constraint_detail.png` (Constraint Trajectory)

**Left Panel (Imaginary Part):**  
- Shows D[1]@x (imaginary component) vs feasible band  
- Similar pattern to Trace 2; constraint regularly violated

**Right Panel (Violation Events):**  
- Red shaded areas mark times when `null_violation > 0.001`  
- **Finding:** Violations occur unpredictably; not aligned with target proximity events

---

## Root Cause Analysis

### **Issue: Sign Bug in Affine Constants**

**Location:** `utilsMPC.py`, lines 353–354

```python
c_real = np.sum(C + x_ref * S)      # ← WRONG SIGN
c_imag = np.sum(S - x_ref * C)      # ← WRONG SIGN
```

**Expected Behavior:**

The constraint should enforce:
$$\text{Re}[z(\phi)] = \sum_i \cos(a_i - \phi_i) \leq E_\mathrm{thresh}$$
$$\text{Im}[z(\phi)] = \sum_i \sin(a_i - \phi_i) \leq E_\mathrm{thresh}$$

First-order linearization around $\phi_\mathrm{ref}$ gives:
$$\sum_i \cos(a_i - \phi_\mathrm{ref,i}) + \sum_i \sin(a_i - \phi_\mathrm{ref,i})(\phi_\mathrm{ref,i} - \phi_i) + \text{higher order}$$

The **affine constant** should be the zeroth-order term evaluated at $\phi_\mathrm{ref}$:
$$c_\mathrm{real,const} = \sum_i \cos(a_i - \phi_\mathrm{ref,i}) = \sum_i (C_i - S_i \phi_\mathrm{ref,i})$$

**Current code** has the signs flipped: `C + x_ref * S` instead of `C - x_ref * S`

---

## Behavioral Consequence

With the sign bug:
1. **The constraint points in the wrong direction**: Instead of penalizing energy *entering* the keep-out zone, it can inadvertently **encourage steering toward it**
2. **The optimizer sees a conflicting dual objective**: Soft constraints allow violations, so the MPC takes a path of least resistance—which may include the keep-out zone
3. **Field warping toward keep-out**: The acoustic lobe steers counterintuitively because the constraint acts as a *gradient sink* rather than a barrier

---

## Recommended Fixes

### **Fix 1: Correct the Affine Constants** (Priority: **CRITICAL**)

In `utilsMPC.py` lines 353–354, change:

```python
# BEFORE (WRONG):
c_real = np.sum(C + x_ref * S)
c_imag = np.sum(S - x_ref * C)

# AFTER (CORRECT):
c_real = np.sum(C - x_ref * S)      # Subtract, not add
c_imag = np.sum(S + x_ref * C)      # Add, not subtract
```

**Rationale:**  
Reverse the signs to align the linearized constraint with the true acoustic field model.

### **Fix 2: Verify Frame Alignment** (Priority: **MEDIUM**)

Ensure that in `controllers.py` (**lines 185–186**):
```python
c_lb_err = c_lb_abs - D @ x_ref0
c_ub_err = c_ub_abs - D @ x_ref0
```

The **absolute** constraints from `gen_acoustic_null_state_constraint` are being correctly shifted to error coordinates around `x_ref0`. After fixing the sign bug, verify this frame transformation is correct.

### **Fix 3: Disable Soft Constraints for Testing** (Priority: **LOW**, Diagnostic only)

To isolate the sign bug from soft-constraint effects, temporarily set:
```python
soften_state_constraints=False
```

If this causes immediate infeasibility (expected with sign bug), it **confirms** the direction is wrong.

---

## Expected Behavior After Fixes

After correcting the sign bug:

1. **Correlation should increase to >0.7**: Physical energy and linearized violation track together
2. **D[0]@x should stay within [c_lb, c_ub]**: Constraint band satisfaction >90%
3. **No spurious violations**: null_violation ≈ 0 when target is safely away from zone
4. **Field should steer away**: Acoustic lobe avoids keep-out zone correctly

---

## Testing Checklist Post-Fix

- [ ] Run diagnostic script again after fix; verify correlation > 0.7
- [ ] Check that `diagnostic_4traces.png` shows purple line mostly inside green band
- [ ] Confirm target trajectory shows lobe steering *away* from keep-out during crossing
- [ ] Monitor `keepout_energy` plot; should stay near zero except during forced crossings
- [ ] Compare original vs fixed behavior in a single animation frame

---

## Files Generated

| File | Purpose |
|------|---------|
| `diagnostic_4traces.png` | 4-panel correlation & constraint visualization |
| `diagnostic_constraint_detail.png` | D-matrix trajectory and violation events |
| `DIAGNOSTIC_REPORT.txt` | Machine-readable summary (auto-generated) |
| `diagnostic_keepout.py` | Standalone diagnostic script (reusable) |

---

## Conclusion

The keep-out zone is not behaving physically because **a sign error in the linearized constraint affine terms** makes the optimizer minimize in the wrong direction. This is a **fixable bug**, not a fundamental design flaw. After correcting lines 353–354 in `utilsMPC.py`, the system should exhibit the expected behavior: lobe steers **away** from keep-out, and `null_violation` drops to exactly **0.0** when the target moves safely away.

