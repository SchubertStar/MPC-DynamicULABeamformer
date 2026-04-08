import numpy as np
from scipy.linalg import solve_discrete_are

from utilsMPC import *


class PIDController:
    """PID controller for phase-vector regulation with derivative low-pass filtering."""

    def __init__(self, max_slew_rate, Kp, Ki, Kd, dt, deriv_filter_alpha=None):
        self.max_slew_rate = float(max_slew_rate)
        self.Kp = float(Kp)
        self.Ki = float(Ki)
        self.Kd = float(Kd)
        self.dt = float(dt)
        self.deriv_filter_alpha = deriv_filter_alpha

        self.integral_err = None
        self.prev_err = None
        self.derivative_err_filt = None

    def _ensure_state_shape(self, error):
        if self.integral_err is None or self.integral_err.shape != error.shape:
            self.integral_err = np.zeros_like(error, dtype=float)
            self.prev_err = np.zeros_like(error, dtype=float)
            self.derivative_err_filt = np.zeros_like(error, dtype=float)

    def set_deriv_filter_alpha(self, alpha):
        self.deriv_filter_alpha = alpha

    def reset(self):
        self.integral_err = None
        self.prev_err = None
        self.derivative_err_filt = None

    def compute(self, error):
        """Compute a phase correction from a precomputed phase-error vector."""
        error = np.asarray(error, dtype=float)
        self._ensure_state_shape(error)

        self.integral_err += error * self.dt
        derivative_err = (error - self.prev_err) / self.dt

        if self.deriv_filter_alpha is not None:
            self.derivative_err_filt = (
                self.deriv_filter_alpha * derivative_err
                + (1.0 - self.deriv_filter_alpha) * self.derivative_err_filt
            )
            derivative_term = self.derivative_err_filt
        else:
            derivative_term = derivative_err

        u = (
            (self.Kp * error)
            + (self.Ki * self.integral_err)
            + (self.Kd * derivative_term)
        )
        u = np.clip(u, -self.max_slew_rate, self.max_slew_rate)

        self.prev_err = error
        return u


class MPCController:
    """
    Phase-domain MPC for ULAModel array control.

    The controller predicts hardware phase states and computes absolute phase commands.
    Constraints are supplied externally at each control step.
    """

    def __init__(
        self,
        model,
        N,
        Q,
        R,
        pos_bounds=None,
        terminal_set=None,
        null_epsilon=5e-2,
        soften_state_constraints=False,
        slack_weight_linear=1e4,
        slack_weight_quadratic=1e6,
    ):
        self.model = model
        self.dt = float(model.dt)
        self.N = int(N)
        self.Ad = model.Ad
        self.Bd = model.Bd
        self.dim_x = self.Ad.shape[0]

        self.Q = np.asarray(Q, dtype=float)
        self.R = np.asarray(R, dtype=float)
        # Terminal cost for stable unconstrained linear dynamics.
        self.P = solve_discrete_are(self.Ad, self.Bd, self.Q, self.R)

        self.null_epsilon = float(null_epsilon)
        self.pos_bounds = pos_bounds  # kept for API compatibility
        self.soften_state_constraints = bool(soften_state_constraints)
        self.slack_weight_linear = float(slack_weight_linear)
        self.slack_weight_quadratic = float(slack_weight_quadratic)

        self.G_term = None
        self.g_term = None
        if terminal_set is not None:
            self.set_terminal_set(*terminal_set)

    def set_terminal_set(self, G_term, g_term):
        """Set terminal polyhedral set Gx <= g for the prediction terminal state."""
        G_term = np.asarray(G_term, dtype=float)
        g_term = np.asarray(g_term, dtype=float).reshape(-1)

        self.G_term = G_term
        self.g_term = g_term

    def compute(
        self,
        target,
        current_state=None,
        keepout_center=None,
        null_epsilon=None,
        msr_bounds=None,
        acoustic_constraints=None,
        soften_state_constraints=None,
        slack_weight_linear=None,
        slack_weight_quadratic=None,
    ):
        """
        Compute the next absolute phase command for ULAModel.

        Args:
            target: Current target position (2,), usually from Kalman estimate.
            current_state: Optional phase state override. Defaults to model.x.
            keepout_center: Optional obstacle point (px, py) to auto-generate acoustic null constraints.
            null_epsilon: Optional keep-out bound override.
            msr_bounds: Optional tuple (u_lb_tilde, u_ub_tilde) from gen_msr_constraints.
            acoustic_constraints: Optional tuple (D, c_lb, c_ub) from gen_acoustic_null_state_constraint.
            soften_state_constraints: Optional override to enable/disable soft state constraints.
            slack_weight_linear: Optional override for linear slack penalty.
            slack_weight_quadratic: Optional override for quadratic slack penalty.

        Returns:
            np.ndarray: Absolute phase command vector u(k), shape (N_elements,).
        """
        x_abs = (
            self.model.x
            if current_state is None
            else np.asarray(current_state, dtype=float)
        )
        x_abs = x_abs.reshape(self.dim_x)

        target = np.asarray(target, dtype=float)
        if target.ndim == 2:
            target = target[0, :]
        if target.shape != (2,):
            raise ValueError("target must be shape (2,)")

        x_ref0 = self.model.compute_nearfield_reference(px=target[0], py=target[1])

        # Error-state formulation around the first horizon reference.
        # e(k) = x(k) - x_ref0, v(k) = u(k) - x_ref0
        x0_err = x_abs - x_ref0
        x_ref_seq_err = np.zeros((self.N + 1) * self.dim_x)

        # Input constraints from shifted MSR bounds.
        if msr_bounds is None:
            raise ValueError(
                "msr_bounds must be provided as (u_lb_tilde, u_ub_tilde)."
            )

        u_lb_tilde, u_ub_tilde = msr_bounds
        u_lb_tilde = np.asarray(u_lb_tilde, dtype=float).reshape(self.dim_x)
        u_ub_tilde = np.asarray(u_ub_tilde, dtype=float).reshape(self.dim_x)

        if np.any(u_lb_tilde > u_ub_tilde):
            raise ValueError("Inconsistent msr_bounds: some u_lb_tilde > u_ub_tilde")

        D = None
        c_lb_err = None
        c_ub_err = None

        # State constraints from acoustic null linearization.
        if acoustic_constraints is not None:
            D, c_lb_abs, c_ub_abs = acoustic_constraints
            D = np.asarray(D, dtype=float)
            c_lb_abs = np.asarray(c_lb_abs, dtype=float).reshape(-1)
            c_ub_abs = np.asarray(c_ub_abs, dtype=float).reshape(-1)
            c_lb_err = c_lb_abs - D @ x_ref0
            c_ub_err = c_ub_abs - D @ x_ref0
        elif keepout_center is not None:
            keepout_center = np.asarray(keepout_center, dtype=float).reshape(2)
            eps = self.null_epsilon if null_epsilon is None else float(null_epsilon)
            D, c_lb_abs, c_ub_abs = gen_acoustic_null_state_constraint(
                x_ref=x_ref0,
                px_int=keepout_center[0],
                py_int=keepout_center[1],
                ula_x=self.model.ula_x,
                ula_y=self.model.ula_y,
                wavelength=self.model.wavelength,
                epsilon_thresh=eps,
            )
            c_lb_err = c_lb_abs - D @ x_ref0
            c_ub_err = c_ub_abs - D @ x_ref0

        terminal_G = None
        terminal_g = None
        if self.G_term is not None and self.g_term is not None:
            terminal_G = self.G_term
            terminal_g = self.g_term - self.G_term @ x_ref0

        soft_state = (
            self.soften_state_constraints
            if soften_state_constraints is None
            else bool(soften_state_constraints)
        )
        slack_lin = (
            self.slack_weight_linear
            if slack_weight_linear is None
            else float(slack_weight_linear)
        )
        slack_quad = (
            self.slack_weight_quadratic
            if slack_weight_quadratic is None
            else float(slack_weight_quadratic)
        )

        _, u_bar_err = solve_condensed_mpc(
            x0=x0_err,
            A=self.Ad,
            B=self.Bd,
            Q=self.Q,
            R=self.R,
            P=self.P,
            N=self.N,
            u_lb=u_lb_tilde,
            u_ub=u_ub_tilde,
            x_ref_seq=x_ref_seq_err,
            D=D,
            c_lb=c_lb_err,
            c_ub=c_ub_err,
            terminal_G=terminal_G,
            terminal_g=terminal_g,
            soften_state_constraints=soft_state,
            slack_weight_linear=slack_lin,
            slack_weight_quadratic=slack_quad,
        )

        if u_bar_err is None:
            # Diagnose likely source of infeasibility by progressively relaxing constraints.
            _, u_no_acoustic = solve_condensed_mpc(
                x0=x0_err,
                A=self.Ad,
                B=self.Bd,
                Q=self.Q,
                R=self.R,
                P=self.P,
                N=self.N,
                u_lb=u_lb_tilde,
                u_ub=u_ub_tilde,
                x_ref_seq=x_ref_seq_err,
                D=None,
                c_lb=None,
                c_ub=None,
                terminal_G=terminal_G,
                terminal_g=terminal_g,
                soften_state_constraints=soft_state,
                slack_weight_linear=slack_lin,
                slack_weight_quadratic=slack_quad,
            )

            wide = 1e6 * np.ones(self.dim_x)
            _, u_wide = solve_condensed_mpc(
                x0=x0_err,
                A=self.Ad,
                B=self.Bd,
                Q=self.Q,
                R=self.R,
                P=self.P,
                N=self.N,
                u_lb=-wide,
                u_ub=wide,
                x_ref_seq=x_ref_seq_err,
                D=None,
                c_lb=None,
                c_ub=None,
                terminal_G=terminal_G,
                terminal_g=terminal_g,
                soften_state_constraints=soft_state,
                slack_weight_linear=slack_lin,
                slack_weight_quadratic=slack_quad,
            )

            if u_no_acoustic is not None:
                print("Warning: QP infeasible with acoustic constraints; consider relaxing null_epsilon or moving keep-out point.")
            elif u_wide is not None:
                print("Warning: QP infeasible with provided msr_bounds; check units/scaling of external MSR limits.")
            else:
                print("Warning: QP infeasible even with relaxed bounds; check model/terminal constraints conditioning.")

            return x_ref0.copy()

        # Convert first error-state input back to absolute command.
        return u_bar_err[0, :] + x_ref0

class KalmanFilter:
    """Constant-velocity Kalman filter for 2D target position estimation."""

    def __init__(
        self,
        dt,
        process_var=1e-2,
        meas_var=2e-3,
        x0_hat=None,
        P0=None,
    ):
        self.dt = float(dt)

        # State: [px, vx, py, vy]
        self.Ad = np.array(
            [
                [1.0, self.dt, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, self.dt],
                [0.0, 0.0, 0.0, 1.0],
            ]
        )
        self.Cd = np.array(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
            ]
        )

        q = float(process_var)
        r = float(meas_var)
        self.Q = q * np.eye(4)
        self.R = r * np.eye(2)

        if x0_hat is None:
            self.x_hat = np.zeros(4)
        else:
            self.x_hat = np.asarray(x0_hat, dtype=float).reshape(4)

        if P0 is None:
            self.P = np.eye(4)
        else:
            self.P = np.asarray(P0, dtype=float)

    def predict(self):
        self.x_hat = self.Ad @ self.x_hat
        self.P = self.Ad @ self.P @ self.Ad.T + self.Q
        return self.x_hat

    def update(self, y_meas):
        y_meas = np.asarray(y_meas, dtype=float).reshape(2)

        innovation = y_meas - (self.Cd @ self.x_hat)
        S = self.Cd @ self.P @ self.Cd.T + self.R
        K = self.P @ self.Cd.T @ np.linalg.inv(S)

        self.x_hat = self.x_hat + K @ innovation
        self.P = (np.eye(4) - K @ self.Cd) @ self.P
        return self.x_hat

    def step(self, y_meas):
        self.predict()
        return self.update(y_meas)

    def get_position(self):
        return np.array([self.x_hat[0], self.x_hat[2]])
        return np.array([self.x_hat[0], self.x_hat[2]])
        return np.array([self.x_hat[0], self.x_hat[2]])
