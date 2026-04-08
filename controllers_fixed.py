import numpy as np
import scipy.linalg as la

from utilsMPC import *


class PIDController:
    """PID controller for target tracking with derivative low-pass filter."""

    def __init__(self, max_slew_rate, Kp, Ki, Kd, dt=None, deriv_filter_alpha=None):
        self.max_slew_rate = max_slew_rate
        self.Kp = Kp
        self.Ki = Ki
        self.Kd = Kd
        self.integral_err = np.zeros(2)
        self.prev_err = np.zeros(2)
        self.dt = dt

        # Derivative low-pass filter parameter
        # deriv_filter_alpha in [0, 1]: higher values = more responsive (less filtering)
        # If None, no filtering is applied (use raw derivative)
        self.deriv_filter_alpha = deriv_filter_alpha
        self.derivative_err_filt = np.zeros(2)

    def set_dt(self, dt):
        self.dt = dt

    def set_deriv_filter_alpha(self, alpha):
        """Set the derivative low-pass filter coefficient."""
        self.deriv_filter_alpha = alpha

    def compute(self, target_pos, current_pos):
        """Compute control input."""
        if self.dt is None:
            raise ValueError(
                "PIDController dt is not set. Pass dt to constructor or call set_dt(dt) before compute()."
            )

        error = target_pos - current_pos
        self.integral_err += error * self.dt
        derivative_err = (error - self.prev_err) / self.dt

        # Apply low-pass filter to derivative term if alpha is specified
        if self.deriv_filter_alpha is not None:
            self.derivative_err_filt = (
                self.deriv_filter_alpha * derivative_err
                + (1.0 - self.deriv_filter_alpha) * self.derivative_err_filt
            )
            derivative_err_term = self.derivative_err_filt
        else:
            derivative_err_term = derivative_err

        u = (
            (self.Kp * error)
            + (self.Ki * self.integral_err)
            + (self.Kd * derivative_err_term)
        )
        u = np.clip(u, -self.max_slew_rate, self.max_slew_rate)

        self.prev_err = error
        return u


class MPCController:
    """
    Model Predictive Controller for 2D acoustic target tracking.
    Uses a condensed QP formulation and terminal cost computed via DARE.
    """

    def __init__(self, model, N, Q, R, u_max, pos_bounds, terminal_set=None):
        self.dt = model.dt
        self.N = N
        self.Ad = model.Ad
        self.Bd = model.Bd

        self.Q = Q
        self.R = R

        # Compute terminal cost P via Discrete Algebraic Riccati Equation (DARE)
        # Guarantees nominal stability for the unconstrained infinite-horizon problem
        self.P = la.solve_discrete_are(self.Ad, self.Bd, self.Q, self.R)

        # Input Constraints (Slew Rate / Acceleration limit)
        self.u_lb = -np.ones(2) * u_max
        self.u_ub = np.ones(2) * u_max

        # State Constraints (Spatial bounding box: [px_min, px_max, py_min, py_max])
        # Mapping matrix D picks out the position states px and py
        self.D = np.array([[1, 0, 0, 0], [0, 0, 1, 0]])

        self.c_lb = np.array([pos_bounds[0], pos_bounds[2]])
        self.c_ub = np.array([pos_bounds[1], pos_bounds[3]])

        self.G_term = None
        self.g_term = None
        if terminal_set is not None:
            self.set_terminal_set(*terminal_set)

    def set_terminal_set(self, G_term, g_term):
        """Set terminal polyhedral set Gx <= g for the prediction terminal state."""
        G_term = np.asarray(G_term, dtype=float)
        g_term = np.asarray(g_term, dtype=float).reshape(-1)

        if G_term.ndim != 2:
            raise ValueError("G_term must be a 2D array")
        if G_term.shape[1] != self.Ad.shape[0]:
            raise ValueError("G_term must have one column per state")
        if G_term.shape[0] != g_term.shape[0]:
            raise ValueError("G_term and g_term must have the same number of rows")

        self.G_term = G_term
        self.g_term = g_term

    def compute(self, target, current_state):
        """
        Computes the optimal acceleration by formulating a regulation problem
        around the target position.
        """
        # Formulate tracking as a regulation problem to the origin (error state)
        x_ref_first = np.array([target[0, 0], 0.0, target[0, 1], 0.0])
        x0_err = current_state - x_ref_first

        x_ref_seq_abs = np.zeros((self.N + 1, 4))
        x_ref_seq_abs[0, :] = x_ref_first
        x_ref_seq_abs[1:, 0] = target[:, 0]
        x_ref_seq_abs[1:, 2] = target[:, 1]

        x_ref_seq_err = x_ref_seq_abs - x_ref_first

        c_lb_err = self.c_lb - target[0, :]
        c_ub_err = self.c_ub - target[0, :]

        terminal_G = None
        terminal_g = None
        if self.G_term is not None and self.g_term is not None:
            # Convert absolute terminal set to error coordinates around x_ref_first.
            terminal_G = self.G_term
            terminal_g = self.g_term - self.G_term @ x_ref_first

        x_bar, u_bar = solve_condensed_mpc(
            x0=x0_err,
            A=self.Ad,
            B=self.Bd,
            Q=self.Q,
            R=self.R,
            P=self.P,
            N=self.N,
            u_lb=self.u_lb,
            u_ub=self.u_ub,
            x_ref_seq=x_ref_seq_err,
            D=self.D,
            c_lb=c_lb_err,
            c_ub=c_ub_err,
            terminal_G=terminal_G,
            terminal_g=terminal_g,
        )

        # Extract the first control move (Fallback to 0 if solver fails)
        if u_bar is not None:
            return u_bar[0, :]
        else:
            print("Warning: QP Solver failed/infeasible.")
            return np.zeros(2)


class TrajectoryKalmanFilter:
    def __init__(self, Ad, Bd, Cd, Q_kf, R_kf, x0_hat):
        self.Ad = Ad
        self.Bd = Bd
        self.Cd = Cd
        self.Q = Q_kf  # Process noise covariance
        self.R = R_kf  # Measurement noise covariance

        self.x_hat = x0_hat
        self.P = np.eye(Ad.shape[0])

    def step(self, u, y_meas):
        # 1. Predict (A priori)
        x_pred = self.Ad @ self.x_hat + self.Bd @ u
        P_pred = self.Ad @ self.P @ self.Ad.T + self.Q

        # 2. Update (A posteriori)
        y_pred = self.Cd @ x_pred
        innovation = y_meas - y_pred

        S = self.Cd @ P_pred @ self.Cd.T + self.R
        K = P_pred @ self.Cd.T @ np.linalg.inv(S)

        self.x_hat = x_pred + K @ innovation
        self.P = (np.eye(self.Ad.shape[0]) - K @ self.Cd) @ P_pred

        return self.x_hat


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
