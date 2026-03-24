import numpy as np


class ULAModelc:
    """Represents the 2D target tracking dynamics."""

    def __init__(self, dt):

        self.dt = dt
        # State: [px, vx, py, vy]^T
        self.x = np.array([0.0, 0.0, 1.0, 0.0])

        # Continuous-time system matrices
        self.Ac = np.array([[0, 1, 0, 0], [0, 0, 0, 0], [0, 0, 0, 1], [0, 0, 0, 0]])

        self.Bc = np.array([[0, 0], [1, 0], [0, 0], [0, 1]])

    def update(self, u):
        """Update state with control input u."""
        dx = self.Ac @ self.x + self.Bc @ u
        self.x += dx * self.dt
        return self.x

    def get_position(self):
        return np.array([self.x[0], self.x[2]])


class ULAModeld:
    """Represents the discrete-time 2D target tracking dynamics using exact ZOH."""

    def __init__(self, dt):
        self.dt = dt
        # State: [px, vx, py, vy]^T
        self.x = np.array([0.0, 0.0, 1.0, 0.0])

        # Exact Discrete-time State Transition Matrix (A_d)
        self.Ad = np.array([[1, dt, 0, 0], [0, 1, 0, 0], [0, 0, 1, dt], [0, 0, 0, 1]])

        # Exact Discrete-time Input Matrix (B_d)
        self.Bd = np.array([[0.5 * dt**2, 0], [dt, 0], [0, 0.5 * dt**2], [0, dt]])

    def update(self, u):
        """Update state using exact discrete difference equation: x(k+1) = Ad*x(k) + Bd*u(k)"""
        self.x = self.Ad @ self.x + self.Bd @ u
        return self.x

    def get_position(self):
        return np.array([self.x[0], self.x[2]])

# Possible Extension: Add a more complex nonlinear model that incorporates acoustic field effects directly 
# into the state dynamics, allowing for more accurate MPC predictions at the cost of increased computational complexity.
class ULAModelAL:
    """Discrete-time linearized acoustic model mapping element phase shifts to focal position."""

    def __init__(self, ula_x, ula_y, k, eq_pos=[0.0, 1.0]):
        self.k = k
        self.ula_x = np.array(ula_x, dtype=float)
        self.ula_y = np.array(ula_y, dtype=float)
        self.N = len(ula_x)  # Number of array elements
        self.eq_pos = np.array(eq_pos, dtype=float)

        # Linearize around equilibrium position (A is Identity for pure kinematics)
        self.A = np.eye(2)
        self.B = self._compute_jacobian(self.eq_pos)

        # State: [px, py]^T
        self.x = np.copy(self.eq_pos)
        # Store absolute phases to simulate the real hardware states
        self.current_phases = np.zeros(self.N)

    def _compute_jacobian(self, pos):
        """
        Analytically computes B matrix (J = dp / dphi) at a given position.
        Uses the pseudo-inverse of the spatial phase derivative matrix H.
        """
        px, py = pos
        r = np.sqrt((px - self.ula_x) ** 2 + (py - self.ula_y) ** 2)

        # H matrix (d\phi / dp) [size: N x 2]
        H = np.zeros((self.N, 2))
        H[:, 0] = -self.k * (px - self.ula_x) / r
        H[:, 1] = -self.k * (py - self.ula_y) / r

        # J is the pseudo-inverse mapping phase changes back to coordinate changes
        J = np.linalg.pinv(H)  # [size: 2 x N]
        return J

    def update(self, delta_phi):
        """Update focal state and hardware phases given phase change inputs."""
        self.x = self.A @ self.x + self.B @ delta_phi
        self.current_phases += delta_phi
        return self.x

    def get_position(self):
        return np.array([self.x[0], self.x[1]])
