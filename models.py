import numpy as np

class ULAModel:
    """Discrete-time linear hardware model for array phase shifters with near-field mapping."""

    def __init__(self, ula_x, ula_y, tau, dt, wavelength):
        self.ula_x = np.array(ula_x, dtype=float)
        self.ula_y = np.array(ula_y, dtype=float)
        self.N = len(ula_x) 
        self.tau = tau
        self.dt = dt
        self.wavelength = wavelength

        # Exact ZOH Discretization of the first-order hardware lag
        # State x: Actual phases. Input u: Commanded phases
        self.Ad = np.exp(-self.dt / self.tau) * np.eye(self.N)
        self.Bd = (1 - np.exp(-self.dt / self.tau)) * np.eye(self.N)

        # State: [\phi_1, ..., \phi_N]^T (The actual physical phase of each element)
        self.x = np.zeros(self.N)

    def update(self, u):
        """
        Updates the hardware phases given the commanded phase inputs.
        x(k+1) = Ad * x(k) + Bd * u(k)
        """
        self.x = self.Ad @ self.x + self.Bd @ u
        return self.x

    def compute_nearfield_reference(self, px, py):
        """
        The Bridge: Converts a 2D Cartesian target position into the 1D phase reference vector.
        Uses exact spherical wave (near-field) Euclidean distances.
        """
        # 1. Calculate exact Euclidean distance from target to each element
        distances = np.sqrt((px - self.ula_x)**2 + (py - self.ula_y)**2)
        
        # 2. Convert distance to phase shift: phi = -(2 * pi / lambda) * d
        ideal_phases = - (2 * np.pi / self.wavelength) * distances
        
        # 3. Normalize phases (Anchor the center element to 0 rad)
        # This prevents the absolute phase values from winding up to infinity 
        # as the target moves further away.
        center_idx = self.N // 2
        normalized_phases = ideal_phases - ideal_phases[center_idx]
        
        return normalized_phases

# Possible Extension: Model embeds the spatial coordinates ($p_x, p_y$) directly into the state vector and attempts 
# to linearize the highly non-linear spatial domain using a Jacobian pseudo-inverse ($J = dp / d\phi$). Enables, the
# non-linear dynamics of the acoustic field to be approximated as a linear time-varying system along the reference 
# trajectory, allowing for LTV MPC to be applied.

class ULAModelLTV:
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
