import numpy as np

class ULAModel:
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

