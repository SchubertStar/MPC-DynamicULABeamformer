from mimetypes import init
from pyclbr import Class

import numpy as np


def compute_acoustic_field(current_state, ula_x, ula_y, k, R):
    """
    Compute complex acoustic pressure field.
    Returns: pressure_magnitude
    """

    focal_pos = np.array([current_state[0], current_state[2]])
    focal_distances = np.sqrt((focal_pos[0] - ula_x) ** 2 + (focal_pos[1] - ula_y) ** 2)

    phase_shifts = -k * focal_distances
    phase_matrix = phase_shifts[:, np.newaxis, np.newaxis]

    complex_pressure = np.sum((1 / R) * np.exp(1j * (k * R + phase_matrix)), axis=0)
    pressure_magnitude = np.abs(complex_pressure)

    return pressure_magnitude


def compute_target_pressure(pressure_magnitude, target_pos, grid_x, grid_y):
    """
    Compute target pressure magnitude.

    Returns: target_pressure
    """
    tx_idx = np.argmin(np.abs(grid_x - target_pos[0]))
    ty_idx = np.argmin(np.abs(grid_y - target_pos[1]))
    target_pressure = pressure_magnitude[ty_idx, tx_idx]
    return target_pressure


def compute_psll(pressure_magnitude, X, Y):
    """
    Compute peak side-lobe level.

    Returns: psll
    """
    max_idx = np.unravel_index(np.argmax(pressure_magnitude), pressure_magnitude.shape)
    peak_x, peak_y = X[max_idx], Y[max_idx]

    mask_radius = 0.2
    dist_from_peak = np.sqrt((X - peak_x) ** 2 + (Y - peak_y) ** 2)
    masked_pressure = np.where(dist_from_peak < mask_radius, 0, pressure_magnitude)
    psll = np.max(masked_pressure)
    return psll


class TrajectoryGenerator:
    """Utility class to generate target trajectories for testing."""

    def __init__(self, initpos, t_vec):
        self.t_vec = t_vec
        self.xpos, self.ypos = initpos[0], initpos[1]

    def generate_linear(self, speed=[0.1, 0.1]):
        return np.array(
            [[self.xpos + speed[0] * t, self.ypos + speed[1] * t] for t in self.t_vec]
        )

    def generate_circular(self, radius=0.5, speed=1):
        return np.array(
            [
                [
                    self.xpos + radius * np.cos(speed * np.pi * t / 10),
                    self.ypos + radius * np.sin(speed * np.pi * t / 10),
                ]
                for t in self.t_vec
            ]
        )

    def generate_square(self, side_length=1.0, speed=1):
        half_side = side_length / 2
        corners = np.array(
            [
                [self.xpos - half_side, self.ypos - half_side],
                [self.xpos + half_side, self.ypos - half_side],
                [self.xpos + half_side, self.ypos + half_side],
                [self.xpos - half_side, self.ypos + half_side],
            ]
        )

        if len(self.t_vec) == 0:
            return np.empty((0, 2))
        if len(self.t_vec) == 1:
            return corners[[0]]

        t_min, t_max = self.t_vec[0], self.t_vec[-1]
        if t_max == t_min:
            phase = np.zeros(len(self.t_vec))
        else:
            phase = (speed * (self.t_vec - t_min) / (t_max - t_min)) % 1.0

        perimeter = 4 * side_length
        distance = phase * perimeter
        segment_idx = np.floor(distance / side_length).astype(int)
        segment_idx = np.clip(segment_idx, 0, 3)
        local_u = (distance - segment_idx * side_length) / side_length

        next_idx = (segment_idx + 1) % 4
        start = corners[segment_idx]
        end = corners[next_idx]

        return start + (end - start) * local_u[:, np.newaxis]

    def generate_figure_eight(self, radius=0.5, speed=1):
        return np.array(
            [
                [
                    self.xpos + radius * np.sin(speed * np.pi * t / 10),
                    self.ypos + radius * np.sin(speed * np.pi * t / 20),
                ]
                for t in self.t_vec
            ]
        )

    def generate_random_walk(self, step_size=0.05):
        trajectory = []
        current_pos = np.array([self.xpos, self.ypos])
        for t in self.t_vec:
            step = np.random.uniform(-step_size, step_size, size=2)
            current_pos += step
            trajectory.append(current_pos.copy())
        return np.array(trajectory)

    def generate_mpc_text_trajectory(self, scale=1.0, num_points=None):
        """Generate a continuous trajectory spelling 'MPC'.

        Parameters
        ----------
        scale : float
            Uniform scale applied to the letter templates.
        num_points : int or None
            Total number of output samples along the path. If None, uses
            len(self.t_vec) so it naturally matches simulation time steps.
        """
        letters = []
        x_offset = self.xpos  # Start from initial x position
        y_offset = self.ypos  # Start from initial y position

        # Letter 'M'
        m_points = np.array([[0, 0], [0, 1], [0.5, 0.5], [1, 1], [1, 0]])
        m_points = m_points * scale
        m_points[:, 0] += x_offset
        m_points[:, 1] += y_offset
        letters.append(m_points)
        x_offset += 1.5 * scale

        # Letter 'P'
        p_points = np.array([[0, 0], [0, 1], [0.5, 1], [0.5, 0.5], [0, 0.5]])
        p_points = p_points * scale
        p_points[:, 0] += x_offset
        p_points[:, 1] += y_offset
        letters.append(p_points)
        x_offset += 1 * scale

        # Letter 'C'
        c_points = np.array([[0.5, 0], [0, 0], [0, 1], [0.5, 1]])
        c_points = c_points * scale
        c_points[:, 0] += x_offset
        c_points[:, 1] += y_offset
        letters.append(c_points)

        control_points = np.concatenate(letters, axis=0)

        if num_points is None:
            num_points = len(self.t_vec)
        num_points = int(max(2, num_points))

        segment_vectors = np.diff(control_points, axis=0)
        segment_lengths = np.linalg.norm(segment_vectors, axis=1)
        cumulative = np.concatenate(([0.0], np.cumsum(segment_lengths)))
        total_length = cumulative[-1]

        if total_length < 1e-12:
            return np.repeat(control_points[[0]], num_points, axis=0)

        sample_dist = np.linspace(0.0, total_length, num_points)
        x_interp = np.interp(sample_dist, cumulative, control_points[:, 0])
        y_interp = np.interp(sample_dist, cumulative, control_points[:, 1])

        return np.column_stack((x_interp, y_interp))

    def add_randomness(self, trajectory, noise_std=0.05):
        noise = np.random.normal(0, noise_std, trajectory.shape)
        noise = np.cumsum(noise, axis=0)  # Cumulative to create smoother noise

        return trajectory + noise

    def add_random_sidequest(
        self,
        trajectory,
        noise_std=0.01,
        sidequest_prob=0.03,
        min_duration=12,
        max_duration=35,
        min_deviation=0.10,
        max_deviation=0.35,
        seed=None,
    ):
        """Add temporary path deviations and return to the main trajectory.

        The generated path simulates a person briefly detouring to inspect
        something and then rejoining the original route.
        """
        base = np.asarray(trajectory, dtype=float)
        if base.ndim != 2 or base.shape[1] != 2:
            raise ValueError("trajectory must have shape (N, 2)")

        n_points = len(base)
        if n_points < 3:
            return base.copy()

        if min_duration < 3:
            min_duration = 3
        if max_duration < min_duration:
            max_duration = min_duration
        if min_deviation < 0:
            min_deviation = 0.0
        if max_deviation < min_deviation:
            max_deviation = min_deviation

        rng = np.random.default_rng(seed)
        offsets = np.zeros_like(base)

        i = 1
        cooldown_until = 1
        while i < n_points - 1:
            if i < cooldown_until:
                i += 1
                continue

            if rng.random() >= sidequest_prob:
                i += 1
                continue

            duration = int(rng.integers(min_duration, max_duration + 1))
            end_idx = min(i + duration, n_points - 1)
            count = end_idx - i + 1
            if count < 3:
                break

            tangent = base[min(i + 1, n_points - 1)] - base[max(i - 1, 0)]
            tangent_norm = np.linalg.norm(tangent)
            if tangent_norm < 1e-9:
                tangent = np.array([1.0, 0.0])
                tangent_norm = 1.0
            tangent = tangent / tangent_norm

            # Perpendicular direction for temporary "look at art" detour.
            normal = np.array([-tangent[1], tangent[0]])
            normal *= rng.choice([-1.0, 1.0])

            peak = rng.uniform(min_deviation, max_deviation)
            u = np.linspace(0.0, 1.0, count)
            profile = np.sin(np.pi * u)
            offsets[i : end_idx + 1] += profile[:, np.newaxis] * (peak * normal)

            gap = int(rng.integers(max(2, min_duration // 2), min_duration + 1))
            cooldown_until = end_idx + gap
            i = end_idx + 1

        result = base + offsets

        if noise_std > 0:
            result += rng.normal(0.0, noise_std, size=result.shape)

        return result
