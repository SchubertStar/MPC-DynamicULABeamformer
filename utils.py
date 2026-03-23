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

def compute_spatial_error(pressure_magnitude, target_pos, X, Y):
    """
    Compute main lobe spatial error.

    Returns: spatial_error, peak_x, peak_y
    """
    max_idx = np.unravel_index(np.argmax(pressure_magnitude), pressure_magnitude.shape)
    peak_x, peak_y = X[max_idx], Y[max_idx]
    spatial_error = np.linalg.norm(np.array([peak_x, peak_y]) - target_pos)
    return spatial_error, peak_x, peak_y