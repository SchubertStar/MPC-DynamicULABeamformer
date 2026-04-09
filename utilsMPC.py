import numpy as np
from qpsolvers import solve_qp
from scipy.linalg import solve_discrete_are as solve_discrete_are
from numpy.linalg import inv as inv
from scipy import linalg as la
from scipy.optimize import linprog


def gen_prediction_matrices(Ad, Bd, N):
    dim_x = Ad.shape[0]
    dim_u = Bd.shape[1]

    T = np.zeros(((dim_x * (N + 1), dim_x)))
    S = np.zeros(((dim_x * (N + 1), dim_u * N)))

    # Condensing
    power_matricies = []
    power_matricies.append(np.eye(dim_x))
    for k in range(N):
        power_matricies.append(power_matricies[k] @ Ad)

    for k in range(N + 1):
        T[k * dim_x : (k + 1) * dim_x, :] = power_matricies[k]
        for j in range(N):
            if k > j:
                S[k * dim_x : (k + 1) * dim_x, j * dim_u : (j + 1) * dim_u] = (
                    power_matricies[k - j - 1] @ Bd
                )

    return T, S


def gen_cost_matrices(Q, R, P, T, S, x0, x_ref_seq, N):
    """
    Generates QP cost matrices, tracking an N-step dynamic reference trajectory.
    """
    dim_x = Q.shape[0]

    Q_bar = np.zeros(((dim_x * (N + 1), dim_x * (N + 1))))
    Q_bar[-dim_x:, -dim_x:] = P
    Q_bar[: dim_x * N, : dim_x * N] = np.kron(np.eye(N), Q)
    R_bar = np.kron(np.eye(N), R)

    H = S.T @ Q_bar @ S + R_bar

    # h vector computes the deviation from the moving reference sequence
    h = S.T @ Q_bar @ (T @ x0 - x_ref_seq)

    H = 0.5 * (H + H.T)  # Ensure strict symmetry for QP solver
    return H, h


def gen_constraint_matrices(
    x0,
    A,
    B,
    T,
    S,
    N,
    u_lb,
    u_ub,
    D=None,
    c_lb=None,
    c_ub=None,
    return_state_split=False,
):
    """
    Builds condensed inequality constraints G u <= g.

    Includes:
    - input bounds for each stage k = 0..N-1
    - optional state bounds D x_k in [c_lb, c_ub] for k = 1..N
    """
    dim_x = A.shape[0]
    dim_u = B.shape[1]

    # Input bounds
    Iu = np.eye(N * dim_u)
    G_u = np.vstack([Iu, -Iu])
    g_u = np.hstack([np.tile(u_ub, N), -np.tile(u_lb, N)])

    # Optional state bounds
    if D is None or c_lb is None or c_ub is None:
        if return_state_split:
            return G_u, g_u, None, None
        return G_u, g_u

    D = np.asarray(D, dtype=float)
    c_lb = np.asarray(c_lb, dtype=float).reshape(-1)
    c_ub = np.asarray(c_ub, dtype=float).reshape(-1)

    # Apply state constraints to predicted states x_1..x_N (exclude fixed x_0)
    T_x = T[dim_x:, :]
    S_x = S[dim_x:, :]
    D_bar = np.kron(np.eye(N), D)

    G_x_upper = D_bar @ S_x
    g_x_upper = np.tile(c_ub, N) - D_bar @ (T_x @ x0)

    G_x_lower = -D_bar @ S_x
    g_x_lower = -np.tile(c_lb, N) + D_bar @ (T_x @ x0)

    G_x = np.vstack([G_x_upper, G_x_lower])
    g_x = np.hstack([g_x_upper, g_x_lower])

    G = np.vstack([G_u, G_x])
    g = np.hstack([g_u, g_x])

    if return_state_split:
        return G, g, G_x, g_x
    return G, g


def solve_condensed_mpc(
    x0,
    A,
    B,
    Q,
    R,
    P,
    N,
    u_lb,
    u_ub,
    x_ref_seq=None,
    D=None,
    c_lb=None,
    c_ub=None,
    terminal_G=None,
    terminal_g=None,
    with_terminal_constraint=False,
    soften_state_constraints=False,
    slack_weight_linear=1e4,
    slack_weight_quadratic=1e6,
):
    """
    Solves the condensed MPC problem.
    Supports dynamic trajectory tracking and a polyhedral terminal invariant set.
    """
    dim_x = A.shape[0]
    dim_u = B.shape[1]

    # Handle missing reference (defaults to regulating to the origin)
    if x_ref_seq is None:
        x_ref_seq = np.zeros(dim_x * (N + 1))
    elif x_ref_seq.ndim == 2:
        x_ref_seq = x_ref_seq.flatten()

    T, S = gen_prediction_matrices(A, B, N)

    # Generate cost using the full reference sequence
    H, h = gen_cost_matrices(Q, R, P, T, S, x0, x_ref_seq, N)
    G, g, G_x, g_x = gen_constraint_matrices(
        x0,
        A,
        B,
        T,
        S,
        N,
        u_lb,
        u_ub,
        D,
        c_lb,
        c_ub,
        return_state_split=True,
    )

    n_input_rows = 2 * N * dim_u
    G_u = G[:n_input_rows, :]
    g_u = g[:n_input_rows]

    G_term_u = None
    g_term_u = None
    # --- 1. Polyhedral Terminal Set (Inequality Constraint) ---
    # Enforces G_mpi * x_N <= g_mpi
    if terminal_G is not None and terminal_g is not None:
        T_N = T[-dim_x:, :]
        S_N = S[-dim_x:, :]

        G_term_u = terminal_G @ S_N
        g_term_u = terminal_g - (terminal_G @ T_N @ x0)

    # Optional softening for state constraints only:
    # G_x u <= g_x  -->  G_x u - s <= g_x, s >= 0
    use_slack = bool(soften_state_constraints and G_x is not None and g_x is not None)
    if use_slack:
        n_u = H.shape[0]
        n_s = G_x.shape[0]

        H_aug = np.zeros((n_u + n_s, n_u + n_s))
        H_aug[:n_u, :n_u] = H
        H_aug[n_u:, n_u:] = float(slack_weight_quadratic) * np.eye(n_s)
        h_aug = np.hstack([h, float(slack_weight_linear) * np.ones(n_s)])

        G_aug_u = np.hstack([G_u, np.zeros((G_u.shape[0], n_s))])
        G_aug_soft = np.hstack([G_x, -np.eye(n_s)])
        G_aug_slack_nonneg = np.hstack([np.zeros((n_s, n_u)), -np.eye(n_s)])

        G_blocks = [G_aug_u, G_aug_soft, G_aug_slack_nonneg]
        g_blocks = [g_u, g_x, np.zeros(n_s)]

        if G_term_u is not None and g_term_u is not None:
            G_blocks.append(np.hstack([G_term_u, np.zeros((G_term_u.shape[0], n_s))]))
            g_blocks.append(g_term_u)

        G = np.vstack(G_blocks)
        g = np.hstack(g_blocks)

        H = 0.5 * (H_aug + H_aug.T)
        h = h_aug
    else:
        G_blocks = [G_u]
        g_blocks = [g_u]

        if G_x is not None and g_x is not None:
            G_blocks.append(G_x)
            g_blocks.append(g_x)

        if G_term_u is not None and g_term_u is not None:
            G_blocks.append(G_term_u)
            g_blocks.append(g_term_u)

        G = np.vstack(G_blocks)
        g = np.hstack(g_blocks)

    # --- 2. Point Terminal Constraint (Equality Constraint) ---
    # Strictly enforces x_N = 0. Do not use simultaneously with the MPI set.
    Gf = None
    gf = None

    if with_terminal_constraint:
        Gf = S[-dim_x:, :]
        gf = -T[-dim_x:, :] @ x0

    if use_slack and Gf is not None:
        Gf = np.hstack([Gf, np.zeros((Gf.shape[0], n_s))])

    # Solve QP
    z_bar = solve_qp(H, h, A=Gf, b=gf, G=G, h=g, solver="quadprog")

    # Handle Infeasibility
    if z_bar is None:
        return None, None

    if use_slack:
        u_bar = z_bar[: N * dim_u]
    else:
        u_bar = z_bar

    # Reconstruct predicted state trajectory
    x_bar = T @ x0 + S @ u_bar
    x_bar = x_bar.reshape((N + 1, dim_x))
    u_bar = u_bar.reshape((N, dim_u))

    return x_bar, u_bar


def compute_mpi_set(Ad, Bd, Q, R, D, c_lb, c_ub, u_lb, u_ub):

    # 1. Compute LQR Gain K and closed-loop dynamics Ak
    P = solve_discrete_are(Ad, Bd, Q, R)
    K = inv(R + Bd.T @ P @ Bd) @ (Bd.T @ P @ Ad)
    Ak = Ad - Bd @ K

    # 2. Initialize O_0 constraints (Base State and Input limits)
    G = np.vstack([D, -D, -K, K])
    g = np.hstack([c_ub, -c_lb, u_ub, -u_lb])

    nx = Ad.shape[0]
    # linprog assumes variables are >= 0 by default. We must un-bound them.
    bounds = [(None, None)] * nx

    # 3. Backward Reachability Iteration
    max_iters = 100
    for iteration in range(max_iters):
        # Calculate candidates for the one-step backward reachable set
        G_candidates = G @ Ak
        g_candidates = g

        added_new_constraint = False

        # Evaluate each candidate row for redundancy against the current set
        for i in range(G_candidates.shape[0]):
            c = -G_candidates[
                i, :
            ]  # linprog strictly minimizes; minimize -c is maximize c
            b_val = g_candidates[i]

            # LP: Maximize the candidate vector's projection within the current safe set
            res = linprog(c, A_ub=G, b_ub=g, bounds=bounds, method="highs")

            if res.success:
                max_val = -res.fun  # Revert the sign to get the true maximum

                # Tolerance used to prevent floating-point infinite loops
                if max_val > b_val + 1e-6:
                    # Constraint is active. Append to the current minimal set.
                    G = np.vstack([G, G_candidates[i, :]])
                    g = np.append(g, b_val)
                    added_new_constraint = True
            else:
                # If LP fails, the polyhedron is either empty or unbounded.
                pass

        # Termination Condition: O_{i+1} == O_i
        if not added_new_constraint:
            print(
                f"MPI set converged after {iteration} iterations. Final shape: {G.shape}"
            )
            return G, g

    print("Warning: MPI set computation reached maximum iterations without converging.")
    return G, g


def gen_acoustic_null_state_constraint(x_ref, px_int, py_int, ula_x, ula_y, wavelength, epsilon_thresh):
    """
    Calculates the linearized D matrix and bounded c vectors to enforce 
    an acoustic keep-out zone in the near-field.
    
    Args:
        x_ref (np.ndarray): Current ideal target phase vector (size M).
        px_int (float): X-coordinate of the obstacle.
        py_int (float): Y-coordinate of the obstacle.
        ula_x (np.ndarray): X-coordinates of the ULA elements (size M).
        ula_y (np.ndarray): Y-coordinates of the ULA elements (size M).
        wavelength (float): Acoustic wavelength.
        epsilon_thresh (float): Maximum allowed acoustic amplitude threshold.
        
    Returns:
        D (np.ndarray): Linearized constraint matrix (2 x M).
        c_lb (np.ndarray): Lower bound vector (size 2).
        c_ub (np.ndarray): Upper bound vector (size 2).
    """
    M = len(ula_x)
    
    # 1. Exact Euclidean distance from array elements to the obstacle
    distances_int = np.sqrt((px_int - ula_x)**2 + (py_int - ula_y)**2)
    
    # 2. Physical spatial phase of the obstacle
    a = - (2 * np.pi / wavelength) * distances_int
    
    # 3. Phase difference for Taylor expansion (evaluated at x_ref)
    delta = a - x_ref
    S = np.sin(delta)
    C = np.cos(delta)
    
    # 4. Construct D matrix (Row 0: Real derivative, Row 1: Imaginary derivative)
    D = np.zeros((2, M))
    D[0, :] = S   
    D[1, :] = -C  
    
    # 5. Calculate the nominal constants for the Taylor series
    c_real = np.sum(C - x_ref * S)
    c_imag = np.sum(S + x_ref * C)
    
    # 6. Enforce the linearized complex pressure around zero:
    #    -epsilon <= D x + c <= +epsilon  ->  c_lb <= D x <= c_ub
    c_ub = np.array([epsilon_thresh - c_real, epsilon_thresh - c_imag])
    c_lb = np.array([-epsilon_thresh - c_real, -epsilon_thresh - c_imag])
    
    return D, c_lb, c_ub

def gen_msr_constraints(u_max, u_ref, M):
    """
    Calculates the shifted Maximum Slew Rate (MSR) / input constraints 
    for the error-state MPC formulation.
    
    Args:
        u_max (float): The absolute physical slew rate / input limit of the hardware.
        u_ref (np.ndarray): The steady-state input required to hold the target reference (size M).
        M (int): Number of array elements.
        
    Returns:
        u_lb_tilde (np.ndarray): Shifted lower bound vector for the error state (size M).
        u_ub_tilde (np.ndarray): Shifted upper bound vector for the error state (size M).
    """
    # 1. Define absolute physical hardware bounds
    u_ub = u_max * np.ones(M)
    u_lb = -u_max * np.ones(M)
    
    # 2. Shift bounds relative to the steady-state reference input
    u_lb_tilde = u_lb - u_ref
    u_ub_tilde = u_ub - u_ref
    
    # 3. Feasibility Check: Ensure the target isn't beyond hardware limits
    # If u_ref exceeds u_max, the upper bound becomes lower than the lower bound, 
    # making the QP instantly infeasible.
    if np.any(u_lb_tilde > 0) or np.any(u_ub_tilde < 0):
        print("WARNING: u_ref exceeds absolute hardware limits (u_max). The QP will be infeasible.")
        
    return u_lb_tilde, u_ub_tilde