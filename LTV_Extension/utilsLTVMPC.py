def gen_prediction_matrices_ltv(A, B_seq, N):
    """
    Generates prediction matrices T and S for a Linear Time-Varying system.
    A is constant, B_seq contains N time-varying input matrices.
    """
    dim_x = A.shape[0]
    dim_u = B_seq[0].shape[1]  # 256 hardware elements

    T = np.zeros((dim_x * N, dim_x))
    S = np.zeros((dim_x * N, dim_u * N))

    # Precompute A powers for efficiency
    A_powers = [np.linalg.matrix_power(A, i) for i in range(N + 1)]

    for i in range(N):
        row_start = i * dim_x
        row_end = (i + 1) * dim_x

        # T matrix formulation (Natural response)
        T[row_start:row_end, :] = A_powers[i + 1]

        # S matrix block formulation (Forced response with varying B)
        for j in range(i + 1):
            col_start = j * dim_u
            col_end = (j + 1) * dim_u

            # Convolution: S_{i,j} = A^(i - j) * B_j
            S[row_start:row_end, col_start:col_end] = A_powers[i - j] @ B_seq[j]

    return T, S

def gen_constraint_matrices(
    x0, A, B, T, S, N, u_lb, u_ub, D=None, c_lb=None, c_ub=None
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

    G = np.vstack([G_u, G_x_upper, G_x_lower])
    g = np.hstack([g_u, g_x_upper, g_x_lower])
    return G, g

def solve_condensed_mpc_ltv(
    x0,
    A,
    B_seq,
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
):
    """
    Solves the condensed MPC problem for Linear Time-Varying systems.
    Supports dynamic trajectory tracking and a polyhedral terminal invariant set.
    """
    dim_x = A.shape[0]
    dim_u = B_seq[0].shape[1]

    # Handle missing reference (defaults to regulating to the origin)
    if x_ref_seq is None:
        x_ref_seq = np.zeros(dim_x * (N + 1))
    elif x_ref_seq.ndim == 2:
        x_ref_seq = x_ref_seq.flatten()

    # Generate Time-Varying Predictions
    T, S = gen_prediction_matrices_ltv(A, B_seq, N)

    # Generate cost matrices
    H, h = gen_cost_matrices(Q, R, P, T, S, x0, x_ref_seq, N)
    G, g = gen_constraint_matrices(x0, A, B_seq[0], T, S, N, u_lb, u_ub, D, c_lb, c_ub)

    # --- 1. Polyhedral Terminal Set (Inequality Constraint) ---
    if terminal_G is not None and terminal_g is not None:
        T_N = T[-dim_x:, :]
        S_N = S[-dim_x:, :]

        G_term_u = terminal_G @ S_N
        g_term_u = terminal_g - (terminal_G @ T_N @ x0)

        G = np.vstack([G, G_term_u])
        g = np.hstack([g, g_term_u])

    # --- 2. Point Terminal Constraint (Equality Constraint) ---
    Gf = None
    gf = None

    if with_terminal_constraint:
        Gf = S[-dim_x:, :]
        gf = -T[-dim_x:, :] @ x0

    # Solve QP
    u_bar = solve_qp(H, h, A=Gf, b=gf, G=G, h=g, solver="quadprog")

    # Handle Infeasibility
    if u_bar is None:
        return None, None

    # Reconstruct predicted state trajectory
    x_bar = T @ x0 + S @ u_bar
    x_bar = x_bar.reshape((N, dim_x))
    u_bar = u_bar.reshape((N, dim_u))

    return x_bar, u_bar