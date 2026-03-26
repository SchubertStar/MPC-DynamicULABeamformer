import numpy as np
from qpsolvers import solve_qp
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

import numpy as np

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
    G, g = gen_constraint_matrices(x0, A, B, T, S, N, u_lb, u_ub, D, c_lb, c_ub)

    # --- 1. Polyhedral Terminal Set (Inequality Constraint) ---
    # Enforces G_mpi * x_N <= g_mpi
    if terminal_G is not None and terminal_g is not None:
        T_N = T[-dim_x:, :]
        S_N = S[-dim_x:, :]

        G_term_u = terminal_G @ S_N
        g_term_u = terminal_g - (terminal_G @ T_N @ x0)

        G = np.vstack([G, G_term_u])
        g = np.hstack([g, g_term_u])

    # --- 2. Point Terminal Constraint (Equality Constraint) ---
    # Strictly enforces x_N = 0. Do not use simultaneously with the MPI set.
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
    x_bar = x_bar.reshape((N + 1, dim_x))
    u_bar = u_bar.reshape((N, dim_u))

    return x_bar, u_bar


def remove_zero_rows(A, b):
    """
    Removes rows of A that are all zeros and the corresponding elements in b.
    """
    keeprows = np.any(A, axis=1)
    A = A[keeprows, :]
    b = b[keeprows]

    return A, b


def proj_single_input(G, H, psi):
    # Define the sets by basing on the i-th column of H

    I_0 = np.where(H == 0)[0]
    I_p = np.where(H > 0)[0]
    I_m = np.where(H < 0)[0]

    # Set the row of matrix [P gamma]

    # Define C
    C = np.hstack((G, psi))

    # Define row by row [P gamma]
    aux = []
    for i in I_0:
        aux.append(C[i])

    for i in I_p:
        for j in I_m:
            aux.append(H[i] * C[j] - H[j] * C[i])

    # Return the desired matrix/vector
    aux = np.array(aux)
    P = aux[:, :-1]
    gamma = aux[:, [-1]]

    P, gamma = remove_zero_rows(P, gamma)

    return P, gamma


def fm_elim(G, H, psi):
    """
    Performs one step of Fourier-Motzkin elimination for inequality constraints.
    """
    I0 = np.where(H == 0)[0]
    Ip = np.where(H > 0)[0]
    Im = np.where(H < 0)[0]

    E = np.hstack([G, psi])
    Ee = np.vstack([E[I0, :], np.kron(H[Ip], E[Im, :]) - np.kron(E[Ip, :], H[Im])])
    P = Ee[:, :-1]
    gamma = np.expand_dims(Ee[:, -1], axis=1)
    P, gamma = remove_zero_rows(P, gamma)

    return P, gamma


def proj_input(G, H, psi, N, dim_u):
    G_i = np.hstack((G, H[:, :-1]))
    H_i = np.expand_dims(H[:, -1], axis=1)
    psi_i = psi

    for i in range(N * dim_u, 0, -1):
        P_i, gamma_i = proj_single_input(G_i, H_i, psi_i)
        # P_i, gamma_i = fm_elim(G_i, H_i, psi_i)

        G_i = P_i[:, :-1]
        H_i = np.expand_dims(P_i[:, -1], axis=1)
        psi_i = gamma_i

    return P_i, gamma_i


def compute_mpi_set(Ad, Bd, Q, R, D, c_lb, c_ub, u_lb, u_ub):

    # 1. Compute LQR Gain K and closed-loop dynamics Ak
    P = la.solve_discrete_are(Ad, Bd, Q, R)
    K = la.inv(R + Bd.T @ P @ Bd) @ (Bd.T @ P @ Ad)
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

# LTV Utils (Not Working, and Extension):

def solve_condensed_mpc_ltv(
    x0, A, B_seq, Q, R, P, N,
    u_lb, u_ub,
    x_ref_seq=None,
    D=None, c_lb=None, c_ub=None,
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


def gen_prediction_matrices_ltv(A, B_seq, N):
    """
    Generates prediction matrices T and S for a Linear Time-Varying system.
    A is constant, B_seq contains N time-varying input matrices.
    """
    dim_x = A.shape[0]
    dim_u = B_seq[0].shape[1] # 256 hardware elements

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