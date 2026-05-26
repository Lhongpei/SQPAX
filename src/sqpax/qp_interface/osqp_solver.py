"""OSQP backend for SQP QP subproblems.

OSQP (Operator-Splitting QP) is an ADMM-based QP solver — a different
first-order family from PDHCG, mature and well-tested. Useful as:

- A bound-aware QP reference (the dense KKT backend does not handle bounds)
- A cross-check on PDHCG: same primal/dual convention, different algorithm
- A baseline for "first-order QP backend" comparisons in benchmarks

OSQP solves
    min  1/2 dᵀ P d + qᵀ d
    s.t. l ≤ A d ≤ u

We translate the SQP QP
    min  1/2 dᵀ H d + gᵀ d
    s.t. A_eq d + c = 0           ⇒  -c ≤ A_eq d ≤ -c
         d_lb ≤ d ≤ d_ub          ⇒  stacked into [A_eq; I]
"""
import time
import numpy as np
import scipy.sparse as sp

from sqpax.qp_interface.base import QPSolverInterface, QPProblem, QPSolution


class OSQPSolver(QPSolverInterface):
    """OSQP-based QP backend."""

    def __init__(
        self,
        opt_tol: float = 1e-7,
        feas_tol: float = 1e-7,
        max_iter: int = 20000,
        verbose: bool = False,
        polish: bool = True,
        **options,
    ):
        self.opt_tol = opt_tol
        self.feas_tol = feas_tol
        self.max_iter = max_iter
        self.verbose = verbose
        self.polish = polish
        super().__init__(**options)

    def _check_availability(self):
        import osqp  # noqa: F401

    def solve(self, qp: QPProblem, warm_start=None) -> QPSolution:
        import osqp

        n = len(qp.g)
        m_eq = len(qp.c)

        # P matrix (must be sparse upper-triangular for OSQP ≥ 1.0)
        if qp.H_sparse is not None:
            P_full = qp.H_sparse.tocsc()
        elif qp.H is not None:
            P_full = sp.csc_matrix(qp.H)
        else:
            P_full = sp.eye(n, format='csc')
        P = sp.triu(P_full, format='csc')

        # Stack equality constraints + variable bounds into one [A_full; lb; ub]
        A_eq = qp.A.tocsc() if sp.issparse(qp.A) else sp.csc_matrix(qp.A)

        # Equality rows: -c ≤ A_eq d ≤ -c
        eq_lb = -np.asarray(qp.c, dtype=np.float64)
        eq_ub = -np.asarray(qp.c, dtype=np.float64)

        # Bound rows: d_lb ≤ I d ≤ d_ub (only if bounds present)
        if qp.d_lb is not None or qp.d_ub is not None:
            I = sp.eye(n, format='csc')
            d_lb = qp.d_lb if qp.d_lb is not None else np.full(n, -np.inf)
            d_ub = qp.d_ub if qp.d_ub is not None else np.full(n,  np.inf)
            A_stack = sp.vstack([A_eq, I], format='csc')
            l_stack = np.concatenate([eq_lb, d_lb])
            u_stack = np.concatenate([eq_ub, d_ub])
            n_bound_rows = n
        else:
            A_stack = A_eq
            l_stack = eq_lb
            u_stack = eq_ub
            n_bound_rows = 0

        t0 = time.time()
        try:
            prob = osqp.OSQP()
            prob.setup(
                P, np.asarray(qp.g, dtype=np.float64), A_stack, l_stack, u_stack,
                verbose=self.verbose,
                eps_abs=self.opt_tol, eps_rel=self.opt_tol,
                eps_prim_inf=self.feas_tol, eps_dual_inf=self.feas_tol,
                max_iter=self.max_iter,
                polishing=self.polish,
            )

            if warm_start is not None:
                try:
                    primal, dual = warm_start
                    prob.warm_start(x=np.asarray(primal),
                                    y=np.asarray(dual))
                except Exception:
                    pass

            res = prob.solve()
            d_sol = np.asarray(res.x, dtype=np.float64)

            # OSQP returns dual y for ALL rows of A_stack (eq + bound).
            # OSQP sign convention: stationarity is P x + q + A^T y = 0
            # (plus convention, same as our SQP code).
            y_all = np.asarray(res.y, dtype=np.float64)
            lam_eq = y_all[:m_eq]

            # Bound multipliers from the identity-block rows we appended.
            # OSQP's `y` for bound row i is signed:
            #   y_bound_i > 0  ⇒  upper bound active  ⇒  z_U_i = y_bound_i
            #   y_bound_i < 0  ⇒  lower bound active  ⇒  z_L_i = -y_bound_i
            # (sign comes from the plus-convention stationarity: x_i pushed
            # against upper bound has positive shadow price.)
            if n_bound_rows > 0:
                y_bound = y_all[m_eq:m_eq + n_bound_rows]
                z_U_arr = np.maximum(y_bound, 0.0)
                z_L_arr = np.maximum(-y_bound, 0.0)
            else:
                z_U_arr = None
                z_L_arr = None

            converged = (res.info.status == 'solved'
                         or res.info.status == 'solved inaccurate')
            iters = int(getattr(res.info, 'iter', 0))
            msg = f"OSQP {res.info.status}"
        except Exception as e:
            return QPSolution(
                d=np.zeros(n), lambda_eq=np.zeros(m_eq),
                converged=False, iterations=0,
                solve_time=time.time() - t0,
                message=f"OSQP failed: {e}",
            )

        return QPSolution(
            d=d_sol,
            lambda_eq=lam_eq,
            converged=converged,
            iterations=iters,
            solve_time=time.time() - t0,
            message=msg,
            z_L=z_L_arr,
            z_U=z_U_arr,
        )


from .base import QPSolverRegistry
QPSolverRegistry.register("osqp", OSQPSolver)
