"""
PDHCG Solver for QP subproblems.

GPU-accelerated first-order QP solver.
Best for large sparse problems.
"""

import gc
import numpy as np
import scipy.sparse as sp
import time
from sqpax.qp_interface.base import QPSolverInterface, QPProblem, QPSolution


class PDHCGSolver(QPSolverInterface):
    """
    PDHCG QP solver wrapper.
    
    Primal-Dual Hybrid Conjugate Gradient method.
    Efficient for large-scale sparse QPs.
    """
    
    def __init__(
        self,
        time_limit: float = 3600.0,
        opt_tol: float = 1e-6,
        feas_tol: float = 1e-6,
        iteration_limit: int = 10000,
        log_level: int = 0,
        **options
    ):
        """
        Parameters
        ----------
        time_limit : float
            Time limit in seconds.
        opt_tol, feas_tol : float
            Optimality and feasibility tolerances.
        iteration_limit : int
            Maximum iterations.
        log_level : int
            0=Silent, 1=Summary.
        """
        self.time_limit = time_limit
        self.opt_tol = opt_tol
        self.feas_tol = feas_tol
        self.iteration_limit = iteration_limit
        self.log_level = log_level
        super().__init__(**options)
    
    def _check_availability(self):
        """Check if pdhcg is installed."""
        try:
            import pdhcg
        except ImportError:
            raise RuntimeError("PDHCG not installed. Install with: pip install pdhcg")
    
    def solve(self, qp: QPProblem, warm_start=None) -> QPSolution:
        """Solve QP using PDHCG.

        ⚠ KNOWN BUG (PDHCG-II 0.1.5):
        After ~20+ Model() instances in one process, a subsequent .solve()
        crashes the process with::

            CUDA Error at PDHCG-II/src/utils.cu:823: cudaErrorIllegalAddress

        Tried and confirmed *insufficient*: gc.collect(), clearWarmStart(),
        del model, del solver. The corruption is in PDHCG-II's C++ static
        device state — no Python-level hook reaches it. The gc.collect()
        below is retained as a best-effort hygiene measure (doesn't fix
        the crash but is harmless).

        Repro: tests/repro/sqp_path_CRASHES.py
        Until PDHCG-II is fixed, prefer qp_solver='osqp' for production runs.
        """
        from pdhcg import Model

        # Force any stale pdhcg.Model from previous .solve() to release
        # its GPU buffers before allocating new ones.
        gc.collect()
        
        n = len(qp.g)
        m = qp.A.shape[0]
        
        # Variable bounds
        d_lb = qp.d_lb if qp.d_lb is not None else np.full(n, -np.inf)
        d_ub = qp.d_ub if qp.d_ub is not None else np.full(n, np.inf)
        
        # Constraint bounds: A @ d + c = 0  =>  -c <= A @ d <= -c
        constr_lb = -qp.c
        constr_ub = -qp.c
        
        t_start = time.time()
        
        try:
            # Coerce A, H to proper CSC format (NOT .astype('csc') which is
            # a dtype call and silently fails → routes everything to fallback).
            A_csc = qp.A.tocsc() if sp.issparse(qp.A) else sp.csc_matrix(qp.A)
            if qp.H_sparse is not None:
                H_csc = qp.H_sparse.tocsc() if sp.issparse(qp.H_sparse) else sp.csc_matrix(qp.H_sparse)
            else:
                H_csc = None

            # Compact-form low-rank pieces, if the caller filled them in.
            # PDHCG-II computes H = objective_matrix + Rᵀ · D · R, where
            # R is (k, n) and D is (k, k) dense / 1D vector / sparse.
            R_lr = qp.H_low_rank
            D_lr = qp.H_low_rank_middle

            model_kwargs = dict(
                objective_matrix=H_csc,
                objective_matrix_low_rank=R_lr,
                objective_vector=qp.g,
                constraint_matrix=A_csc,
                constraint_lower_bound=constr_lb,
                constraint_upper_bound=constr_ub,
                variable_lower_bound=d_lb,
                variable_upper_bound=d_ub,
            )
            # Only pass middle if PDHCG version supports it (newer API).
            if D_lr is not None:
                model_kwargs["objective_matrix_low_rank_middle"] = D_lr

            model = Model(**model_kwargs)
            
            model.setParams(
                TimeLimit=self.time_limit,
                OptTol=self.opt_tol,
                FeasTol=self.feas_tol,
                IterationLimit=self.iteration_limit,
                LogLevel=self.log_level
            )
            
            # Warm start if provided
            # Explicitly clear any inherited warm-start state (the only
            # state-reset hook PDHCG exposes — also part of crash workaround)
            if hasattr(model, 'clearWarmStart'):
                try:
                    model.clearWarmStart()
                except Exception:
                    pass

            if warm_start is not None and hasattr(model, 'setWarmStart'):
                primal, dual = warm_start
                model.setWarmStart(primal=primal, dual=dual)
            
            model.optimize()

            d_sol = np.array(model.X)

            # Extract multipliers. PDHCG returns Pi in the OPPOSITE sign
            # convention from the direct KKT block [H Aᵀ; A 0] — empirically
            # verified: ||Hd + g + Aᵀ λ_KKT|| ≈ 0, but ||Hd + g - Aᵀ Pi|| ≈ 0,
            # i.e., Pi = -λ. Negate to align with the rest of the SQP code
            # (plus-convention Lagrangian L = f + λᵀc).
            if hasattr(model, 'Pi'):
                lam = -np.array(model.Pi)
            else:
                # Estimate from KKT
                if qp.H is not None:
                    H = qp.H
                elif qp.H_sparse is not None:
                    H = qp.H_sparse.toarray()
                else:
                    H = np.eye(n)
                lam = np.linalg.lstsq(qp.A.T, H @ d_sol + qp.g, rcond=None)[0]

            # Status is a string ("OPTIMAL", "ITERATION_LIMIT", ...) per
            # pdhcg.PDHCG enum. IterCount is the right attribute name (not Iter).
            status_str = str(getattr(model, 'Status', '')).upper()
            iter_count = int(getattr(model, 'IterCount', 0))
            converged = status_str == 'OPTIMAL'

            solve_time = time.time() - t_start

            result = QPSolution(
                d=d_sol,
                lambda_eq=lam,
                converged=converged,
                iterations=iter_count,
                solve_time=solve_time,
                message=f"PDHCG {status_str}"
            )

            # Explicit dispose so device buffers are released BEFORE the
            # next solve() allocates new ones (PDHCG-II crash workaround).
            del model
            gc.collect()
            return result
            
        except Exception as e:
            # Fallback to direct KKT
            solve_time = time.time() - t_start
            return self._fallback_solve(qp, str(e))
    
    def _fallback_solve(self, qp: QPProblem, error_msg: str) -> QPSolution:
        """Fallback to direct KKT if PDHCG fails."""
        n = len(qp.g)
        m = qp.A.shape[0]
        
        H = qp.H if qp.H is not None else np.eye(n)
        A = qp.A.toarray() if sp.issparse(qp.A) else qp.A
        
        KKT = np.block([
            [H, A.T],
            [A, np.zeros((m, m))]
        ])
        rhs = np.concatenate([-qp.g, -qp.c])
        
        try:
            sol = np.linalg.solve(KKT, rhs)
            return QPSolution(
                d=sol[:n],
                lambda_eq=sol[n:],
                converged=True,
                iterations=1,
                solve_time=0.0,
                message=f"PDHCG failed ({error_msg}), used KKT fallback"
            )
        except:
            return QPSolution(
                d=np.zeros(n),
                lambda_eq=np.zeros(m),
                converged=False,
                iterations=0,
                solve_time=0.0,
                message=f"PDHCG failed: {error_msg}"
            )


# Register solver
from .base import QPSolverRegistry
QPSolverRegistry.register("pdhcg", PDHCGSolver)
