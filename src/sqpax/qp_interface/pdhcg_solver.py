"""
PDHCG Solver for QP subproblems.

GPU-accelerated first-order QP solver.
Best for large sparse problems.
"""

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
        """Solve QP using PDHCG."""
        from pdhcg import Model
        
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
            model = Model(
                objective_matrix=qp.H_sparse,
                objective_matrix_low_rank=qp.H_low_rank,
                objective_vector=qp.g,
                constraint_matrix=qp.A.astype('csc'),
                constraint_lower_bound=constr_lb,
                constraint_upper_bound=constr_ub,
                variable_lower_bound=d_lb,
                variable_upper_bound=d_ub,
            )
            
            model.setParams(
                TimeLimit=self.time_limit,
                OptTol=self.opt_tol,
                FeasTol=self.feas_tol,
                IterationLimit=self.iteration_limit,
                LogLevel=self.log_level
            )
            
            # Warm start if provided
            if warm_start is not None and hasattr(model, 'setWarmStart'):
                primal, dual = warm_start
                model.setWarmStart(primal=primal, dual=dual)
            
            model.optimize()
            
            d_sol = np.array(model.X)
            
            # Extract multipliers
            if hasattr(model, 'Pi'):
                lam = np.array(model.Pi)
            else:
                # Estimate from KKT
                if qp.H is not None:
                    H = qp.H
                elif qp.H_sparse is not None:
                    H = qp.H_sparse.toarray()
                else:
                    H = np.eye(n)
                lam = np.linalg.lstsq(qp.A.T, H @ d_sol + qp.g, rcond=None)[0]
            
            solve_time = time.time() - t_start
            
            return QPSolution(
                d=d_sol,
                lambda_eq=lam,
                converged=getattr(model, 'Status', 0) == 0,
                iterations=getattr(model, 'Iter', 0),
                solve_time=solve_time,
                message="PDHCG completed"
            )
            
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
