"""
Direct KKT Solver for QP subproblems.

Solves QP via dense KKT system factorization.
Best for small to medium problems (n < 5000).
"""

import time
import numpy as np
import scipy.sparse as sp
from sqpax.qp_interface.base import QPSolverInterface, QPProblem, QPSolution


class DirectKKTSolver(QPSolverInterface):
    """
    Direct KKT solver.
    
    Solves the KKT system:
    [ H   A^T ] [ d      ] = [ -g ]
    [ A   0   ] [ lambda ]   [ -c ]
    
    Uses dense linear algebra (np.linalg.solve).
    """
    
    def __init__(self, regularization: float = 1e-8, **options):
        """
        Parameters
        ----------
        regularization : float
            Regularization added to KKT system if singular.
        """
        self.regularization = regularization
        super().__init__(**options)
    
    def _check_availability(self):
        """Always available (uses only numpy)."""
        pass
    
    def solve(self, qp: QPProblem, warm_start=None) -> QPSolution:
        """Solve QP via direct KKT."""
        n = len(qp.g)
        m = len(qp.c)
        
        # Get Hessian matrix
        if qp.H is not None:
            H = qp.H
        elif qp.H_sparse is not None:
            H = qp.H_sparse.toarray()
        else:
            # Use identity or low-rank approximation
            H = np.eye(n)
        
        # Convert A to dense
        if sp.issparse(qp.A):
            A = qp.A.toarray()
        else:
            A = qp.A
        
        # Form KKT system
        KKT = np.block([
            [H, A.T],
            [A, np.zeros((m, m))]
        ])
        rhs = np.concatenate([-qp.g, -qp.c])
        
        t_start = time.time()
        
        try:
            sol = np.linalg.solve(KKT, rhs)
            converged = True
            message = "KKT solved"
        except np.linalg.LinAlgError:
            # Regularize if singular
            KKT += self.regularization * np.eye(n + m)
            sol = np.linalg.solve(KKT, rhs)
            converged = True
            message = "KKT solved with regularization"
        
        solve_time = time.time() - t_start
        
        d = sol[:n]
        lam = sol[n:]
        
        return QPSolution(
            d=d,
            lambda_eq=lam,
            converged=converged,
            iterations=1,
            solve_time=solve_time,
            message=message
        )


# Register solver
from .base import QPSolverRegistry
QPSolverRegistry.register("kkt", DirectKKTSolver)
QPSolverRegistry.register("direct", DirectKKTSolver)
