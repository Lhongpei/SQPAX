"""
Base interface for QP solvers.

All QP solvers (KKT, PDHCG, OSQP, etc.) should implement this interface
to be used within the SQP framework.
"""

from abc import ABC, abstractmethod
from typing import Optional, Tuple
from dataclasses import dataclass
import numpy as np
import scipy.sparse as sp


@dataclass
class QPProblem:
    """
    Standard QP subproblem from SQP.

    minimize    1/2 d^T H d + g^T d
    subject to  A d + c = 0
                d_lb <= d <= d_ub

    Hessian H may be supplied in any of three equivalent forms:
      • H           — dense ndarray (preferred by DirectKKTSolver)
      • H_sparse    — scipy.sparse CSC (used by PDHCG / OSQP as Q)
      • (H_sparse=σI as Q, H_low_rank=R, H_low_rank_middle=D)
                    — PDHCG-II Q + Rᵀ D R interface, R is (k, n), D is (k, k)
                      or length-k vector for diagonal D. Allows O(nk + k²)
                      storage instead of O(n²) for L-BFGS-style Hessians.
    Backends pick the cheapest representation they understand and ignore the rest.
    """
    H: Optional[np.ndarray]                       # Dense Hessian (n, n) or None
    H_sparse: Optional[sp.spmatrix]               # Sparse Hessian / Q part
    H_low_rank: Optional[np.ndarray]              # R  (k, n) for low-rank correction
    g: np.ndarray                                 # Gradient (n,)
    A: sp.spmatrix                                # Constraint Jacobian (m, n) - sparse
    c: np.ndarray                                 # Constraint values (m,)
    d_lb: Optional[np.ndarray] = None             # Lower bounds (n,)
    d_ub: Optional[np.ndarray] = None             # Upper bounds (n,)
    H_low_rank_middle: Optional[np.ndarray] = None  # D  (k, k) or length-k vector
    
    def __post_init__(self):
        """Ensure arrays are float64."""
        self.g = np.asarray(self.g, dtype=np.float64)
        self.c = np.asarray(self.c, dtype=np.float64)
        if self.A is not None:
            self.A = self.A.astype(np.float64)


@dataclass
class QPSolution:
    """Solution to QP subproblem.

    z_L, z_U are bound multipliers if the backend exposes them; None when
    the backend only returns equality duals (caller will reconstruct from
    the active set, see sqpax.core.kkt.reconstruct_bound_multipliers).
    """
    d: np.ndarray                          # Search direction (n,)
    lambda_eq: np.ndarray                  # Equality multipliers (m,)
    converged: bool = True
    iterations: int = 0
    solve_time: float = 0.0
    message: str = ""
    z_L: Optional[np.ndarray] = None       # Lower-bound multipliers (n,) ≥ 0
    z_U: Optional[np.ndarray] = None       # Upper-bound multipliers (n,) ≥ 0


class QPSolverInterface(ABC):
    """
    Abstract base class for QP solvers.
    
    All QP solvers must implement this interface to be used in SQP.
    """
    
    def __init__(self, **options):
        """
        Initialize solver with options.
        
        Parameters
        ----------
        **options : dict
            Solver-specific options (tolerance, max_iter, etc.)
        """
        self.options = options
        self._check_availability()
    
    @abstractmethod
    def _check_availability(self):
        """Check if solver is available (libraries installed)."""
        pass
    
    @abstractmethod
    def solve(self, qp: QPProblem, warm_start: Optional[Tuple] = None) -> QPSolution:
        """
        Solve QP problem.
        
        Parameters
        ----------
        qp : QPProblem
            QP subproblem definition.
        warm_start : Optional[Tuple]
            (primal, dual) warm start values.
            
        Returns
        -------
        QPSolution
        """
        pass
    
    def is_available(self) -> bool:
        """Check if solver is available."""
        try:
            self._check_availability()
            return True
        except:
            return False


class QPSolverRegistry:
    """Registry for QP solvers."""
    
    _solvers = {}
    
    @classmethod
    def register(cls, name: str, solver_class):
        """Register a QP solver."""
        cls._solvers[name.lower()] = solver_class
    
    @classmethod
    def get(cls, name: str):
        """Get QP solver class by name."""
        return cls._solvers.get(name.lower())
    
    @classmethod
    def list_solvers(cls):
        """List available solvers."""
        available = []
        for name, solver_class in cls._solvers.items():
            try:
                instance = solver_class()
                available.append(name)
            except:
                pass
        return available
    
    @classmethod
    def create(cls, name: str, **options):
        """Create QP solver instance."""
        solver_class = cls.get(name)
        if solver_class is None:
            raise ValueError(f"Unknown QP solver: {name}. "
                           f"Available: {list(cls._solvers.keys())}")
        return solver_class(**options)
