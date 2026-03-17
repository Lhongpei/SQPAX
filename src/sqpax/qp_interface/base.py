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
    """
    H: Optional[np.ndarray]           # Dense Hessian (n, n) or None
    H_sparse: Optional[sp.spmatrix]   # Sparse Hessian or None
    H_low_rank: Optional[np.ndarray]  # Low-rank term for L-BFGS (k, n)
    g: np.ndarray                     # Gradient (n,)
    A: sp.spmatrix                    # Constraint Jacobian (m, n) - sparse
    c: np.ndarray                     # Constraint values (m,)
    d_lb: Optional[np.ndarray] = None # Lower bounds (n,)
    d_ub: Optional[np.ndarray] = None # Upper bounds (n,)
    
    def __post_init__(self):
        """Ensure arrays are float64."""
        self.g = np.asarray(self.g, dtype=np.float64)
        self.c = np.asarray(self.c, dtype=np.float64)
        if self.A is not None:
            self.A = self.A.astype(np.float64)


@dataclass
class QPSolution:
    """Solution to QP subproblem."""
    d: np.ndarray                     # Search direction (n,)
    lambda_eq: np.ndarray             # Equality multipliers (m,)
    converged: bool = True
    iterations: int = 0
    solve_time: float = 0.0
    message: str = ""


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
