"""
SQPAX: Sequential Quadratic Programming with JAX

A unified SQP solver supporting:
- L-BFGS Hessian approximation (default, for large problems)
- Exact Hessian computation (for small problems)
- Pluggable QP backends (Direct KKT, PDHCG, etc.)

Example:
    from sqpax import SQPSolver
    
    # L-BFGS mode (default, for large problems)
    solver = SQPSolver(obj, constr, J_pattern, n_vars, n_constrs)
    
    # Exact Hessian mode (for small problems)
    solver = SQPSolver(obj, constr, J_pattern, n_vars, n_constrs,
                       hessian_mode="exact")
    
    result = solver.solve(x0)
"""

from .core.solver import SQPSolver, SQPResult
from .sparse.jacobi import SparseJacobianCalculator

# Import QP solvers to register them
try:
    from .qp_interface.pdhcg_solver import PDHCGSolver
except ImportError:
    pass

__version__ = "0.1.0"
__all__ = [
    "SQPSolver",
    "SQPResult",
    "SparseJacobianCalculator",
]
