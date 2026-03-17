# PDHCG-SQP Architecture

## Overview

Unified SQP solver with **pluggable QP backends**. One solver, multiple QP engines.

```
┌─────────────────────────────────────────────────────────────┐
│                    SQPSolver (Main)                         │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐     │
│  │   L-BFGS     │  │   Jacobian   │  │ Line Search  │     │
│  │  (Hessian)   │  │  (Graph Color)│  │   (Merit)    │     │
│  └──────────────┘  └──────────────┘  └──────────────┘     │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│              QP Solver Interface (Plugin)                   │
│  ┌────────────────┐  ┌────────────────┐                    │
│  │  DirectKKTSolver│  │  PDHCGSolver   │  ← Add yours!    │
│  │    (default)   │  │  (GPU sparse)  │                    │
│  └────────────────┘  └────────────────┘                    │
└─────────────────────────────────────────────────────────────┘
```

## Quick Start

```python
from pdhcg_sqp import SQPSolver
import jax.numpy as jnp
import scipy.sparse as sp

# Define problem
def objective(x):
    return jnp.sum(x**2)

def constraints(x):
    return jnp.array([jnp.sum(x) - 1.0])

J_pattern = sp.csc_matrix(np.ones((1, n)))

# Method 1: Direct KKT (default, best for n < 5000)
solver = SQPSolver(objective, constraints, J_pattern, n_vars=100, n_constrs=1)
result = solver.solve(jnp.zeros(100))

# Method 2: PDHCG (best for large sparse problems)
solver = SQPSolver(objective, constraints, J_pattern, n_vars=1000, n_constrs=100,
                   qp_solver="pdhcg")
result = solver.solve(jnp.zeros(1000))
```

## Adding New QP Solvers

Create a new solver by implementing `QPSolverInterface`:

```python
from pdhcg_sqp.qp_interface.base import (
    QPSolverInterface, QPProblem, QPSolution, QPSolverRegistry
)

class MyQPSolver(QPSolverInterface):
    def __init__(self, my_option=1.0, **kwargs):
        self.my_option = my_option
        super().__init__(**kwargs)
    
    def _check_availability(self):
        # Check if required libraries are installed
        import my_qp_library
    
    def solve(self, qp: QPProblem, warm_start=None) -> QPSolution:
        # Solve the QP
        # qp.H, qp.g, qp.A, qp.c are available
        
        d = ...  # Solve for direction
        lam = ...  # Solve for multipliers
        
        return QPSolution(
            d=d,
            lambda_eq=lam,
            converged=True,
            iterations=10,
            solve_time=0.1,
            message="Solved!"
        )

# Register the solver
QPSolverRegistry.register("my_solver", MyQPSolver)

# Use it
solver = SQPSolver(obj, constr, J_pattern, n_vars, n_constrs,
                   qp_solver="my_solver",
                   qp_options={"my_option": 2.0})
```

## File Structure

```
src/pdhcg_sqp/
├── __init__.py                 # Main exports
├── core/
│   ├── __init__.py
│   ├── sqp_solver.py           # Unified SQP solver
│   ├── lbfgs.py                # L-BFGS implementation
│   └── linesearch.py           # Line search algorithms
├── qp_interface/
│   ├── __init__.py
│   ├── base.py                 # Base interface & registry
│   ├── direct_kkt_solver.py    # Dense KKT solver
│   └── pdhcg_solver.py         # PDHCG wrapper
├── sparse/
│   └── jacobi.py               # Sparse Jacobian
└── utils/
    └── logger.py               # Logging utilities
```

## Available QP Solvers

| Solver | Name | Best For | Requirements |
|--------|------|----------|--------------|
| Direct KKT | `"kkt"` / `"direct"` | Small-medium (n<5000) | numpy only |
| PDHCG | `"pdhcg"` | Large sparse, GPU | `pip install pdhcg` |

## Configuration

```python
SQPSolver(
    # Problem
    obj_func, constr_func, J_pattern, n_vars, n_constrs,
    
    # QP Solver Selection
    qp_solver="kkt",              # "kkt", "pdhcg", or custom
    qp_options={                  # Solver-specific options
        "regularization": 1e-8,   # For KKT
        "time_limit": 3600,       # For PDHCG
        "opt_tol": 1e-6,
    },
    
    # Algorithm
    lbfgs_memory=10,              # L-BFGS history size
    use_low_rank=False,           # Use compact L-BFGS for QP
    
    # Tolerances
    tol_grad=1e-6,
    tol_constr=1e-6,
    max_iter=300,
)
```

## Migration from Old API

### Before (Multiple Classes)
```python
from pdhcg_sqp import SQP, SQPPDHCG, SQPFullHessian

solver = SQP(...)           # Direct KKT
solver = SQPPDHCG(...)      # PDHCG
solver = SQPFullHessian(...) # Exact Hessian
```

### After (Unified)
```python
from pdhcg_sqp import SQPSolver

solver = SQPSolver(..., qp_solver="kkt")     # Direct KKT
solver = SQPSolver(..., qp_solver="pdhcg")   # PDHCG
# Full Hessian: use use_low_rank=False with small problem
```

## Testing

```bash
# Run unified tests
cd examples
python test_unified.py

# List available solvers
python -c "from pdhcg_sqp.qp_interface import QPSolverRegistry; \
           print(QPSolverRegistry.list_solvers())"
```

## Performance Tips

1. **Small problems (n < 100)**: Use `"kkt"` (default)
2. **Medium problems (100 ≤ n < 1000)**: Use `"kkt"` with `lbfgs_memory=15`
3. **Large sparse (n ≥ 1000)**: Use `"pdhcg"` with `use_low_rank=True`
4. **Optimal Control**: Use `"pdhcg"` for banded/sparse Jacobians

## Future Extensions

Potential QP solvers to add:
- **OSQP**: Operator Splitting QP solver
- **qpOASES**: Active set method
- **ECOS**: Interior point for SOCP
- **Custom iterative**: MINRES/GMRES for KKT
