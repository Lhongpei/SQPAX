# SQPAX

**Sequential Quadratic Programming with JAX**

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A unified SQP solver supporting:
- **L-BFGS Hessian approximation** (default, for large-scale problems)
- **Exact Lagrangian Hessian** (for small problems needing high accuracy)
- **Pluggable QP backends** (Direct KKT, PDHCG, etc.)
- **Sparse Jacobian** via graph coloring
- **JAX JIT compilation** for performance

## Installation

```bash
pip install -e .

# With PDHCG support (optional, for GPU acceleration)
pip install -e ".[pdhcg]"
```

## Quick Start

```python
import jax.numpy as jnp
import scipy.sparse as sp
from sqpax import SQPSolver

# Define problem
def objective(x):
    return jnp.sum((x - 1.0)**2)

def constraints(x):
    return jnp.array([jnp.sum(x) - 5.0])

# Sparsity pattern of constraint Jacobian
J_pattern = sp.csc_matrix(np.ones((1, 5)))

# Solve with L-BFGS (default, for large problems)
solver = SQPSolver(objective, constraints, J_pattern, n_vars=5, n_constrs=1)
result = solver.solve(jnp.zeros(5))

print(f"Solution: {result.x}")
print(f"Objective: {result.obj_val}")
print(f"Iterations: {result.n_iter}")
```

## Hessian Modes

### L-BFGS Mode (Default)
Best for large-scale problems. Uses limited-memory BFGS approximation.

```python
solver = SQPSolver(
    obj, constr, J_pattern, n_vars=1000, n_constrs=100,
    hessian_mode="lbfgs",      # Default
    lbfgs_memory=15             # Memory size
)
```

### Exact Hessian Mode
Best for small problems requiring high accuracy. Computes full Lagrangian Hessian using JAX autodiff.

```python
solver = SQPSolver(
    obj, constr, J_pattern, n_vars=10, n_constrs=5,
    hessian_mode="exact",      # Use exact Hessian
    hessian_reg=1e-8           # Regularization
)
```

## QP Backends

Choose the QP solver via `qp_solver` parameter:

| Backend | Name | Best For |
|---------|------|----------|
| Direct KKT | `"kkt"` (default) | Small-medium problems (n<5000) |
| PDHCG | `"pdhcg"` | Large sparse problems, GPU |

```python
# Use PDHCG for large sparse problems
solver = SQPSolver(
    obj, constr, J_pattern, n_vars=5000, n_constrs=1000,
    qp_solver="pdhcg"
)
```

## Advanced Usage

```python
from sqpax import SQPSolver
from sqpax.utils.logger import LogLevel

solver = SQPSolver(
    # Problem
    obj_func, constr_func, J_pattern, n_vars, n_constrs,
    
    # Hessian
    hessian_mode="lbfgs",         # "lbfgs" or "exact"
    lbfgs_memory=20,              # For L-BFGS
    hessian_reg=1e-8,             # For exact Hessian
    
    # QP Solver
    qp_solver="kkt",              # "kkt" or "pdhcg"
    qp_options={"regularization": 1e-8},
    
    # Convergence
    tol_grad=1e-6,
    tol_constr=1e-6,
    max_iter=300,
    
    # Logging
    log_level=LogLevel.ITERATIONS
)

result = solver.solve(x0)
```

## Adding Custom QP Solvers

```python
from sqpax.qp_interface import QPSolverInterface, QPProblem, QPSolution, QPSolverRegistry

class MyQPSolver(QPSolverInterface):
    def solve(self, qp: QPProblem, warm_start=None) -> QPSolution:
        # Implement your QP solver
        d = ...  # Solve for direction
        lam = ...  # Multipliers
        return QPSolution(d=d, lambda_eq=lam, converged=True)

# Register
QPSolverRegistry.register("my_solver", MyQPSolver)

# Use it
solver = SQPSolver(..., qp_solver="my_solver")
```

## Convergence Criteria

SQPAX uses **practical SQP convergence criteria**:

### 1. KKT Satisfied (Primary)
```
||∇L|| < tol_grad  AND  ||c|| < tol_constr
```
where ∇L = ∇f - J^T λ (Lagrangian gradient, not just objective gradient!)

### 2. Feasible + Small Step (Secondary)
```
||c|| < tol_constr  AND  ||d|| < tol_step
```
When constraints are satisfied but no significant progress can be made.

### 3. Zero QP Step (Tertiary)
```
||d|| < tol_step  AND  ||c|| < tol_constr
```
When QP subproblem returns essentially zero step.

**Key Parameters:**
- `tol_grad`: Tolerance for Lagrangian gradient (default: 1e-6)
- `tol_constr`: Tolerance for constraint violation (default: 1e-6)  
- `tol_step`: Tolerance for step size (default: 1e-10)

**Note:** We check the Lagrangian gradient ∇L = ∇f - J^T λ, not just ∇f, because in constrained optimization we need to account for constraint gradients weighted by multipliers.

## API Reference

### SQPSolver
Main solver class.

**Key Parameters:**
- `hessian_mode`: `"lbfgs"` (default) or `"exact"`
- `qp_solver`: `"kkt"` (default) or `"pdhcg"`
- `lbfgs_memory`: L-BFGS history size (default: 10)
- `hessian_reg`: Regularization for exact Hessian (default: 1e-8)

### SQPResult
Solution container with fields:
- `x`: Optimal solution
- `lambda_eq`: Lagrange multipliers
- `success`: Convergence status
- `n_iter`: Iteration count
- `obj_val`, `grad_norm`, `constr_norm`: Final metrics
- `history`: Convergence history

## Project Structure

```
src/sqpax/
├── __init__.py
├── core/
│   ├── solver.py          # Main SQP solver (L-BFGS + Exact)
│   └── lbfgs.py           # L-BFGS implementation
├── qp_interface/
│   ├── base.py            # QP solver interface
│   ├── direct_kkt_solver.py
│   └── pdhcg_solver.py
├── sparse/
│   └── jacobi.py          # Sparse Jacobian with graph coloring
└── utils/
    └── logger.py
```

## When to Use Which Mode?

| Problem Size | Hessian Mode | QP Solver | Notes |
|--------------|--------------|-----------|-------|
| n < 50 | `"exact"` | `"kkt"` | Fast, accurate |
| 50 ≤ n < 1000 | `"lbfgs"` | `"kkt"` | Good balance |
| n ≥ 1000 | `"lbfgs"` | `"pdhcg"` | Large scale |
| Sparse Jacobian | `"lbfgs"` | `"pdhcg"` | Best performance |

## License

MIT License
