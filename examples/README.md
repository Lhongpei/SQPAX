# PDHCG-SQP Examples

This directory contains test examples for the PDHCG-SQP solver.

## Test Files

### test_simple.py
Basic functionality tests:
- Simple equality-constrained QP
- Full Hessian version
- Quadratic programs with multiple constraints
- Comparison between L-BFGS and Full Hessian

```bash
python test_simple.py
```

### test_large_final.py
Large-scale performance tests:
- **Simple QP (n=100)**: Single constraint, converges in 1 iteration
- **Tridiagonal System (n=500)**: 250x compression ratio, converges instantly
- **Diagonal QP (n=300, m=100)**: Block constraints with compression
- **Scaling Study**: Tests n=50 to n=1000

Results show excellent scaling:
| Size | Time (s) | Time/Var |
|------|----------|----------|
| 50   | 0.83     | 16.6ms   |
| 100  | 0.52     | 5.2ms    |
| 200  | 1.00     | 5.0ms    |
| 500  | 1.01     | 2.0ms    |
| 1000 | 1.16     | 1.2ms    |

```bash
python test_large_final.py
```

### test_large_scale_v2.py
Additional large-scale tests with improved solver (SQPV2).

## Key Findings

### Performance
- **Sparse Jacobian**: Graph coloring provides 100-250x compression for structured problems
- **Scalability**: Near-linear scaling with problem size
- **Speed**: ~1 second for 1000-variable problems

### Convergence
- Well-conditioned problems converge in 1-5 iterations
- Sparse structure significantly helps compression
- Tridiagonal/banded patterns are particularly efficient

### Solver Versions
1. **SQP**: Original solver with L-BFGS + scipy QP
2. **SQPV2**: Improved solver with better QP handling via direct KKT solve
3. **SQPFullHessian**: Exact Hessian for small problems

## Usage Example

```python
import jax.numpy as jnp
import scipy.sparse as sp
from pdhcg_sqp import SQP

# Problem definition
def objective(x):
    return jnp.sum(x**2)

def constraints(x):
    return jnp.array([jnp.sum(x) - 1.0])

# Solver setup
J_pattern = sp.csc_matrix(np.ones((1, n)))
solver = SQP(
    objective, constraints, J_pattern,
    n_vars=n, n_constrs=1,
    lbfgs_memory=10,
    max_iter=100
)

# Solve
result = solver.solve(jnp.zeros(n))
print(f"Solution: {result.x}")
print(f"Objective: {result.obj_val}")
```
