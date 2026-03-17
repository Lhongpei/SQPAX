"""
SQPAX Demo - Unified SQP Solver with JAX

Demonstrates:
1. L-BFGS mode (default, for large problems)
2. Exact Hessian mode (for small problems)
3. Different QP backends
"""

import numpy as np
import scipy.sparse as sp
import jax.numpy as jnp
import jax
import sys
sys.path.insert(0, '../src')

jax.config.update("jax_enable_x64", True)

from sqpax import SQPSolver


def demo_lbfgs_mode():
    """Demo: L-BFGS mode for large problems."""
    print("\n" + "="*70)
    print("Demo 1: L-BFGS Mode (Large Problem)")
    print("="*70)
    
    n = 100
    
    def objective(x):
        return jnp.sum((x - 1.0)**2)
    
    def constraints(x):
        return jnp.array([jnp.sum(x) - float(n)])
    
    J_pattern = sp.csc_matrix(np.ones((1, n)))
    
    solver = SQPSolver(
        objective, constraints, J_pattern,
        n_vars=n, n_constrs=1,
        hessian_mode="lbfgs",      # Default
        lbfgs_memory=10,
        max_iter=50,
        log_level=1
    )
    
    result = solver.solve(jnp.zeros(n))
    
    print(f"\nResults:")
    print(f"  Converged: {result.success}")
    print(f"  Iterations: {result.n_iter}")
    print(f"  ||c||: {result.constr_norm:.2e}")
    print(f"  Sum(x): {np.sum(result.x):.2f} (target: {n})")


def demo_exact_mode():
    """Demo: Exact Hessian mode for small problems."""
    print("\n" + "="*70)
    print("Demo 2: Exact Hessian Mode (Small Problem)")
    print("="*70)
    
    def objective(x):
        return (x[0] - 1.0)**2 + (x[1] - 2.5)**2
    
    def constraints(x):
        return jnp.array([x[0] + x[1] - 3.0])
    
    J_pattern = sp.csc_matrix(np.array([[1.0, 1.0]]))
    
    solver = SQPSolver(
        objective, constraints, J_pattern,
        n_vars=2, n_constrs=1,
        hessian_mode="exact",      # Use exact Hessian
        max_iter=20,
        log_level=1
    )
    
    result = solver.solve(jnp.array([0.0, 0.0]))
    
    print(f"\nResults:")
    print(f"  Converged: {result.success}")
    print(f"  Iterations: {result.n_iter}")
    print(f"  Solution: x = [{result.x[0]:.4f}, {result.x[1]:.4f}]")
    print(f"  Optimal: x* = [0.75, 2.25]")


def demo_sparse():
    """Demo: Sparse constraints with compression."""
    print("\n" + "="*70)
    print("Demo 3: Sparse Constraints (Graph Coloring)")
    print("="*70)
    
    n = 200
    m = n - 1
    
    def objective(x):
        return jnp.sum(x**2)
    
    def constraints(x):
        return x[:m] + x[1:m+1] - 2.0
    
    # Build sparse pattern
    row_idx = []
    col_idx = []
    for i in range(m):
        row_idx.extend([i, i])
        col_idx.extend([i, i + 1])
    
    J_pattern = sp.csc_matrix(
        (np.ones(len(row_idx)), (row_idx, col_idx)),
        shape=(m, n)
    )
    
    print(f"Jacobian: {m} x {n}, nnz={J_pattern.nnz}")
    
    solver = SQPSolver(
        objective, constraints, J_pattern,
        n_vars=n, n_constrs=m,
        hessian_mode="lbfgs",
        max_iter=50,
        log_level=1
    )
    
    result = solver.solve(jnp.zeros(n))
    
    print(f"\nResults:")
    print(f"  Converged: {result.success}")
    print(f"  Iterations: {result.n_iter}")
    print(f"  ||c||: {result.constr_norm:.2e}")
    print(f"  Mean constraint: {np.mean(result.x[:-1] + result.x[1:]):.4f} (target: 2.0)")


def demo_comparison():
    """Demo: Compare L-BFGS vs Exact Hessian."""
    print("\n" + "="*70)
    print("Demo 4: L-BFGS vs Exact Hessian Comparison")
    print("="*70)
    
    n = 10
    
    def objective(x):
        return jnp.sum(x**2)
    
    def constraints(x):
        return jnp.array([jnp.sum(x) - float(n)])
    
    J_pattern = sp.csc_matrix(np.ones((1, n)))
    x0 = jnp.zeros(n)
    
    # L-BFGS
    print("\nL-BFGS Mode:")
    solver_lbfgs = SQPSolver(
        objective, constraints, J_pattern, n_vars=n, n_constrs=1,
        hessian_mode="lbfgs", max_iter=30, log_level=0
    )
    result_lbfgs = solver_lbfgs.solve(x0)
    print(f"  Iterations: {result_lbfgs.n_iter}")
    print(f"  ||grad_L||: {result_lbfgs.grad_norm:.2e}")
    
    # Exact
    print("\nExact Hessian Mode:")
    solver_exact = SQPSolver(
        objective, constraints, J_pattern, n_vars=n, n_constrs=1,
        hessian_mode="exact", max_iter=30, log_level=0
    )
    result_exact = solver_exact.solve(x0)
    print(f"  Iterations: {result_exact.n_iter}")
    print(f"  ||grad_L||: {result_exact.grad_norm:.2e}")
    
    print(f"\nBoth converge to same solution: "
          f"{np.allclose(result_lbfgs.x, result_exact.x, atol=1e-4)}")


if __name__ == "__main__":
    print("\n" + "="*70)
    print("SQPAX - Sequential Quadratic Programming with JAX")
    print("="*70)
    
    demo_lbfgs_mode()
    demo_exact_mode()
    demo_sparse()
    demo_comparison()
    
    print("\n" + "="*70)
    print("Demos complete!")
    print("="*70)
