# SQPAX Algorithm Documentation

## Table of Contents
1. [SQP Algorithm Overview](#sqp-algorithm-overview)
2. [Lagrangian Gradient Computation](#lagrangian-gradient-computation)
3. [Sparse Jacobian via Graph Coloring](#sparse-jacobian-via-graph-coloring)
4. [L-BFGS Hessian Approximation](#l-bfgs-hessian-approximation)
5. [Convergence Criteria](#convergence-criteria)

---

## SQP Algorithm Overview

### Problem Formulation

**Standard Nonlinear Program:**
```
minimize    f(x)
subject to  c(x) = 0
```

where:
- `x ∈ R^n`: decision variables
- `f: R^n → R`: objective function
- `c: R^n → R^m`: equality constraints

### SQP Iteration

At each iteration `k`, solve a **QP subproblem**:

```
minimize    (1/2) d^T H_k d + ∇f_k^T d
subject to  J_k d + c_k = 0
```

where:
- `d`: search direction
- `H_k`: Hessian of Lagrangian (or approximation)
- `∇f_k`: objective gradient at `x_k`
- `J_k`: constraint Jacobian at `x_k`
- `c_k`: constraint values at `x_k`

### Algorithm Pseudocode

```
Input: x_0, λ_0, H_0 = I
For k = 0, 1, 2, ... until convergence:
    
    1. Evaluate:
       f_k = f(x_k)
       ∇f_k = ∇f(x_k)
       c_k = c(x_k)
       J_k = ∂c/∂x(x_k)
    
    2. Check convergence (see section below)
    
    3. Solve QP subproblem:
       min (1/2) d^T H_k d + ∇f_k^T d
       s.t. J_k d + c_k = 0
       → d_k, λ_{k+1}
    
    4. Line search:
       Find α_k such that merit function decreases
    
    5. Update:
       x_{k+1} = x_k + α_k d_k
    
    6. Update Hessian approximation H_{k+1}
       (L-BFGS or exact computation)

Output: x*, λ*
```

---

## Lagrangian Gradient Computation

### Definition

The **Lagrangian** function:
```
L(x, λ) = f(x) - λ^T c(x)
```

The **Lagrangian gradient** (stationarity condition):
```
∇_x L(x, λ) = ∇f(x) - J(x)^T λ
```

### Why Not Just ∇f?

| Metric | Formula | Meaning |
|--------|---------|---------|
| Objective gradient | ∇f(x) | Direction of steepest descent in f |
| **Lagrangian gradient** | **∇f(x) - J^T λ** | **Direction considering constraints** |

**Key insight**: At a constrained optimum, ∇f is generally NOT zero. Instead, it's balanced by constraint gradients weighted by multipliers:
```
∇f(x*) = J(x*)^T λ*
```

### Computation in SQPAX

```python
def compute_lagrangian_gradient(x, lambda_, obj_grad, constr_jac):
    """
    Compute ∇L = ∇f - J^T λ
    
    Parameters:
        x: current point
        lambda_: Lagrange multipliers
        obj_grad: ∇f(x)  (objective gradient)
        constr_jac: J(x) (constraint Jacobian)
    
    Returns:
        grad_L: Lagrangian gradient
    """
    grad_L = obj_grad - constr_jac.T @ lambda_
    return grad_L
```

### KKT Conditions

For optimality, we need:
1. **Stationarity**: `∇L = 0`  →  `∇f - J^T λ = 0`
2. **Primal feasibility**: `c(x) = 0`
3. **Dual feasibility**: (automatically satisfied for equality constraints)

**In practice**: We check `||∇L|| < tol` AND `||c|| < tol`

---

## Sparse Jacobian via Graph Coloring

### Problem

Computing the full Jacobian `J ∈ R^{m×n}` requires `n` forward passes (one per variable).

**Idea**: Exploit sparsity pattern to compute multiple columns simultaneously.

### Graph Coloring Method

#### Step 1: Build Column Graph

Two columns are **adjacent** if they share a non-zero in the same row.

```
Column i ~ Column j  ⇔  ∃ row k: J[k,i] ≠ 0 AND J[k,j] ≠ 0
```

#### Step 2: Greedy Coloring

Assign colors such that **adjacent columns have different colors**.

```python
def greedy_coloring(J_pattern):
    colors = [-1] * n
    
    for i in range(n):
        # Find colors used by neighbors
        used = {colors[j] for j in neighbors(i) if colors[j] != -1}
        
        # Assign smallest available color
        c = 0
        while c in used:
            c += 1
        colors[i] = c
    
    return colors
```

**Result**: Number of colors `p << n` (typically `p = O(1)` for banded matrices).

#### Step 3: Seed Matrix Construction

Create `S ∈ R^{p×n}` where:
```
S[c, i] = 1  if column i has color c
         = 0  otherwise
```

#### Step 4: Compressed Jacobian via JVP

Use JAX's **Jacobian-Vector Product (JVP)**:
```python
compressed_J = jax.vmap(lambda v: jax.jvp(c, (x,), (v,))[1])(S)
# Result: compressed_J ∈ R^{p×m}
```

**Number of JVPs = p (colors) instead of n (variables)!**

#### Step 5: Reconstruct Full Jacobian

```python
# For each non-zero J[i,j]:
#   J[i,j] = compressed_J[color[j], i]

rows, cols = J_pattern.nonzero()
J_values = compressed_J[colors[cols], rows]
J = sparse_matrix((J_values, (rows, cols)), shape=(m, n))
```

### Example

**Jacobian Pattern:**
```
J = [x  x  0  0  0    (row 0)
     0  x  x  0  0    (row 1)
     0  0  x  x  0    (row 2)
     0  0  0  x  x]   (row 3)
```

**Column Graph:**
```
0 — 1 — 2 — 3 — 4
```

**Greedy Coloring:**
```
Column:  0  1  2  3  4
Color:   0  1  0  1  0
```
Only **2 colors** instead of 5 columns!

**Compression:** `n/p = 5/2 = 2.5x` speedup.

For tridiagonal `n×n` matrix: **2 colors** → `O(n)` speedup.

---

## L-BFGS Hessian Approximation

### Motivation

- Exact Hessian `∇²L` requires `O(n²)` storage and computation
- L-BFGS: `O(nm)` where `m` is memory (typically 10-20)
- Avoids explicit Hessian computation

### L-BFGS Update

Store pairs `(s_k, y_k)` where:
```
s_k = x_{k+1} - x_k          (position difference)
y_k = ∇L_{k+1} - ∇L_k        (Lagrangian gradient difference)
```

### Two-Loop Recursion

Compute `H @ q` without forming `H`:

```python
def apply_lbfgs(q, S, Y, rho, gamma):
    """
    Compute H @ q using L-BFGS history.
    
    S: list of s vectors
    Y: list of y vectors
    rho: 1 / (s^T y)
    gamma: initial scaling
    """
    m = len(S)
    alpha = zeros(m)
    
    # First loop (backward)
    for i in range(m-1, -1, -1):
        alpha[i] = rho[i] * dot(S[i], q)
        q = q - alpha[i] * Y[i]
    
    # Initial Hessian (scaled identity)
    r = gamma * q
    
    # Second loop (forward)
    for i in range(m):
        beta = rho[i] * dot(Y[i], r)
        r = r + S[i] * (alpha[i] - beta)
    
    return r
```

### Powell Damping

Ensure positive definiteness:
```
if s^T y < 0.2 * s^T H s:
    θ = (0.8 * s^T H s) / (s^T H s - s^T y)
    y = θ * y + (1-θ) * H @ s
```

This prevents `H` from losing positive definiteness.

---

## Convergence Criteria

### Practical SQP Criteria

SQPAX uses three-tier convergence checking:

#### Tier 1: KKT Satisfied (Strict)
```
||∇L|| < tol_grad  AND  ||c|| < tol_constr
```

Both stationarity and feasibility satisfied.

#### Tier 2: Zero QP Step + Feasible
```
||d|| < tol_step  AND  ||c|| < tol_constr
```

QP subproblem suggests no progress can be made while constraints are satisfied.

#### Tier 3: Feasible + Small Historical Step
```
||c|| < tol_constr  AND  ||α·d||_{prev} < tol_step
```

Constraints satisfied and previous step was tiny.

### Parameter Defaults

| Parameter | Default | Meaning |
|-----------|---------|---------|
| `tol_grad` | 1e-6 | Lagrangian gradient tolerance |
| `tol_constr` | 1e-6 | Constraint violation tolerance |
| `tol_step` | 1e-10 | Step size tolerance |

### Success Indicators

- **"KKT satisfied"**: Both stationarity and feasibility achieved
- **"Zero QP step, feasible"**: At feasible point with zero QP direction
- **"Feasible, small step"**: Feasible but slow progress

---

## Summary

| Component | Method | Complexity |
|-----------|--------|------------|
| Jacobian | Graph coloring + JVP | O(p) instead of O(n) |
| Hessian | L-BFGS or Exact | O(nm) or O(n²) |
| QP Solve | Direct KKT or PDHCG | O((n+m)³) or iterative |
| Gradient | ∇f - J^T λ | O(mn) |
| Convergence | KKT or small step | - |

---

## References

1. Nocedal & Wright. "Numerical Optimization". Springer, 2006.
2. Gebremedhin et al. "What color is your Jacobian?". SIAM, 2005.
3. Byrd et al. "Representations of quasi-Newton matrices". Math. Prog., 1994.
