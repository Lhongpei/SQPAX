"""Minimal repro: PDHCG-II CUDA crash when switching from no-bounds
to bounds in the same process.

Trigger sequence:
  1. Solve N QPs with variable_lower_bound = variable_upper_bound = ±inf
  2. Solve ONE QP with finite (or partially-inf) variable bounds
  3. Second call segfaults inside utils.cu:823 cudaErrorIllegalAddress

Tested on PDHCG 0.1.5, NVIDIA H100, CUDA 12.6 driver, libcudart 12.
"""
import numpy as np
import scipy.sparse as sp
from pdhcg import Model


def solve(tag, H, g, A, c_lb, c_ub, v_lb, v_ub):
    print(f"  [{tag}] ...", flush=True, end=" ")
    m = Model(
        objective_matrix=H,
        objective_matrix_low_rank=None,
        objective_vector=g,
        constraint_matrix=A,
        constraint_lower_bound=c_lb,
        constraint_upper_bound=c_ub,
        variable_lower_bound=v_lb,
        variable_upper_bound=v_ub,
    )
    m.setParams(LogLevel=0, OptTol=1e-7, FeasTol=1e-7,
                IterationLimit=20000, TimeLimit=5.0)
    m.optimize()
    print(f"OK status={m.Status} iter={m.IterCount}")


n = 2
H = sp.csc_matrix(np.array([[2.0, 0.0], [0.0, 2.0]]))   # const PD diag
A_eq = sp.csc_matrix(np.array([[1.0, 1.0]]))             # equality A=ones
g_seq = [np.array([-2.0, -5.0]),
         np.array([-0.5, -0.5]),
         np.array([-0.4, -0.4]),
         np.array([-0.45, -0.45])]
c_seq = [np.array([-3.0]),
         np.array([0.0]),
         np.array([1e-7]),
         np.array([-1e-7])]

v_inf_lb = np.full(n, -np.inf)
v_inf_ub = np.full(n,  np.inf)

# Phase 1: a few solves WITHOUT bounds
for k, (g, c) in enumerate(zip(g_seq, c_seq)):
    solve(f"phase-1 no-bounds k={k}",
          H, g, A_eq, c, c, v_inf_lb, v_inf_ub)

# Phase 2: switch to a QP WITH bounds — triggers the crash
print("\n>>> Switching to a QP with variable bounds <<<")

A_triv = sp.csc_matrix(np.zeros((1, n)))
c_triv = np.array([0.0])
v_lb_finite = np.array([-np.inf, -1.5])  # HS001-style half-inf
v_ub_finite = np.array([ np.inf,  np.inf])

solve("phase-2 with-bounds",
      H, np.array([-2.0, -2.0]), A_triv, c_triv, c_triv,
      v_lb_finite, v_ub_finite)

print("\nIf you see this line, the bug did NOT reproduce in this minimal form.")
