"""Isolate which SQP-context data shape triggers the crash.

Hypotheses, tested incrementally:
  V1: sp.csc_matrix(dense_2x2)        — H from L-BFGS dense materialization
  V2: sp.csc_matrix of all-zero       — A from trivial constraint Jacobian
  V3: np.array(jax_grad)              — g from JAX-derived gradient
  V4: half-inf bounds + dense H + zero A combined
"""
import numpy as np
import scipy.sparse as sp
import jax, jax.numpy as jnp
jax.config.update('jax_enable_x64', True)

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
    print(f"OK status={m.Status} iter={m.IterCount} x={np.array(m.X)}")


n = 2
v_inf_lb = np.full(n, -np.inf)
v_inf_ub = np.full(n,  np.inf)

# ------ Warmup phase (matching what SQP Demo 2 does first) ------
print("=== Warmup: 4 equality QPs with no bounds ===")
H_warmup = sp.csc_matrix(np.array([[2.0, 0.0], [0.0, 2.0]]))
A_warmup = sp.csc_matrix(np.array([[1.0, 1.0]]))
for k in range(25):   # match SQP-Demo2 call count incl line-search
    solve(f"warmup k={k:02d}", H_warmup,
          np.array([-2.0 + 0.01*k, -5.0 + 0.01*k]),
          A_warmup, np.array([-3.0 + 0.001*k]), np.array([-3.0 + 0.001*k]),
          v_inf_lb, v_inf_ub)

# ------ V1: dense->CSC H + sparse A + bounds ------
print("\n=== V1: H = sp.csc_matrix(dense_eye), zero-A, half-inf bounds ===")
H_dense = np.eye(n)                 # what L-BFGS get_dense_B returns initially
H_v1 = sp.csc_matrix(H_dense)       # converted from dense
A_zero = sp.csc_matrix(np.zeros((1, n)))
v_lb = np.array([-np.inf, -1.5])
v_ub = np.array([np.inf, np.inf])
solve("V1: dense->CSC H, zero A, half-inf bound",
      H_v1, np.array([-2.0, -2.0]),
      A_zero, np.array([0.0]), np.array([0.0]),
      v_lb, v_ub)

# ------ V2: same but with EXPLICIT zero pattern in A ------
print("\n=== V2: A built from explicit (data, indices, indptr) with nnz=0 ===")
A_explicit_zero = sp.csc_matrix(
    (np.array([0.0, 0.0]),         # values (explicit zeros)
     np.array([0, 0]),               # row indices
     np.array([0, 1, 2])),           # indptr
    shape=(1, n)
)
solve("V2: A explicit-zero CSC, half-inf bound",
      H_v1, np.array([-2.0, -2.0]),
      A_explicit_zero, np.array([0.0]), np.array([0.0]),
      v_lb, v_ub)

# ------ V3: g from JAX (np.array(jnp.array(...))) ------
print("\n=== V3: g constructed via np.array(jax_array) ===")
g_jax = np.array(jnp.array([-2.0, -2.0]))   # what np.array(self.grad_func(x_k)) gives
print(f"  g dtype={g_jax.dtype} contig={g_jax.flags.c_contiguous} strides={g_jax.strides}")
solve("V3: JAX-sourced g, half-inf bound",
      H_v1, g_jax,
      A_zero, np.array([0.0]), np.array([0.0]),
      v_lb, v_ub)

# ------ V4: combine all SQP-like data shapes ------
print("\n=== V4: everything from JAX→np pipeline (closest to SQP path) ===")
H_jax = np.array(jnp.eye(n))
g_jax = np.array(jnp.array([-2.0, -2.0]))
c_jax = np.array(jnp.array([0.0]))
v_lb_jax = np.array(jnp.array([-np.inf, -1.5]))
v_ub_jax = np.array(jnp.array([np.inf, np.inf]))
H_jax_csc = sp.csc_matrix(H_jax)
solve("V4: full JAX pipeline",
      H_jax_csc, g_jax,
      A_zero, c_jax, c_jax,
      v_lb_jax, v_ub_jax)

print("\nDone — last surviving label is the line just before the crash.")
