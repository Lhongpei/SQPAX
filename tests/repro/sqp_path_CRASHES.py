"""Second repro: mimic the SQP loop pattern that crashed.

The standalone test didn't crash. The crash happened when SQPSolver ran
PDHCG twice on different problems in the same process. This script
emulates that: multiple SQPSolver instances with different problems.
"""
import sys
sys.path.insert(0, '/home/sevan/PDHCG_SQP/src')

import numpy as np
import scipy.sparse as sp
import jax, jax.numpy as jnp
jax.config.update('jax_enable_x64', True)

from sqpax import SQPSolver
from sqpax.utils.logger import LogLevel


def solve_demo2():
    """Equality only, no bounds."""
    def obj(x):
        return (x[0] - 1.0)**2 + (x[1] - 2.5)**2
    def cstr(x):
        return jnp.array([x[0] + x[1] - 3.0])
    J = sp.csc_matrix(np.array([[1.0, 1.0]]))
    s = SQPSolver(obj, cstr, J, n_vars=2, n_constrs=1,
                  hessian_mode='exact', qp_solver='pdhcg',
                  qp_options={'opt_tol':1e-8,'feas_tol':1e-8,
                              'log_level':0,'iteration_limit':50000},
                  max_iter=20, log_level=LogLevel.SILENT,
                  tol_grad=1e-5, tol_constr=1e-5)
    return s.solve(jnp.zeros(2))


def solve_hs001():
    """Bound only, trivial equality."""
    def f(x): return 100.0*(x[1] - x[0]**2)**2 + (1 - x[0])**2
    def c(x): return jnp.array([0.0 * x[0]])
    J = sp.csc_matrix(np.array([[0.0, 0.0]]))
    s = SQPSolver(f, c, J, n_vars=2, n_constrs=1,
                  hessian_mode='lbfgs', qp_solver='pdhcg',
                  qp_options={'opt_tol':1e-7,'feas_tol':1e-7,
                              'log_level':0,'iteration_limit':50000},
                  max_iter=100, log_level=LogLevel.SILENT,
                  tol_grad=1e-3, tol_constr=1e-5,
                  x_lb=np.array([-np.inf, -1.5]),
                  x_ub=np.array([np.inf, np.inf]))
    return s.solve(jnp.array([-2.0, 1.0]))


print("Call 1: Demo 2 (equality only) ...", flush=True)
r1 = solve_demo2()
print(f"  iter={r1.n_iter}, success={r1.success}, x={r1.x}")

print("\nCall 2: HS001 (bound only)  <-- THIS is where the previous crash happened",
      flush=True)
r2 = solve_hs001()
print(f"  iter={r2.n_iter}, success={r2.success}, x={r2.x}")

print("\nCall 3: Demo 2 again ...", flush=True)
r3 = solve_demo2()
print(f"  iter={r3.n_iter}, success={r3.success}, x={r3.x}")

print("\nCall 4: HS001 again ...", flush=True)
r4 = solve_hs001()
print(f"  iter={r4.n_iter}, success={r4.success}, x={r4.x}")

print("\nIf you see this, no crash occurred. Trigger is more subtle.")
