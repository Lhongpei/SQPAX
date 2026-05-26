"""Hock-Schittkowski problems — real NLP tests for SQP+PDHCG.

HS001: 2-var, nonlinear obj, lower bound on x[1]. Equality slack via no constraint
       (becomes unconstrained-with-bound; use sphere-style trick for equality test).
HS006: 2-var, 1 nonlinear equality, no bounds.
HS071: 4-var, 1 nonlinear equality + 1 nonlinear inequality (we treat inequality as
       equality with introduced slack), with bounds 1 ≤ x ≤ 5.

Reference: Hock, W., Schittkowski, K. (1981). "Test Examples for Nonlinear Programming
Codes." Lecture Notes in Economics and Mathematical Systems 187, Springer.
"""

import sys, time
sys.path.insert(0, '/home/sevan/PDHCG_SQP/src')

import numpy as np
import scipy.sparse as sp
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)
from sqpax import SQPSolver
from sqpax.utils.logger import LogLevel


def run(name, solver_fn, x_star, f_star, tol_x=1e-3, tol_f=1e-3):
    """Run a single test, report pass/fail and key numbers."""
    print(f"\n--- {name} ---")
    print(f"  target: f* = {f_star:.4e}, x* = {np.array(x_star)}")
    for qp in ["pdhcg"]:
        try:
            t0 = time.time()
            res = solver_fn(qp)
            t = time.time() - t0
            x_err = np.linalg.norm(np.array(res.x) - np.array(x_star), np.inf)
            f_err = abs(res.obj_val - f_star)
            ok_x = x_err < tol_x
            ok_f = f_err < tol_f
            mark = "✓" if (res.success and ok_x and ok_f) else "✗"
            print(f"  {mark} [{qp:5s}] iter={res.n_iter:3d}  f={res.obj_val:.4e} (err {f_err:.1e})  "
                  f"||x-x*||={x_err:.1e}  ||c||={res.constr_norm:.1e}  "
                  f"||∇L||={res.grad_norm:.1e}  t={t:.1f}s  msg={res.message}")
        except Exception as e:
            print(f"  ✗ [{qp:5s}] CRASHED: {e}")


# ---------- HS001 ----------
# min 100(x2 - x1²)² + (1 - x1)²
# s.t. x2 ≥ -1.5
# Solution: x* = (1, 1), f* = 0
def hs001(qp):
    def obj(x):
        return 100.0 * (x[1] - x[0]**2)**2 + (1.0 - x[0])**2

    def cstr(x):
        # No equality; add a trivial 0 = 0 to satisfy the API
        return jnp.array([0.0 * x[0]])

    J_pat = sp.csc_matrix(np.array([[0.0, 0.0]]))
    x_lb = np.array([-np.inf, -1.5])
    x_ub = np.array([np.inf, np.inf])

    solver = SQPSolver(
        obj, cstr, J_pat, n_vars=2, n_constrs=1,
        hessian_mode="lbfgs", qp_solver=qp,
        qp_options={"opt_tol": 1e-7, "feas_tol": 1e-7, "log_level": 0,
                    "iteration_limit": 50000},
        max_iter=200, log_level=LogLevel.SILENT,
        tol_grad=1e-4, tol_constr=1e-6,
        x_lb=x_lb, x_ub=x_ub,
    )
    return solver.solve(jnp.array([-2.0, 1.0]))


run("HS001", hs001, x_star=[1.0, 1.0], f_star=0.0, tol_x=1e-2, tol_f=1e-3)


# ---------- HS006 ----------
# min (1 - x1)²
# s.t. 10(x2 - x1²) = 0
# Solution: x* = (1, 1), f* = 0
def hs006(qp):
    def obj(x):
        return (1.0 - x[0])**2

    def cstr(x):
        return jnp.array([10.0 * (x[1] - x[0]**2)])

    J_pat = sp.csc_matrix(np.array([[1.0, 1.0]]))

    solver = SQPSolver(
        obj, cstr, J_pat, n_vars=2, n_constrs=1,
        hessian_mode="lbfgs", qp_solver=qp,
        qp_options={"opt_tol": 1e-7, "feas_tol": 1e-7, "log_level": 0,
                    "iteration_limit": 50000},
        max_iter=200, log_level=LogLevel.SILENT,
        tol_grad=1e-4, tol_constr=1e-6,
    )
    return solver.solve(jnp.array([-1.2, 1.0]))


run("HS006", hs006, x_star=[1.0, 1.0], f_star=0.0, tol_x=1e-2, tol_f=1e-4)


# ---------- HS071 ----------
# min  x1*x4*(x1+x2+x3) + x3
# s.t. x1*x2*x3*x4 ≥ 25            (inequality → slack: x1*x2*x3*x4 - s = 25, s ≥ 0)
#      x1²+x2²+x3²+x4² = 40
#      1 ≤ xi ≤ 5
# Solution: x* ≈ (1.0, 4.7430, 3.8211, 1.3794), f* ≈ 17.0140
# To stay equality-only we lift the inequality via a slack variable:
#   y = [x; s], n=5
def hs071(qp):
    def obj(y):
        x = y[:4]
        return x[0] * x[3] * (x[0] + x[1] + x[2]) + x[2]

    def cstr(y):
        x, s = y[:4], y[4]
        return jnp.array([
            x[0] * x[1] * x[2] * x[3] - s - 25.0,    # = 0
            x[0]**2 + x[1]**2 + x[2]**2 + x[3]**2 - 40.0,
        ])

    J_pat = sp.csc_matrix(np.ones((2, 5)))
    y_lb = np.array([1.0, 1.0, 1.0, 1.0, 0.0])
    y_ub = np.array([5.0, 5.0, 5.0, 5.0, 1e6])

    solver = SQPSolver(
        obj, cstr, J_pat, n_vars=5, n_constrs=2,
        hessian_mode="lbfgs", qp_solver=qp,
        qp_options={"opt_tol": 1e-6, "feas_tol": 1e-6, "log_level": 0,
                    "iteration_limit": 100000},
        max_iter=300, log_level=LogLevel.SILENT,
        tol_grad=1e-3, tol_constr=1e-5,
        x_lb=y_lb, x_ub=y_ub,
    )
    return solver.solve(jnp.array([1.0, 5.0, 5.0, 1.0, 0.0]))


# x_star for HS071 is just the x-part; padded with slack value
x_star_071 = [1.0, 4.7430, 3.8211, 1.3794, 1.0 * 4.7430 * 3.8211 * 1.3794 - 25.0]
run("HS071", hs071, x_star=x_star_071, f_star=17.0140, tol_x=5e-2, tol_f=1e-2)
