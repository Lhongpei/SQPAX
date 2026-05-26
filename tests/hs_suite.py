"""Hock–Schittkowski test problems 1-20 in JAX, for sqpax benchmarking.

Each problem returns a dict with:
    obj      : callable x → scalar
    cstr     : callable y → vector (equality constraints only)
                where y = [x; slacks] if the original problem had inequalities.
    n_vars   : int (after slack lift)
    n_constr : int
    x_lb     : array (n_vars,) or None
    x_ub     : array (n_vars,) or None
    x0       : initial point (n_vars,)
    f_star   : known optimum (objective value)
    x_star   : known optimum point (n_vars,), padded with slack value 0 if needed

Inequalities g(x) ≥ 0 are lifted via a slack variable s ≥ 0:
    g(x) - s = 0,  s ≥ 0.

Reference
---------
Hock, W., Schittkowski, K. (1981). "Test Examples for Nonlinear Programming
Codes." Lecture Notes in Economics and Mathematical Systems 187, Springer.
"""
import numpy as np
import scipy.sparse as sp
import jax.numpy as jnp


def _problem(obj, cstr, n_vars, n_constr, x_lb, x_ub, x0, f_star, x_star,
             J_pattern=None, name=""):
    if J_pattern is None:
        J_pattern = sp.csc_matrix(np.ones((max(n_constr, 1), n_vars)))
    return dict(
        name=name,
        obj=obj, cstr=cstr,
        n_vars=n_vars, n_constr=n_constr,
        x_lb=x_lb, x_ub=x_ub,
        x0=np.asarray(x0, dtype=np.float64),
        f_star=float(f_star),
        x_star=np.asarray(x_star, dtype=np.float64),
        J_pattern=J_pattern,
    )


# ============================================================
# HS001 — Rosenbrock with one bound
#   min  100(x2-x1²)² + (1-x1)²,    x2 ≥ -1.5
#   x* = (1, 1),  f* = 0
# ============================================================
def hs001():
    def obj(x): return 100.0*(x[1] - x[0]**2)**2 + (1 - x[0])**2
    def cstr(x): return jnp.array([0.0 * x[0]])    # trivial 0=0
    return _problem(obj, cstr,
                    n_vars=2, n_constr=1,
                    x_lb=np.array([-np.inf, -1.5]),
                    x_ub=np.array([ np.inf,  np.inf]),
                    x0=[-2.0, 1.0],
                    f_star=0.0, x_star=[1.0, 1.0],
                    J_pattern=sp.csc_matrix(np.array([[0.0, 0.0]])),
                    name="HS001")


# HS002 — Rosenbrock with x2 ≥ 1.5  (unattainable global; local KKT at boundary)
def hs002():
    def obj(x): return 100.0*(x[1] - x[0]**2)**2 + (1 - x[0])**2
    def cstr(x): return jnp.array([0.0 * x[0]])
    # Local optimum: x_2 = 1.5, x_1 = (2/3)·cos(arccos(...)) ≈ 1.2243
    # Approx published values: f* ≈ 0.05042618, x* ≈ (1.22437, 1.5)
    return _problem(obj, cstr, n_vars=2, n_constr=1,
                    x_lb=np.array([-np.inf, 1.5]),
                    x_ub=np.array([ np.inf, np.inf]),
                    x0=[-2.0, 1.0],
                    f_star=0.05042618,
                    x_star=[1.22437, 1.5],
                    J_pattern=sp.csc_matrix(np.array([[0.0, 0.0]])),
                    name="HS002")


# HS003 — min 1e-5 (x2-x1)² + x2,   x2 ≥ 0
#   x* = (0, 0),  f* = 0
def hs003():
    def obj(x): return 1e-5 * (x[1] - x[0])**2 + x[1]
    def cstr(x): return jnp.array([0.0 * x[0]])
    return _problem(obj, cstr, n_vars=2, n_constr=1,
                    x_lb=np.array([-np.inf, 0.0]),
                    x_ub=np.array([ np.inf, np.inf]),
                    x0=[10.0, 1.0],
                    f_star=0.0, x_star=[0.0, 0.0],
                    J_pattern=sp.csc_matrix(np.array([[0.0, 0.0]])),
                    name="HS003")


# HS004 — min (x1+1)³/3 + x2,  x1 ≥ 1, x2 ≥ 0
#   x* = (1, 0),  f* = 8/3
def hs004():
    def obj(x): return (x[0] + 1.0)**3 / 3.0 + x[1]
    def cstr(x): return jnp.array([0.0 * x[0]])
    return _problem(obj, cstr, n_vars=2, n_constr=1,
                    x_lb=np.array([1.0, 0.0]),
                    x_ub=np.array([np.inf, np.inf]),
                    x0=[1.125, 0.125],
                    f_star=8.0/3.0, x_star=[1.0, 0.0],
                    J_pattern=sp.csc_matrix(np.array([[0.0, 0.0]])),
                    name="HS004")


# HS005 — min sin(x1+x2) + (x1-x2)² - 1.5·x1 + 2.5·x2 + 1
#   bounds: -1.5 ≤ x1 ≤ 4, -3 ≤ x2 ≤ 3
#   x* = (-π/3+1/2, -π/3-1/2),  f* = -√3/2 - π/3
def hs005():
    def obj(x): return jnp.sin(x[0]+x[1]) + (x[0]-x[1])**2 - 1.5*x[0] + 2.5*x[1] + 1.0
    def cstr(x): return jnp.array([0.0 * x[0]])
    return _problem(obj, cstr, n_vars=2, n_constr=1,
                    x_lb=np.array([-1.5, -3.0]),
                    x_ub=np.array([4.0, 3.0]),
                    x0=[0.0, 0.0],
                    f_star=-np.sqrt(3.0)/2.0 - np.pi/3.0,
                    x_star=[-np.pi/3 + 0.5, -np.pi/3 - 0.5],
                    J_pattern=sp.csc_matrix(np.array([[0.0, 0.0]])),
                    name="HS005")


# ============================================================
# HS006 — min (1-x1)² s.t. 10(x2 - x1²) = 0
#   x* = (1, 1),  f* = 0
# ============================================================
def hs006():
    def obj(x): return (1.0 - x[0])**2
    def cstr(x): return jnp.array([10.0 * (x[1] - x[0]**2)])
    return _problem(obj, cstr, n_vars=2, n_constr=1,
                    x_lb=None, x_ub=None,
                    x0=[-1.2, 1.0],
                    f_star=0.0, x_star=[1.0, 1.0],
                    name="HS006")


# HS007 — min log(1+x1²) - x2  s.t. (1+x1²)² + x2² - 4 = 0
#   x* = (0, √3),  f* = -√3
def hs007():
    def obj(x): return jnp.log(1.0 + x[0]**2) - x[1]
    def cstr(x): return jnp.array([(1.0 + x[0]**2)**2 + x[1]**2 - 4.0])
    return _problem(obj, cstr, n_vars=2, n_constr=1,
                    x_lb=None, x_ub=None,
                    x0=[2.0, 2.0],
                    f_star=-np.sqrt(3.0),
                    x_star=[0.0, np.sqrt(3.0)],
                    name="HS007")


# HS008 — feasibility: x1² + x2² - 25 = 0, x1·x2 - 9 = 0
#   x* = (√((25+√337)/2), 9/x1*),  f* = -1 (constant obj)
def hs008():
    def obj(x): return -1.0 + 0.0 * x[0]
    def cstr(x): return jnp.array([
        x[0]**2 + x[1]**2 - 25.0,
        x[0]*x[1] - 9.0,
    ])
    x1s = np.sqrt((25.0 + np.sqrt(337.0)) / 2.0)
    return _problem(obj, cstr, n_vars=2, n_constr=2,
                    x_lb=None, x_ub=None,
                    x0=[2.0, 1.0],
                    f_star=-1.0,
                    x_star=[x1s, 9.0 / x1s],
                    name="HS008")


# HS009 — min sin(πx1/12) · cos(πx2/16)  s.t. 4x1 - 3x2 = 0
#   x* = (3k, 4k), f* = -0.5 for any integer k
def hs009():
    def obj(x): return jnp.sin(jnp.pi * x[0] / 12.0) * jnp.cos(jnp.pi * x[1] / 16.0)
    def cstr(x): return jnp.array([4.0*x[0] - 3.0*x[1]])
    return _problem(obj, cstr, n_vars=2, n_constr=1,
                    x_lb=None, x_ub=None,
                    x0=[0.0, 0.0],
                    f_star=-0.5,
                    x_star=[-3.0, -4.0],
                    name="HS009")


# ============================================================
# Inequality problems — lifted via slacks s ≥ 0
# Variable layout: y = [x, s]
# ============================================================

# HS010 — min x1 - x2  s.t. -3x1² + 2x1x2 - x2² + 1 ≥ 0
#   lifted: c(y) = -3x1² + 2x1x2 - x2² + 1 - s = 0,  s ≥ 0
#   x* = (0, 1),  f* = -1
def hs010():
    def obj(y): return y[0] - y[1]
    def cstr(y):
        return jnp.array([-3.0*y[0]**2 + 2.0*y[0]*y[1] - y[1]**2 + 1.0 - y[2]])
    return _problem(obj, cstr, n_vars=3, n_constr=1,
                    x_lb=np.array([-np.inf, -np.inf, 0.0]),
                    x_ub=np.array([ np.inf,  np.inf, np.inf]),
                    x0=[-10.0, 10.0, 1.0],
                    f_star=-1.0,
                    x_star=[0.0, 1.0, 0.0],
                    name="HS010")


# HS011 — min (x1-5)² + x2² - 25  s.t. -x1² + x2 ≥ 0
#   x* = (1.234..., 1.523...),  f* ≈ -8.498
def hs011():
    def obj(y): return (y[0] - 5.0)**2 + y[1]**2 - 25.0
    def cstr(y): return jnp.array([-y[0]**2 + y[1] - y[2]])
    return _problem(obj, cstr, n_vars=3, n_constr=1,
                    x_lb=np.array([-np.inf, -np.inf, 0.0]),
                    x_ub=np.array([ np.inf,  np.inf, np.inf]),
                    x0=[4.9, 0.1, 0.0],
                    f_star=-8.4984642,
                    x_star=[1.2347, 1.5246, 0.0],
                    name="HS011")


# HS012 — min 0.5 x1² + x2² - x1 x2 - 7 x1 - 7 x2  s.t. 25 - 4 x1² - x2² ≥ 0
#   x* = (2, 3),  f* = -30
def hs012():
    def obj(y): return 0.5*y[0]**2 + y[1]**2 - y[0]*y[1] - 7.0*y[0] - 7.0*y[1]
    def cstr(y): return jnp.array([25.0 - 4.0*y[0]**2 - y[1]**2 - y[2]])
    return _problem(obj, cstr, n_vars=3, n_constr=1,
                    x_lb=np.array([-np.inf, -np.inf, 0.0]),
                    x_ub=np.array([ np.inf,  np.inf, np.inf]),
                    x0=[0.0, 0.0, 25.0],
                    f_star=-30.0,
                    x_star=[2.0, 3.0, 0.0],
                    name="HS012")


# HS013 — min (x1-2)² + x2²  s.t. (1-x1)³ - x2 ≥ 0,  x1 ≥ 0, x2 ≥ 0
#   x* = (1, 0),  f* = 1
def hs013():
    def obj(y): return (y[0] - 2.0)**2 + y[1]**2
    def cstr(y): return jnp.array([(1.0 - y[0])**3 - y[1] - y[2]])
    return _problem(obj, cstr, n_vars=3, n_constr=1,
                    x_lb=np.array([0.0, 0.0, 0.0]),
                    x_ub=np.array([np.inf, np.inf, np.inf]),
                    x0=[-2.0, -2.0, 0.0],
                    f_star=1.0,
                    x_star=[1.0, 0.0, 0.0],
                    name="HS013")


# HS014 — min (x1-2)² + (x2-1)²
#   s.t. -0.25 x1² - x2² + 1 ≥ 0,   x1 - 2x2 + 1 = 0
#   x* = ((7-√7)/3, (√7-1)/3) ≈ (1.4514, 0.5486),  f* = 9 - 2.875·√7 ≈ 1.3935
def hs014():
    def obj(y): return (y[0] - 2.0)**2 + (y[1] - 1.0)**2
    def cstr(y): return jnp.array([
        -0.25*y[0]**2 - y[1]**2 + 1.0 - y[2],   # inequality → slack
        y[0] - 2.0*y[1] + 1.0,                  # equality
    ])
    x1 = (7.0 - np.sqrt(7.0)) / 3.0
    x2 = (np.sqrt(7.0) - 1.0) / 3.0
    return _problem(obj, cstr, n_vars=3, n_constr=2,
                    x_lb=np.array([-np.inf, -np.inf, 0.0]),
                    x_ub=np.array([ np.inf,  np.inf, np.inf]),
                    x0=[2.0, 2.0, 1.0],
                    f_star=9.0 - 2.875*np.sqrt(7.0),
                    x_star=[x1, x2, 0.0],
                    name="HS014")


# HS015 — min 100(x2-x1²)² + (1-x1)²
#   s.t. x1·x2 - 1 ≥ 0,  x1 + x2² ≥ 0,  x1 ≤ 0.5
#   x* = (0.5, 2),  f* = 306.5
def hs015():
    def obj(y): return 100.0*(y[1] - y[0]**2)**2 + (1.0 - y[0])**2
    def cstr(y): return jnp.array([
        y[0]*y[1] - 1.0 - y[2],
        y[0] + y[1]**2 - y[3],
    ])
    return _problem(obj, cstr, n_vars=4, n_constr=2,
                    x_lb=np.array([-np.inf, -np.inf, 0.0, 0.0]),
                    x_ub=np.array([0.5, np.inf, np.inf, np.inf]),
                    x0=[-2.0, 1.0, 0.0, 0.0],
                    f_star=306.5,
                    x_star=[0.5, 2.0, 0.0, 4.5],
                    name="HS015")


# HS016 — min 100(x2-x1²)² + (1-x1)²
#   s.t. x1 + x2² ≥ 0,  x1² + x2 ≥ 0,  -2 ≤ x1 ≤ 0.5,  x2 ≤ 1
#   x* = (0.5, 0.25),  f* = 0.25
def hs016():
    def obj(y): return 100.0*(y[1] - y[0]**2)**2 + (1.0 - y[0])**2
    def cstr(y): return jnp.array([
        y[0] + y[1]**2 - y[2],
        y[0]**2 + y[1] - y[3],
    ])
    return _problem(obj, cstr, n_vars=4, n_constr=2,
                    x_lb=np.array([-2.0, -np.inf, 0.0, 0.0]),
                    x_ub=np.array([0.5, 1.0, np.inf, np.inf]),
                    x0=[-2.0, 1.0, 0.0, 0.0],
                    f_star=0.25,
                    x_star=[0.5, 0.25, 0.5625, 0.5],
                    name="HS016")


# HS017 — min 100(x2-x1²)² + (1-x1)²
#   s.t. x2 - x1² ≥ 0,  x1 - x2² ≥ 0,  -0.5 ≤ x1 ≤ 0.5, x2 ≤ 1
#   x* = (0, 0), f* = 1 (LOCAL — global is at (1,1) but that's boundary-of-bounds; HS17 has obj=1 at (0,0))
#   Hock-Schittkowski reports x*=(0,0), f*=1
def hs017():
    def obj(y): return 100.0*(y[1] - y[0]**2)**2 + (1.0 - y[0])**2
    def cstr(y): return jnp.array([
        y[1] - y[0]**2 - y[2],
        y[0] - y[1]**2 - y[3],
    ])
    return _problem(obj, cstr, n_vars=4, n_constr=2,
                    x_lb=np.array([-0.5, -np.inf, 0.0, 0.0]),
                    x_ub=np.array([0.5, 1.0, np.inf, np.inf]),
                    x0=[-2.0, 1.0, 0.0, 0.0],
                    f_star=1.0,
                    x_star=[0.0, 0.0, 0.0, 0.0],
                    name="HS017")


# HS018 — min 0.01 x1² + x2²
#   s.t. x1·x2 - 25 ≥ 0,  x1² + x2² - 25 ≥ 0,
#        2 ≤ x1 ≤ 50, 0 ≤ x2 ≤ 50
#   x* = (√250, √2.5),  f* = 5
def hs018():
    def obj(y): return 0.01*y[0]**2 + y[1]**2
    def cstr(y): return jnp.array([
        y[0]*y[1] - 25.0 - y[2],
        y[0]**2 + y[1]**2 - 25.0 - y[3],
    ])
    return _problem(obj, cstr, n_vars=4, n_constr=2,
                    x_lb=np.array([2.0, 0.0, 0.0, 0.0]),
                    x_ub=np.array([50.0, 50.0, np.inf, np.inf]),
                    x0=[2.0, 2.0, 0.0, 0.0],
                    f_star=5.0,
                    x_star=[np.sqrt(250.0), np.sqrt(2.5), 0.0, 0.0],
                    name="HS018")


# HS019 — min (x1-10)³ + (x2-20)³
#   s.t. (x1-5)² + (x2-5)² - 100 ≥ 0,  -(x2-5)² - (x1-6)² + 82.81 ≥ 0
#        13 ≤ x1 ≤ 100,  0 ≤ x2 ≤ 100
#   x* ≈ (14.095, 0.84296),  f* ≈ -6961.8
def hs019():
    def obj(y): return (y[0] - 10.0)**3 + (y[1] - 20.0)**3
    def cstr(y): return jnp.array([
        (y[0]-5.0)**2 + (y[1]-5.0)**2 - 100.0 - y[2],
        -(y[1]-5.0)**2 - (y[0]-6.0)**2 + 82.81 - y[3],
    ])
    return _problem(obj, cstr, n_vars=4, n_constr=2,
                    x_lb=np.array([13.0, 0.0, 0.0, 0.0]),
                    x_ub=np.array([100.0, 100.0, np.inf, np.inf]),
                    x0=[20.1, 5.84, 0.0, 0.0],
                    f_star=-6961.81381,
                    x_star=[14.095, 0.84296, 0.0, 0.0],
                    name="HS019")


# HS020 — min 100(x2-x1²)² + (1-x1)²
#   s.t. x1 + x2² ≥ 0,  x1² + x2 ≥ 0,  x1² + x2² - 1 ≥ 0
#        -0.5 ≤ x1 ≤ 0.5
#   x* = (0.5, √0.75),  f* = (1/2)·(81 - 1·√3 + ...) ≈ 38.198
#   Actually HS reports: f* = 38.1986841, x* = (0.5, sqrt(0.75)) is wrong;
#   correct is (0.5, sqrt(3)/2) per Schittkowski.
def hs020():
    def obj(y): return 100.0*(y[1] - y[0]**2)**2 + (1.0 - y[0])**2
    def cstr(y): return jnp.array([
        y[0] + y[1]**2 - y[2],
        y[0]**2 + y[1] - y[3],
        y[0]**2 + y[1]**2 - 1.0 - y[4],
    ])
    return _problem(obj, cstr, n_vars=5, n_constr=3,
                    x_lb=np.array([-0.5, -np.inf, 0.0, 0.0, 0.0]),
                    x_ub=np.array([0.5, np.inf, np.inf, np.inf, np.inf]),
                    x0=[-2.0, 1.0, 0.0, 0.0, 0.0],
                    f_star=38.1986841,
                    x_star=[0.5, np.sqrt(3.0)/2.0, 0.0, 0.0, 0.0],
                    name="HS020")


ALL_PROBLEMS = [
    hs001, hs002, hs003, hs004, hs005,
    hs006, hs007, hs008, hs009,
    hs010, hs011, hs012, hs013, hs014, hs015,
    hs016, hs017, hs018, hs019, hs020,
]
