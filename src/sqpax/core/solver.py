"""
SQPAX: Unified SQP Solver

Supports:
- hessian_mode="lbfgs": L-BFGS approximation (default, for large problems)
- hessian_mode="exact": Exact Lagrangian Hessian (for small problems)

And pluggable QP backends via qp_solver parameter.
"""

from typing import Callable, Optional, Dict, Any, Tuple
from dataclasses import dataclass
import time

import jax
import jax.numpy as jnp
import numpy as np
import scipy.sparse as sp

from sqpax.sparse.jacobi import SparseJacobianCalculator
from sqpax.core.lbfgs import DampedLBFGS
from sqpax.core.line_search import FilterLineSearch
from sqpax.core.restoration import FeasibilityRestoration
from sqpax.core.kkt import compute_kkt_residual
from sqpax.qp_interface.base import QPProblem, QPSolution
from sqpax.qp_interface.direct_kkt_solver import DirectKKTSolver
from sqpax.utils.logger import SQPLogger, LogLevel

jax.config.update("jax_enable_x64", True)


def _is_better_global(c1: float, f1: float, c2: float, f2: float, tol: float) -> bool:
    """Compare two (||c||, f) candidates lexicographically with a feasibility band.

    A point is "better" if:
      • both feasible (||c|| ≤ tol) and f1 < f2, OR
      • exactly one feasible (it wins), OR
      • both infeasible and (||c||+|f|) is smaller.
    """
    if c1 <= tol and c2 <= tol:
        return f1 < f2
    if c1 <= tol and c2 > tol:
        return True
    if c1 > tol and c2 <= tol:
        return False
    return (c1 + abs(f1)) < (c2 + abs(f2))


@dataclass
class SQPResult:
    """SQP solution result."""
    x: np.ndarray
    lambda_eq: np.ndarray
    success: bool
    message: str
    n_iter: int
    obj_val: float
    grad_norm: float
    constr_norm: float
    solve_time: float
    history: Dict[str, list]


class SQPSolver:
    """
    Unified SQP solver with:
    - Hessian mode selection (L-BFGS or Exact)
    - Pluggable QP backends
    
    Convergence criteria (practical SQP):
    1. KKT: ||∇L|| < tol_grad AND ||c|| < tol_constr
    2. Feasible + Small step: ||c|| < tol_constr AND ||d|| < tol_step
    """
    
    def __init__(
        self,
        obj_func: Callable,
        constr_func: Callable,
        J_pattern: sp.csc_matrix,
        n_vars: int,
        n_constrs: int,
        hessian_mode: str = "lbfgs",
        lbfgs_memory: int = 10,
        qp_solver: str = "kkt",
        qp_options: Optional[Dict] = None,
        log_level: LogLevel = LogLevel.ITERATIONS,
        tol_grad: float = 1e-6,      # For stationarity ||∇L||/s_d
        tol_constr: float = 1e-6,    # For feasibility ||c||_∞
        tol_compl: float = 1e-6,     # For complementarity ||z⊙(x-x_lb)||/s_c
        tol_step: float = 1e-10,     # For step size ||d||
        max_iter: int = 300,
        hessian_reg: float = 1e-8,
        kkt_perturb: float = 0.0,    # ε in ε-perturbed complementarity (≥0)
        x_lb: Optional[np.ndarray] = None,   # variable lower bounds (n_vars,)
        x_ub: Optional[np.ndarray] = None,   # variable upper bounds (n_vars,)
        line_search: str = "filter",         # "filter" (W-B + SOC) or "merit" (L1)
        soc: bool = True,                    # second-order correction (filter mode)
        restoration: bool = True,            # enable feasibility-restoration fallback
        watchdog: bool = False,              # Chamberlain-Powell-Lemarechal-Pedersen
        watchdog_lookahead: int = 5,         # # of consecutive force-taken steps
        lbfgs_restart: bool = True,          # SNOPT-style L-BFGS restart on stagnation
        lbfgs_restart_iters: int = 15,       # consecutive no-progress iters to trigger
        lbfgs_restart_keep: int = 0,         # # of recent (s,y) pairs to keep on restart
        multi_start: bool = False,           # random-kick when stalled at feasible point
        multi_start_kicks: int = 3,          # max # of random kicks
        multi_start_sigma: float = 0.1,      # perturbation magnitude (relative to ‖x‖)
        multi_start_stall_iters: int = 25,   # consecutive no-‖∇L‖-progress iters → kick
        multi_start_seed: int = 0,           # RNG seed for reproducibility
    ):
        # Problem functions
        self.obj_func = jax.jit(obj_func)
        self.grad_func = jax.jit(jax.grad(obj_func))
        self.constr_func = jax.jit(constr_func)
        
        # For exact Hessian
        self.hess_func = jax.jit(jax.hessian(obj_func))
        
        # Dimensions
        self.n_vars = n_vars
        self.n_constrs = n_constrs
        self.J_pattern = J_pattern
        
        # Algorithm settings
        self.hessian_mode = hessian_mode.lower()
        self.lbfgs_memory = lbfgs_memory
        self.hessian_reg = hessian_reg
        self.tol_grad = tol_grad
        self.tol_constr = tol_constr
        self.tol_compl = tol_compl
        self.tol_step = tol_step
        self.max_iter = max_iter
        self.kkt_perturb = float(kkt_perturb)

        # Variable bounds (None means ±inf). Only PDHCG backend honors them;
        # KKT path is equality-only and will warn if bounds are non-trivial.
        self.x_lb = (np.full(n_vars, -np.inf) if x_lb is None
                     else np.asarray(x_lb, dtype=np.float64))
        self.x_ub = (np.full(n_vars,  np.inf) if x_ub is None
                     else np.asarray(x_ub, dtype=np.float64))
        assert self.x_lb.shape == (n_vars,) and self.x_ub.shape == (n_vars,), \
            f"bound shape mismatch: x_lb={self.x_lb.shape}, x_ub={self.x_ub.shape}, n_vars={n_vars}"
        self._has_bounds = (np.any(np.isfinite(self.x_lb))
                            or np.any(np.isfinite(self.x_ub)))

        # Line-search method: Wächter-Biegler filter + SOC (default), or
        # the legacy L1 merit function with adaptive μ.
        ls_name = (line_search or "filter").lower()
        if ls_name not in ("filter", "merit"):
            raise ValueError(
                f"line_search must be 'filter' or 'merit', got {line_search!r}")
        self.line_search_method = ls_name
        if ls_name == "filter":
            self._filter_ls = FilterLineSearch(use_soc=bool(soc))
        else:
            self._filter_ls = None

        # Feasibility restoration kicks in only with filter mode (merit
        # mode doesn't have a 'failed' status to react to in the same way).
        self._restoration_enabled = bool(restoration) and ls_name == "filter"
        self._restoration = (
            FeasibilityRestoration() if self._restoration_enabled else None
        )

        # Watchdog (Chamberlain–Powell–Lemarechal–Pedersen 1982):
        # when filter rejects, take the rejected step anyway up to
        # `watchdog_lookahead` times in a row, hoping subsequent iterates
        # recover. If the algorithm finds an accepted step before exhausting
        # the budget, the counter resets. If not, fall through to
        # restoration (if enabled) or hard failure.
        self._watchdog_enabled = bool(watchdog) and ls_name == "filter"
        self._watchdog_lookahead = int(watchdog_lookahead)

        # SNOPT-inspired: when ‖∇L‖ doesn't improve for N consecutive iters,
        # the L-BFGS curvature pairs are stale (active set probably shifted).
        # Restart history (optionally keeping the most recent K pairs).
        self._lbfgs_restart_enabled = (
            bool(lbfgs_restart) and self.hessian_mode == "lbfgs"
        )
        self._lbfgs_restart_iters = int(lbfgs_restart_iters)
        self._lbfgs_restart_keep = max(0, int(lbfgs_restart_keep))

        # Multi-start: when stalled AND feasible enough, perturb x in place
        # to escape a local KKT. Always remember the best feasible point seen.
        self._multi_start_enabled = bool(multi_start) and ls_name == "filter"
        self._multi_start_kicks = int(multi_start_kicks)
        self._multi_start_sigma = float(multi_start_sigma)
        self._multi_start_stall_iters = int(multi_start_stall_iters)
        self._multi_start_rng = np.random.default_rng(int(multi_start_seed))
        
        # Validate hessian_mode
        if self.hessian_mode not in ("lbfgs", "exact"):
            raise ValueError(f"hessian_mode must be 'lbfgs' or 'exact', got {hessian_mode}")
        
        # Warn if exact Hessian for large problem
        if self.hessian_mode == "exact" and n_vars > 500:
            import warnings
            warnings.warn(f"Exact Hessian for n={n_vars} may be slow. Consider hessian_mode='lbfgs'.")
        
        # Logging
        self.logger = SQPLogger(log_level)
        
        # Sparse Jacobian
        self.jac_calc = SparseJacobianCalculator(J_pattern, n_constrs)
        
        # L-BFGS (for lbfgs mode)
        self.lbfgs = DampedLBFGS(n_vars, memory_size=lbfgs_memory)
        
        # QP Solver
        self.qp_solver_name = qp_solver.lower()
        self.qp_options = qp_options or {}
        self._init_qp_solver()

        if self._has_bounds and self.qp_solver_name in ("kkt", "direct"):
            import warnings
            warnings.warn(
                "Direct KKT backend does not support variable bounds. "
                "Bounds will be IGNORED — use qp_solver='pdhcg' or 'osqp' for bounded NLPs."
            )
    
    def _init_qp_solver(self):
        """Initialize QP solver."""
        # Import to register solvers
        try:
            from sqpax.qp_interface.pdhcg_solver import PDHCGSolver
        except ImportError:
            pass
        try:
            from sqpax.qp_interface.osqp_solver import OSQPSolver
        except ImportError:
            pass
        
        from sqpax.qp_interface.base import QPSolverRegistry
        
        try:
            self.qp_solver = QPSolverRegistry.create(
                self.qp_solver_name, **self.qp_options
            )
        except ValueError as e:
            available = QPSolverRegistry.list_solvers()
            raise ValueError(f"{e}. Available: {available}")
        except RuntimeError as e:
            print(f"Warning: {e}. Falling back to KKT.")
            self.qp_solver = DirectKKTSolver(**self.qp_options)
    
    def _compute_hessian(self, x: jnp.ndarray, lambda_: np.ndarray) -> np.ndarray:
        """
        Compute Hessian based on selected mode.
        
        For L-BFGS: returns dense approximation
        For Exact: computes ∇²L = ∇²f - Σ λ_i ∇²c_i
        """
        if self.hessian_mode == "lbfgs":
            # IMPORTANT: SQP's QP needs the DIRECT Hessian B ≈ ∇²L,
            # not its inverse. The two-loop recursion gives B⁻¹, so
            # use the compact direct form via get_dense_B().
            if self.lbfgs.state.memory_size == 0:
                # Initial B₀ = (1/γ) I; γ starts at 1.0 → identity.
                sigma = 1.0 / max(self.lbfgs.state.gamma, 1e-16)
                return sigma * np.eye(self.n_vars)
            return self.lbfgs.get_dense_B()
        
        else:  # exact
            # Compute ∇²f(x)
            H_obj = np.array(self.hess_func(x), dtype=np.float64)
            
            # Compute -Σ λ_i ∇²c_i(x)
            def lagrangian(x):
                return jnp.dot(self.constr_func(x), jnp.array(lambda_))
            
            H_constr = np.array(jax.hessian(lagrangian)(x), dtype=np.float64)
            # Plus-convention Lagrangian: L = f + λᵀc  ⇒  ∇²L = ∇²f + λᵀ∇²c.
            # This matches the multiplier sign returned by the QP backends.
            H_lag = H_obj + H_constr
            
            # Symmetrize and regularize
            H_lag = (H_lag + H_lag.T) / 2.0
            H_lag += self.hessian_reg * np.eye(self.n_vars)
            
            return H_lag
    
    def solve(self, x0: jnp.ndarray) -> SQPResult:
        """Solve the NLP."""
        t_start = time.time()
        self.logger.start()

        # Initialize
        x_k = np.array(jnp.asarray(x0).flatten(), dtype=np.float64)
        # Project onto bounds (only if any are finite)
        if self._has_bounds:
            x_k = np.minimum(np.maximum(x_k, self.x_lb), self.x_ub)
        lambda_k = np.zeros(self.n_constrs, dtype=np.float64)

        # Adaptive merit penalty (Powell rule: μ ≥ ||λ||_∞ + δ)
        self._merit_mu = 1.0

        # Reset L-BFGS if using it
        if self.hessian_mode == "lbfgs":
            self.lbfgs._reset()

        # Reset filter at start of each solve (seed with θ at x₀)
        if self.line_search_method == "filter":
            c_0 = np.array(self.constr_func(x_k), dtype=np.float64)
            self._filter_ls.reset(float(np.linalg.norm(c_0, 1)))

        # Watchdog state — counter of consecutive force-accepted steps
        self._watchdog_count = 0

        # Bound multipliers from the LAST QP solve, used by the KKT residual
        # at the *next* iteration. None for iter 0 → reconstructed from
        # active set inside compute_kkt_residual.
        self._last_z_L = None
        self._last_z_U = None

        # L-BFGS restart state
        self._best_grad_L_norm = float("inf")
        self._stagnation_count = 0
        self._n_lbfgs_restarts = 0

        # Best-point tracker: across all iters (and across all kicks),
        # remember the most-feasible-with-best-objective point seen.
        # Selection rule: prefer ‖c‖ ≤ tol_constr · 10 ("good feasibility")
        # and minimize obj within that class; otherwise minimize ‖c‖ + obj.
        self._best_x = None
        self._best_f = float("inf")
        self._best_c_norm = float("inf")
        self._best_grad_norm = float("inf")
        self._best_lambda = None

        # Multi-start state. INDEPENDENT counter from L-BFGS restart: this
        # one only resets on a REAL ‖∇L‖ improvement, so it survives across
        # multiple L-BFGS restarts that didn't actually break stall.
        self._kicks_used = 0
        self._kicks_log = []   # list of (iter, ||x_pre||, ||delta||)
        self._ms_best_grad = float("inf")
        self._ms_stall_count = 0

        history = {
            'obj': [], 'grad_norm': [], 'constr_norm': [], 'compl_norm': [],
            'step_norm': [], 'step_size': [], 'qp_time': [],
            'merit_mu': [], 'ls_type': [], 'soc_used': [],
        }
        
        self.logger.header()
        
        for k in range(self.max_iter):
            # Evaluate functions
            f_k = float(self.obj_func(x_k))
            g_k = np.array(self.grad_func(x_k), dtype=np.float64)
            c_k = np.array(self.constr_func(x_k), dtype=np.float64)
            
            # Compute Jacobian
            J_k = self.jac_calc.compute(self.constr_func, jnp.array(x_k))
            J_dense = J_k.toarray()
            
            # Compute full KKT residual triple (stationarity / primal / compl)
            # with Ipopt-style s_d, s_c scaling. Bound multipliers are pulled
            # from the LAST QP solution if available (set after the QP solve
            # below); for iter 0 we reconstruct from active set.
            kkt = compute_kkt_residual(
                x=x_k, g=g_k, J_T_lambda=J_dense.T @ lambda_k,
                lambda_eq=lambda_k,
                z_L=getattr(self, '_last_z_L', None),
                z_U=getattr(self, '_last_z_U', None),
                c=c_k,
                x_lb=self.x_lb if self._has_bounds else None,
                x_ub=self.x_ub if self._has_bounds else None,
                perturb=self.kkt_perturb,
            )
            grad_L_norm = kkt.r_stat            # scaled stationarity
            constr_norm = kkt.r_prim
            compl_norm = kkt.r_compl

            # ---- Update best-feasible-so-far tracker ----
            feas_band = max(self.tol_constr * 10.0, 1e-6)
            if _is_better_global(constr_norm, f_k, self._best_c_norm,
                                 self._best_f, feas_band):
                self._best_x = x_k.copy()
                self._best_f = f_k
                self._best_c_norm = constr_norm
                self._best_grad_norm = grad_L_norm
                self._best_lambda = lambda_k.copy()

            # ---- Multi-start kick (P1f) ----
            # Trigger: L-BFGS restart fired ≥ N times since last kick AND we
            # are feasible (so we likely already found A local KKT, just maybe
            # not THE best one). Using restart count as the stall signal is
            # more robust than ‖∇L‖ tracking because grad_L_norm can oscillate.
            #
            # Threshold: multi_start_stall_iters is reinterpreted as
            # "number of L-BFGS restarts to tolerate before kicking" — divide
            # by lbfgs_restart_iters to get an equivalent "iters of stall".
            ms_restart_trigger = max(
                2,
                self._multi_start_stall_iters // max(self._lbfgs_restart_iters, 1)
            )
            if (self._multi_start_enabled
                    and self._kicks_used < self._multi_start_kicks
                    and (self._n_lbfgs_restarts - getattr(self, "_n_restarts_at_last_kick", 0))
                        >= ms_restart_trigger
                    and constr_norm < feas_band):
                x_norm = float(np.linalg.norm(x_k))
                scale = self._multi_start_sigma * max(x_norm, 1.0)
                delta = self._multi_start_rng.normal(
                    0.0, scale, size=self.n_vars).astype(np.float64)
                x_k = x_k + delta
                if self._has_bounds:
                    x_k = np.minimum(np.maximum(x_k, self.x_lb), self.x_ub)
                # Reset L-BFGS history (old curvature is meaningless after jump)
                if self.hessian_mode == "lbfgs":
                    self.lbfgs._reset()
                # Reset filter (we're hopping basins; old (θ, φ) entries
                # would forbid revisiting useful territory)
                if self.line_search_method == "filter":
                    c_kick = np.array(self.constr_func(x_k), dtype=np.float64)
                    self._filter_ls.reset(float(np.linalg.norm(c_kick, 1)))
                # Reset stagnation counters.
                self._stagnation_count = 0
                self._best_grad_L_norm = float("inf")
                self._ms_stall_count = 0
                self._ms_best_grad = float("inf")
                self._n_restarts_at_last_kick = self._n_lbfgs_restarts
                self._kicks_used += 1
                self._kicks_log.append((k, x_norm, float(np.linalg.norm(delta))))
                # Force re-evaluation at the perturbed point: short-circuit
                # this iter and let the next iter pick up fresh f/g/c/J.
                continue

            # ---- L-BFGS stagnation watchdog ----
            # If ‖∇L‖ hasn't improved in `lbfgs_restart_iters` consecutive
            # iterations, the curvature pairs in memory are likely stale
            # (e.g. active set shifted). Restart history; keep the most
            # recent K pairs (configurable) so we don't go back to identity.
            if self._lbfgs_restart_enabled and k > 0:
                if grad_L_norm < self._best_grad_L_norm * (1.0 - 1e-3):
                    # Real improvement (>0.1% drop): reset counters
                    self._best_grad_L_norm = grad_L_norm
                    self._stagnation_count = 0
                else:
                    self._stagnation_count += 1
                if self._stagnation_count >= self._lbfgs_restart_iters:
                    # Restart L-BFGS, optionally keep K most recent pairs.
                    keep = self._lbfgs_restart_keep
                    if keep > 0 and self.lbfgs.state.memory_size > 0:
                        kept_s = list(self.lbfgs.state.s_history[-keep:])
                        kept_y = list(self.lbfgs.state.y_history[-keep:])
                        kept_rho = list(self.lbfgs.state.rho_history[-keep:])
                        kept_gamma = self.lbfgs.state.gamma
                        self.lbfgs._reset()
                        self.lbfgs.state.s_history = kept_s
                        self.lbfgs.state.y_history = kept_y
                        self.lbfgs.state.rho_history = kept_rho
                        self.lbfgs.state.gamma = kept_gamma
                    else:
                        self.lbfgs._reset()
                    self._n_lbfgs_restarts += 1
                    self._stagnation_count = 0
                    self._best_grad_L_norm = grad_L_norm

            # Convergence check: full KKT triple (stationarity + feasibility
            # + complementarity), each scaled by Wächter–Biegler s_d/s_c.
            is_feasible = constr_norm < self.tol_constr
            compl_ok = compl_norm < self.tol_compl

            # Check KKT convergence: ALL three residuals small.
            kkt_satisfied = (
                grad_L_norm < self.tol_grad
                and is_feasible
                and compl_ok
            )
            
            # Check if feasible with small step (from previous iteration)
            if k > 0:
                prev_step_norm = history['step_norm'][-1]
                small_step = prev_step_norm < self.tol_step
            else:
                small_step = False
            
            if kkt_satisfied:
                elapsed = time.time() - t_start
                self.logger.summary(True, "KKT satisfied", k, f_k)
                return SQPResult(
                    x=x_k, lambda_eq=lambda_k, success=True,
                    message="KKT conditions satisfied", n_iter=k,
                    obj_val=f_k, grad_norm=grad_L_norm,
                    constr_norm=constr_norm, solve_time=elapsed,
                    history=history
                )
            
            # "Feasible + small step" is *stalled*, NOT converged unless the
            # Lagrangian gradient is also small. Reporting it as success
            # masks Maratos-style line-search failures and bad μ choices.
            if is_feasible and small_step and not (grad_L_norm < self.tol_grad):
                elapsed = time.time() - t_start
                self.logger.summary(False, "Stalled: feasible but ||∇L|| large", k, f_k)
                return SQPResult(
                    x=x_k, lambda_eq=lambda_k, success=False,
                    message=f"Stalled (||∇L||={grad_L_norm:.2e} > tol_grad)",
                    n_iter=k, obj_val=f_k, grad_norm=grad_L_norm,
                    constr_norm=constr_norm, solve_time=elapsed,
                    history=history
                )
            
            # Form QP subproblem
            t_qp_start = time.time()

            # Translate variable bounds to step bounds:
            #   x_lb ≤ x_k + d ≤ x_ub  ⇒  x_lb - x_k ≤ d ≤ x_ub - x_k
            d_lb = self.x_lb - x_k if self._has_bounds else None
            d_ub = self.x_ub - x_k if self._has_bounds else None

            # Build the Hessian representation:
            # - L-BFGS + PDHCG: pure compact form (σI, R, D), no n×n materialization
            # - L-BFGS + KKT/OSQP: build dense B for the dense backend (n^2 memory)
            # - Exact mode: dense H from autodiff
            H = None
            H_sparse = None
            H_low_rank = None
            H_low_rank_middle = None
            backend_needs_dense = self.qp_solver_name in ("kkt", "direct", "osqp")

            if self.hessian_mode == "lbfgs":
                sigma, R_compact, D_compact = self.lbfgs.get_compact_form()
                # σI part — used by both PDHCG (as Q) and as the diagonal
                # for the dense fallback.
                H_sparse = sigma * sp.eye(self.n_vars, format="csc")
                if R_compact is not None:
                    H_low_rank = R_compact            # (2m, n)
                    H_low_rank_middle = D_compact      # (2m, 2m)
                if backend_needs_dense:
                    # Materialize σI + RᵀDR explicitly for KKT/OSQP backends.
                    # WARNING: O(n²) memory; skip when running PDHCG-only at large n.
                    H = self.lbfgs.get_dense_B()
                    H_sparse = sp.csc_matrix(H)   # overwrites σI form
            else:
                # Exact mode: full dense Hessian + sparse view.
                H = self._compute_hessian(jnp.array(x_k), lambda_k)
                H_sparse = sp.csc_matrix(H)

            qp = QPProblem(
                H=H,
                H_sparse=H_sparse,
                H_low_rank=H_low_rank,
                g=g_k,
                A=J_k if sp.issparse(J_k) else sp.csc_matrix(J_k),
                c=c_k,
                d_lb=d_lb,
                d_ub=d_ub,
                H_low_rank_middle=H_low_rank_middle,
            )
            
            # Solve QP
            qp_sol = self.qp_solver.solve(qp)
            
            t_qp = time.time() - t_qp_start
            
            d_k = qp_sol.d
            lambda_qp = qp_sol.lambda_eq
            # Store bound multipliers from this QP for next iter's KKT residual.
            # If backend didn't populate them (PDHCG / dense KKT), leave as
            # None — compute_kkt_residual will reconstruct from active set.
            self._last_z_L = getattr(qp_sol, 'z_L', None)
            self._last_z_U = getattr(qp_sol, 'z_U', None)
            step_norm = np.linalg.norm(d_k)
            
            # Zero QP step + feasible: re-evaluate FULL KKT with the FRESH
            # multipliers (lambda_qp, z_L/z_U from this QP) — bound-multiplier
            # aware. Otherwise active-bound points always look "stalled".
            if step_norm < self.tol_step and is_feasible:
                elapsed = time.time() - t_start
                fresh_z_L = getattr(qp_sol, 'z_L', None)
                fresh_z_U = getattr(qp_sol, 'z_U', None)
                kkt_fresh = compute_kkt_residual(
                    x=x_k, g=g_k, J_T_lambda=J_dense.T @ lambda_qp,
                    lambda_eq=lambda_qp,
                    z_L=fresh_z_L, z_U=fresh_z_U,
                    c=c_k,
                    x_lb=self.x_lb if self._has_bounds else None,
                    x_ub=self.x_ub if self._has_bounds else None,
                    perturb=self.kkt_perturb,
                )
                grad_L_fresh_norm = kkt_fresh.r_stat
                if (grad_L_fresh_norm < self.tol_grad
                        and kkt_fresh.r_compl < self.tol_compl):
                    self.logger.summary(True, "Zero QP step, KKT satisfied", k, f_k)
                    return SQPResult(
                        x=x_k, lambda_eq=lambda_qp, success=True,
                        message="Converged (zero QP step, KKT)", n_iter=k,
                        obj_val=f_k, grad_norm=grad_L_fresh_norm,
                        constr_norm=constr_norm, solve_time=elapsed,
                        history=history
                    )
                else:
                    self.logger.summary(False, "Zero QP step but ||∇L|| large", k, f_k)
                    return SQPResult(
                        x=x_k, lambda_eq=lambda_qp, success=False,
                        message=(f"Stalled (zero step, ||∇L||={grad_L_fresh_norm:.2e},"
                                 f" compl={kkt_fresh.r_compl:.2e})"),
                        n_iter=k, obj_val=f_k, grad_norm=grad_L_fresh_norm,
                        constr_norm=constr_norm, solve_time=elapsed,
                        history=history
                    )

            # Adapt merit penalty: μ ≥ ||λ||_∞ + δ ensures Newton
            # direction is descent for φ = f + μ||c||² (used only by merit mode).
            lambda_inf = float(np.max(np.abs(lambda_qp))) if len(lambda_qp) else 0.0
            self._merit_mu = max(self._merit_mu, lambda_inf + 1.0)

            # ---- Line search ----------------------------------------------
            if self.line_search_method == "filter":
                ls_res = self._filter_ls.search(
                    x_k=x_k, d_k=d_k, f_k=f_k, c_k=c_k, g_k=g_k, J_k=J_k,
                    eval_obj=lambda x: float(self.obj_func(x)),
                    eval_cstr=lambda x: np.asarray(
                        self.constr_func(x), dtype=np.float64),
                )
                alpha = ls_res.alpha
                x_next = ls_res.x_new
                ls_type = ('f' if ls_res.was_f_type else 'h')
                soc_flag = ls_res.soc_used
                if ls_res.status == 'failed':
                    handled_by_fallback = False
                    msg_tail = ""

                    # Watchdog: force-take the rejected step (up to lookahead
                    # times) hoping the next few iters re-enter filter-acceptable
                    # territory.
                    if (self._watchdog_enabled
                            and self._watchdog_count < self._watchdog_lookahead):
                        self._watchdog_count += 1
                        x_next = x_k + d_k
                        alpha = 1.0
                        ls_type = 'w'
                        soc_flag = False
                        handled_by_fallback = True
                        # fall through to step-acceptance section below
                    elif self._restoration_enabled:
                        rest = self._restoration.restore(
                            x_k=x_k,
                            eval_cstr=lambda x: np.asarray(
                                self.constr_func(x), dtype=np.float64),
                            eval_jac=lambda x: self.jac_calc.compute(
                                self.constr_func, jnp.array(x)),
                            x_lb=self.x_lb if self._has_bounds else None,
                            x_ub=self.x_ub if self._has_bounds else None,
                            current_theta=float(np.linalg.norm(c_k, 1)),
                        )
                        if rest.success:
                            # Add current point to filter to prevent recurrence,
                            # then accept restored x.
                            self._filter_ls.filter.add(
                                float(np.linalg.norm(c_k, 1)), float(f_k))
                            x_next = rest.x_new
                            alpha = 0.0   # not really a 'step'; force fresh start
                            ls_type = 'R'
                            soc_flag = False
                            # Reset L-BFGS history (Hessian curvature near old
                            # iterate is irrelevant after restoration jump)
                            if self.hessian_mode == "lbfgs":
                                self.lbfgs._reset()
                            # Log + continue outer loop with restored x
                            history['obj'].append(f_k)
                            history['grad_norm'].append(grad_L_norm)
                            history['constr_norm'].append(constr_norm)
                            history['step_norm'].append(
                                float(np.linalg.norm(x_next - x_k)))
                            history['step_size'].append(alpha)
                            history['qp_time'].append(t_qp)
                            history['merit_mu'].append(self._merit_mu)
                            history['ls_type'].append(ls_type)
                            history['soc_used'].append(soc_flag)
                            self.logger.iteration(
                                k, f_k, grad_L_norm, constr_norm,
                                float(np.linalg.norm(x_next - x_k)),
                                alpha, t_qp,
                                f"REST({rest.n_inner})",
                            )
                            x_k = x_next
                            lambda_k = lambda_qp   # keep last QP multiplier
                            self._watchdog_count = 0  # restoration cleared the failure
                            continue
                        # Restoration also failed → real giveup
                        msg_tail = f" + restoration failed ({rest.message})"
                    # If neither watchdog nor restoration handled it, real giveup
                    if not handled_by_fallback:
                        elapsed = time.time() - t_start
                        self.logger.summary(
                            False, "Line search failed (filter)" + msg_tail, k, f_k)
                        return SQPResult(
                            x=x_k, lambda_eq=lambda_qp, success=False,
                            message="Filter line search rejected all trials" + msg_tail,
                            n_iter=k, obj_val=f_k, grad_norm=grad_L_norm,
                            constr_norm=constr_norm, solve_time=elapsed,
                            history=history
                        )
                else:
                    # Line search succeeded: reset watchdog counter
                    self._watchdog_count = 0
            else:
                alpha = self._line_search(x_k, d_k, f_k, c_k, g_k, J_dense)
                x_next = x_k + alpha * d_k
                ls_type = 'm'
                soc_flag = False
            
            # Update L-BFGS (only for lbfgs mode)
            if self.hessian_mode == "lbfgs":
                g_next = np.array(self.grad_func(x_next), dtype=np.float64)
                J_next = self.jac_calc.compute(self.constr_func, jnp.array(x_next)).toarray()
                
                grad_L_next = g_next + J_next.T @ lambda_qp
                grad_L_curr = g_k + J_dense.T @ lambda_qp
                
                s_k = x_next - x_k
                y_k = grad_L_next - grad_L_curr
                
                if k == 0:
                    ys = np.dot(y_k, s_k)
                    if ys > 1e-10:
                        self.lbfgs.state.gamma = ys / (np.dot(y_k, y_k) + 1e-16)
                
                self.lbfgs.update(s_k, y_k)
            
            # Log
            history['obj'].append(f_k)
            history['grad_norm'].append(grad_L_norm)
            history['constr_norm'].append(constr_norm)
            history['compl_norm'].append(compl_norm)
            history['step_norm'].append(step_norm * alpha)  # Record actual step taken
            history['step_size'].append(alpha)
            history['qp_time'].append(t_qp)
            history['merit_mu'].append(self._merit_mu)
            history['ls_type'].append(ls_type)
            history['soc_used'].append(soc_flag)
            
            status = f"{self.hessian_mode[:4]}-{self.qp_solver_name[:4]}"
            self.logger.iteration(
                k, f_k, grad_L_norm, constr_norm,
                step_norm * alpha, alpha, t_qp, status
            )
            
            x_k = x_next
            lambda_k = lambda_qp
        
        # Max iterations: return the best-feasible point seen, not just the
        # last iterate. This matters when multi-start kicks moved us across
        # basins — the final basin isn't necessarily best.
        elapsed = time.time() - t_start
        if (self._best_x is not None
                and _is_better_global(
                    self._best_c_norm, self._best_f,
                    constr_norm, float(self.obj_func(x_k)),
                    max(self.tol_constr * 10.0, 1e-6))):
            x_ret = self._best_x
            lam_ret = self._best_lambda
            f_ret = self._best_f
            c_ret = self._best_c_norm
        else:
            x_ret = x_k
            lam_ret = lambda_k
            f_ret = float(self.obj_func(x_k))
            c_ret = constr_norm

        # Recompute KKT residual at the returned point with FRESH g, J, c,
        # and the most up-to-date bound multipliers. The historical
        # `grad_L_norm` is from iter k's START (stale lambda from iter k-1's
        # QP); a clean recompute gives the user a defensible final number,
        # which can also tip the result to "actually converged" when we just
        # ran out of iters but landed at a near-KKT point.
        try:
            g_ret = np.asarray(self.grad_func(jnp.asarray(x_ret)), dtype=np.float64)
            J_ret = self.jac_calc.compute(self.constr_func, jnp.array(x_ret))
            c_ret_eval = np.asarray(self.constr_func(jnp.asarray(x_ret)),
                                    dtype=np.float64)
            JT_lam = (J_ret.T @ lam_ret) if sp.issparse(J_ret) else (J_ret.T @ lam_ret)
            JT_lam = np.asarray(JT_lam).flatten()
            # Force post-hoc reconstruction of bound multipliers at x_ret —
            # the stored z_L/z_U are from the last QP, which may not be
            # consistent with x_ret (e.g., when we rolled back to best_x).
            kkt_final = compute_kkt_residual(
                x=x_ret, g=g_ret, J_T_lambda=JT_lam, lambda_eq=lam_ret,
                z_L=None, z_U=None, c=c_ret_eval,
                x_lb=self.x_lb if self._has_bounds else None,
                x_ub=self.x_ub if self._has_bounds else None,
                perturb=self.kkt_perturb,
            )
            grad_ret = kkt_final.r_stat
            c_ret = kkt_final.r_prim
            # Promote to success if final KKT residual actually passes tol.
            if (grad_ret < self.tol_grad
                    and c_ret < self.tol_constr
                    and kkt_final.r_compl < self.tol_compl):
                msg = (f"Max iterations ({self.max_iter}) "
                       f"but final point passes KKT tols")
                return SQPResult(
                    x=x_ret, lambda_eq=lam_ret, success=True,
                    message=msg, n_iter=self.max_iter, obj_val=f_ret,
                    grad_norm=grad_ret, constr_norm=c_ret,
                    solve_time=elapsed, history=history,
                )
        except Exception:
            grad_ret = grad_L_norm    # fallback to last iter's stale value

        msg = f"Max iterations ({self.max_iter})"
        if self._kicks_used > 0:
            msg += f"; best across {self._kicks_used} kick(s)"
        return SQPResult(
            x=x_ret, lambda_eq=lam_ret, success=False,
            message=msg, n_iter=self.max_iter, obj_val=f_ret,
            grad_norm=grad_ret, constr_norm=c_ret,
            solve_time=elapsed, history=history,
        )
    
    def _line_search(
        self, x: np.ndarray, d: np.ndarray, f: float,
        c: np.ndarray, g: np.ndarray, J: np.ndarray
    ) -> float:
        """Backtracking line search on L1 merit φ = f + μ ||c||_1.

        Uses adaptive μ stored in self._merit_mu (set by caller from QP
        multipliers). Directional derivative is exact for the L1 form:
            φ'(x; d) ≈ g·d - μ ||c||_1   (when Jd ≈ -c from the QP)
        We compute the explicit predicted decrease so inexact QP solutions
        (PDHCG @ 1e-6 tol) don't poison the Armijo test.
        """
        mu = float(self._merit_mu)
        c1 = 1e-4
        alpha = 1.0

        phi_0 = f + mu * float(np.sum(np.abs(c)))
        # Predicted change in ||c||_1 along d: with QP solution Jd ≈ -c,
        # ||c + Jd||_1 ≈ 0, so the linearized decrease in ||c||_1 is ||c||_1.
        # Full directional derivative of φ:
        gd = float(g @ d)
        c1_norm = float(np.sum(np.abs(c)))
        dphi_0 = gd - mu * c1_norm     # linearized; negative if d is descent

        for _ in range(30):
            x_trial = x + alpha * d
            f_trial = float(self.obj_func(x_trial))
            c_trial = np.array(self.constr_func(x_trial))
            phi_trial = f_trial + mu * float(np.sum(np.abs(c_trial)))

            if phi_trial <= phi_0 + c1 * alpha * dphi_0:
                return alpha

            alpha *= 0.5
            if alpha < 1e-12:
                return alpha   # let outer loop see the tiny step

        return alpha
