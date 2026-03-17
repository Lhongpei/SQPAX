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
from sqpax.qp_interface.base import QPProblem, QPSolution
from sqpax.qp_interface.direct_kkt_solver import DirectKKTSolver
from sqpax.utils.logger import SQPLogger, LogLevel

jax.config.update("jax_enable_x64", True)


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
        tol_grad: float = 1e-6,      # For stationarity ||∇L||
        tol_constr: float = 1e-6,    # For feasibility ||c||
        tol_step: float = 1e-10,     # For step size ||d||
        max_iter: int = 300,
        hessian_reg: float = 1e-8,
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
        self.tol_step = tol_step
        self.max_iter = max_iter
        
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
    
    def _init_qp_solver(self):
        """Initialize QP solver."""
        # Import to register solvers
        try:
            from sqpax.qp_interface.pdhcg_solver import PDHCGSolver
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
            if self.lbfgs.state.memory_size == 0:
                return np.eye(self.n_vars)
            return self.lbfgs.get_dense_H()
        
        else:  # exact
            # Compute ∇²f(x)
            H_obj = np.array(self.hess_func(x), dtype=np.float64)
            
            # Compute -Σ λ_i ∇²c_i(x)
            def lagrangian(x):
                return jnp.dot(self.constr_func(x), jnp.array(lambda_))
            
            H_constr = np.array(jax.hessian(lagrangian)(x), dtype=np.float64)
            H_lag = H_obj - H_constr
            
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
        lambda_k = np.zeros(self.n_constrs, dtype=np.float64)
        
        # Reset L-BFGS if using it
        if self.hessian_mode == "lbfgs":
            self.lbfgs._reset()
        
        history = {
            'obj': [], 'grad_norm': [], 'constr_norm': [],
            'step_norm': [], 'step_size': [], 'qp_time': [],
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
            
            # Compute metrics
            grad_L = g_k - J_dense.T @ lambda_k
            grad_L_norm = np.linalg.norm(grad_L, np.inf)
            constr_norm = np.linalg.norm(c_k, np.inf)
            
            # Convergence check (practical SQP criteria):
            # Option 1: KKT satisfied (stationarity + feasibility)
            # Option 2: Feasible and small step (||d|| < tol_step)
            is_feasible = constr_norm < self.tol_constr
            
            # Check KKT convergence
            kkt_satisfied = (grad_L_norm < self.tol_grad) and is_feasible
            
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
            
            if is_feasible and small_step:
                elapsed = time.time() - t_start
                self.logger.summary(True, "Feasible, small step", k, f_k)
                return SQPResult(
                    x=x_k, lambda_eq=lambda_k, success=True,
                    message="Converged (feasible, small step)", n_iter=k,
                    obj_val=f_k, grad_norm=grad_L_norm,
                    constr_norm=constr_norm, solve_time=elapsed,
                    history=history
                )
            
            # Form QP subproblem
            t_qp_start = time.time()
            
            # Compute Hessian
            H = self._compute_hessian(jnp.array(x_k), lambda_k)
            
            # Create QP problem
            qp = QPProblem(
                H=H,
                H_sparse=None,
                H_low_rank=None,
                g=g_k,
                A=J_k if sp.issparse(J_k) else sp.csc_matrix(J_k),
                c=c_k,
                d_lb=None,
                d_ub=None
            )
            
            # Solve QP
            qp_sol = self.qp_solver.solve(qp)
            
            t_qp = time.time() - t_qp_start
            
            d_k = qp_sol.d
            lambda_qp = qp_sol.lambda_eq
            step_norm = np.linalg.norm(d_k)
            
            # Check if QP suggests we're at solution (d ≈ 0 and feasible)
            if step_norm < self.tol_step and is_feasible:
                elapsed = time.time() - t_start
                self.logger.summary(True, "Zero QP step, feasible", k, f_k)
                return SQPResult(
                    x=x_k, lambda_eq=lambda_k, success=True,
                    message="Converged (zero QP step)", n_iter=k,
                    obj_val=f_k, grad_norm=grad_L_norm,
                    constr_norm=constr_norm, solve_time=elapsed,
                    history=history
                )
            
            # Line search
            alpha = self._line_search(x_k, d_k, f_k, c_k, g_k, J_dense)
            
            # Take step
            x_next = x_k + alpha * d_k
            
            # Update L-BFGS (only for lbfgs mode)
            if self.hessian_mode == "lbfgs":
                g_next = np.array(self.grad_func(x_next), dtype=np.float64)
                J_next = self.jac_calc.compute(self.constr_func, jnp.array(x_next)).toarray()
                
                grad_L_next = g_next - J_next.T @ lambda_qp
                grad_L_curr = g_k - J_dense.T @ lambda_qp
                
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
            history['step_norm'].append(step_norm * alpha)  # Record actual step taken
            history['step_size'].append(alpha)
            history['qp_time'].append(t_qp)
            
            status = f"{self.hessian_mode[:4]}-{self.qp_solver_name[:4]}"
            self.logger.iteration(
                k, f_k, grad_L_norm, constr_norm,
                step_norm * alpha, alpha, t_qp, status
            )
            
            x_k = x_next
            lambda_k = lambda_qp
        
        # Max iterations
        elapsed = time.time() - t_start
        return SQPResult(
            x=x_k, lambda_eq=lambda_k, success=False,
            message=f"Max iterations ({self.max_iter})",
            n_iter=self.max_iter, obj_val=float(self.obj_func(x_k)),
            grad_norm=grad_L_norm, constr_norm=constr_norm,
            solve_time=elapsed, history=history
        )
    
    def _line_search(
        self, x: np.ndarray, d: np.ndarray, f: float,
        c: np.ndarray, g: np.ndarray, J: np.ndarray
    ) -> float:
        """Simple merit function line search."""
        alpha = 1.0
        c1 = 1e-4
        mu = 100.0
        
        phi_0 = f + mu * np.dot(c, c)
        dphi_0 = g @ d - 2 * mu * np.dot(c, c)
        
        for _ in range(20):
            x_trial = x + alpha * d
            f_trial = float(self.obj_func(x_trial))
            c_trial = np.array(self.constr_func(x_trial))
            
            phi_trial = f_trial + mu * np.dot(c_trial, c_trial)
            
            if phi_trial <= phi_0 + c1 * alpha * dphi_0:
                return alpha
            
            alpha *= 0.5
            if alpha < 1e-16:
                return 0.0
        
        return alpha
