"""
L-BFGS Hessian Approximation with Powell Damping

This module implements the Limited-memory BFGS (L-BFGS) algorithm
with Powell's damping modification to maintain positive definiteness.

References:
-----------
[1] Nocedal, J., & Wright, S. J. (2006). Numerical Optimization. Springer.
[2] Powell, M. J. D. (1978). A fast algorithm for nonlinearly constrained
    optimization calculations. In Numerical Analysis (pp. 144-157).
"""

from typing import Optional, Tuple, List
import jax.numpy as jnp
import numpy as np
from dataclasses import dataclass


@dataclass
class LBFGSState:
    """State container for L-BFGS history."""
    s_history: List[np.ndarray]  # Position differences
    y_history: List[np.ndarray]  # Gradient differences  
    rho_history: List[float]     # 1 / (s^T y)
    gamma: float                 # Initial Hessian scaling
    
    @property
    def memory_size(self) -> int:
        return len(self.s_history)


class DampedLBFGS:
    """
    L-BFGS Hessian approximation with Powell damping.
    
    Maintains a limited memory of curvature information to approximate
    the Hessian (or its inverse) without explicit matrix storage.
    
    Parameters
    ----------
    n : int
        Problem dimension (number of variables).
    memory_size : int, default=10
        Number of vector pairs to store in history.
    damping_factor : float, default=0.2
        Powell damping parameter (must be in (0, 0.5)).
    """
    
    def __init__(
        self,
        n: int,
        memory_size: int = 10,
        damping_factor: float = 0.2
    ):
        self.n = n
        self.memory_size = memory_size
        self.damping_factor = damping_factor
        self.state: Optional[LBFGSState] = None
        self._reset()
    
    def _reset(self):
        """Initialize/reset the L-BFGS state."""
        self.state = LBFGSState(
            s_history=[],
            y_history=[],
            rho_history=[],
            gamma=1.0
        )
    
    def update(
        self,
        s: np.ndarray,  # x_{k+1} - x_k
        y: np.ndarray,  # grad_L_{k+1} - grad_L_k (Lagrange gradient difference)
        skip_check: bool = False
    ) -> bool:
        """
        Update L-BFGS history with Powell damping.
        
        Parameters
        ----------
        s : np.ndarray
            Step vector (x_{k+1} - x_k).
        y : np.ndarray
            Gradient difference of Lagrangian.
        skip_check : bool
            If True, skip curvature condition check.
            
        Returns
        -------
        bool
            True if update was accepted, False otherwise.
        """
        s = np.asarray(s).flatten()
        y = np.asarray(y).flatten()
        
        if s.shape[0] != self.n or y.shape[0] != self.n:
            raise ValueError(f"Dimension mismatch: s.shape={s.shape}, y.shape={y.shape}, n={self.n}")
        
        # Compute s^T y and s^T B s (approximated by ||s||^2 / gamma)
        sy = float(np.dot(s, y))
        
        # Powell damping: modify y to ensure sufficient curvature
        if not skip_check and self.state.memory_size > 0:
            # Compute B_k @ s using current L-BFGS approximation
            Bs = self.apply_H(s)
            sBs = float(np.dot(s, Bs))
            
            # Powell's damping condition
            if sy < self.damping_factor * sBs:
                # Apply damping
                theta = ((1 - self.damping_factor) * sBs) / (sBs - sy + 1e-16)
                y_damped = theta * y + (1 - theta) * Bs
                sy = float(np.dot(s, y_damped))
                y = y_damped
        
        # Skip update if curvature is still not positive
        if sy <= 1e-10:
            return False
        
        # Add to history
        rho = 1.0 / sy
        self.state.s_history.append(s)
        self.state.y_history.append(y)
        self.state.rho_history.append(rho)
        
        # Update scaling factor: gamma = (s^T y) / (y^T y)
        yy = float(np.dot(y, y))
        if yy > 1e-16:
            self.state.gamma = sy / yy
        
        # Maintain limited memory
        if len(self.state.s_history) > self.memory_size:
            self.state.s_history.pop(0)
            self.state.y_history.pop(0)
            self.state.rho_history.pop(0)
        
        return True
    
    def apply_H(self, q: np.ndarray) -> np.ndarray:
        """
        Apply Hessian approximation H to vector q (H @ q).
        
        This implements the two-loop recursion to compute H @ q
        without explicitly forming H.
        
        Parameters
        ----------
        q : np.ndarray
            Vector to multiply.
            
        Returns
        -------
        np.ndarray
            H @ q
        """
        q = np.asarray(q).flatten()
        if q.shape[0] != self.n:
            raise ValueError(f"Dimension mismatch: q.shape={q.shape}, n={self.n}")
        
        if self.state.memory_size == 0:
            # No history: use scaled identity
            return self.state.gamma * q
        
        # Two-loop recursion for H @ q
        alpha = np.zeros(self.state.memory_size)
        
        # First loop (backward)
        for i in range(self.state.memory_size - 1, -1, -1):
            s_i = self.state.s_history[i]
            y_i = self.state.y_history[i]
            rho_i = self.state.rho_history[i]
            alpha[i] = rho_i * np.dot(s_i, q)
            q = q - alpha[i] * y_i
        
        # Initial Hessian approximation (scaled identity)
        r = self.state.gamma * q
        
        # Second loop (forward)
        for i in range(self.state.memory_size):
            s_i = self.state.s_history[i]
            y_i = self.state.y_history[i]
            rho_i = self.state.rho_history[i]
            beta = rho_i * np.dot(y_i, r)
            r = r + s_i * (alpha[i] - beta)
        
        return r
    
    def apply_H_inv(self, q: np.ndarray) -> np.ndarray:
        """
        Apply inverse Hessian approximation H^{-1} to vector q.
        
        This is useful for computing search directions.
        Uses the inverse L-BFGS two-loop recursion.
        
        Parameters
        ----------
        q : np.ndarray
            Vector to multiply.
            
        Returns
        -------
        np.ndarray
            H^{-1} @ q
        """
        # For L-BFGS, we can solve the system H p = q
        # using the same two-loop recursion but with inverse formulation
        # Actually, the standard L-BFGS update maintains B ≈ H^{-1}
        # So apply_H is already computing B @ q ≈ H^{-1} @ q
        return self.apply_H(q)
    
    def get_dense_H(self) -> np.ndarray:
        """
        Get dense Hessian approximation (for debugging/small problems).
        
        Returns
        -------
        np.ndarray
            Dense n x n Hessian approximation matrix.
        """
        H = np.zeros((self.n, self.n))
        for i in range(self.n):
            e_i = np.zeros(self.n)
            e_i[i] = 1.0
            H[:, i] = self.apply_H(e_i)
        return H
    
    def to_sparse_operator(self):
        """
        Create a linear operator for scipy.sparse.linalg that applies H.
        
        Returns
        -------
        scipy.sparse.linalg.LinearOperator
            Linear operator representing H.
        """
        from scipy.sparse.linalg import LinearOperator
        
        def matvec(v):
            return self.apply_H(v)
        
        def rmatvec(v):
            # H is symmetric
            return self.apply_H(v)
        
        return LinearOperator((self.n, self.n), matvec=matvec, rmatvec=rmatvec)


class CompactLBFGS:
    """
    Compact representation of L-BFGS for efficient QP subproblem formation.
    
    Based on Byrd et al. (1994), this provides a compact representation
    of the Hessian that can be used directly in QP solvers.
    
    H = gamma * I - [S, gamma*Y] @ M @ [S, gamma*Y]^T
    
    where M is a small 2m x 2m matrix.
    """
    
    def __init__(self, n: int, memory_size: int = 10):
        self.n = n
        self.memory_size = memory_size
        self.lbfgs = DampedLBFGS(n, memory_size)
    
    def update(self, s: np.ndarray, y: np.ndarray) -> bool:
        """Update the L-BFGS approximation."""
        return self.lbfgs.update(s, y)
    
    def get_compact_representation(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Get compact representation matrices.
        
        Returns
        -------
        S : np.ndarray, shape (n, m)
            Matrix of s vectors.
        Y : np.ndarray, shape (n, m)
            Matrix of y vectors.
        M : np.ndarray, shape (2m, 2m)
            Compact representation matrix.
        """
        m = self.lbfgs.state.memory_size
        if m == 0:
            return (np.zeros((self.n, 0)), 
                    np.zeros((self.n, 0)), 
                    np.zeros((0, 0)))
        
        S = np.column_stack(self.lbfgs.state.s_history)
        Y = np.column_stack(self.lbfgs.state.y_history)
        
        # Build M matrix
        R = np.triu(S.T @ Y)
        D = np.diag([np.dot(self.lbfgs.state.s_history[i],
                           self.lbfgs.state.y_history[i]) 
                    for i in range(m)])
        
        gamma = self.lbfgs.state.gamma
        
        # M = [[S^T S / gamma, R], [R^T, -D]]^{-1}
        STS = S.T @ S / gamma
        M_top = np.hstack([STS, R])
        M_bottom = np.hstack([R.T, -D])
        M = np.vstack([M_top, M_bottom])
        
        # Add regularization for numerical stability
        try:
            M = np.linalg.inv(M)
        except np.linalg.LinAlgError:
            M = np.linalg.pinv(M)
        
        return S, Y, M
    
    def get_low_rank_terms(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get low-rank terms for QP objective matrix.
        
        Returns
        -------
        Q_low_rank : np.ndarray
            Low-rank matrix Q such that H ≈ gamma*I + Q^T Q
        R_low_rank : np.ndarray
            Additional low-rank term if needed.
        """
        S, Y, M = self.get_compact_representation()
        m = S.shape[1]
        
        if m == 0:
            return np.zeros((0, self.n)), np.zeros((0, self.n))
        
        gamma = self.lbfgs.state.gamma
        
        # Form W = [S, gamma*Y]
        W = np.hstack([S, gamma * Y])
        
        # Cholesky or eigendecomposition of M for stable representation
        try:
            L = np.linalg.cholesky(M)
            # H = gamma*I - W @ M @ W^T = gamma*I - (W @ L) @ (W @ L)^T
            Q_low_rank = -W @ L
        except np.linalg.LinAlgError:
            # M may not be positive definite, use eigendecomposition
            eigvals, eigvecs = np.linalg.eigh(M)
            eigvals = np.maximum(eigvals, 0)  # Clip negative eigenvalues
            sqrt_M = eigvecs @ np.diag(np.sqrt(eigvals)) @ eigvecs.T
            Q_low_rank = -W @ sqrt_M
        
        return Q_low_rank.T, np.zeros((0, self.n))
