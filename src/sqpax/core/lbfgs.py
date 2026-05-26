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
        damping_factor: float = 0.2,
        skip_threshold: float = 1e-8,
    ):
        """
        Parameters
        ----------
        n : int
            Problem dimension.
        memory_size : int, default=10
            Number of (s, y) pairs stored.
        damping_factor : float, default=0.2
            Powell damping coefficient θ ∈ (0, 0.5).
        skip_threshold : float, default=1e-8
            SNOPT-style: skip the update entirely (no damping) when
            |sᵀy| < skip_threshold · ‖s‖ · ‖y‖. Prevents accumulating
            near-degenerate curvature pairs.
        """
        self.n = n
        self.memory_size = memory_size
        self.damping_factor = damping_factor
        self.skip_threshold = skip_threshold
        self.state: Optional[LBFGSState] = None
        # Diagnostics: how many updates were skipped vs damped vs accepted.
        self._stats = {'accepted': 0, 'damped': 0, 'skipped': 0, 'resets': 0}
        self._reset()
    
    def _reset(self):
        """Initialize/reset the L-BFGS state (drop all (s, y) history)."""
        self.state = LBFGSState(
            s_history=[],
            y_history=[],
            rho_history=[],
            gamma=1.0
        )
        if hasattr(self, '_stats'):
            self._stats['resets'] += 1
    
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

        # SNOPT-style skip: too small relative curvature → drop this update.
        # Catches degenerate (s, y) pairs that would pollute the compact form
        # even with Powell damping. Threshold scaled by ‖s‖·‖y‖ so it's
        # invariant to problem scale.
        s_norm = float(np.linalg.norm(s))
        y_norm = float(np.linalg.norm(y))
        sy = float(np.dot(s, y))
        if abs(sy) < self.skip_threshold * s_norm * y_norm:
            self._stats['skipped'] += 1
            return False

        # Powell damping: modify y to ensure sufficient curvature
        damped = False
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
                damped = True

        # Skip update if curvature is still not positive
        if sy <= 1e-10:
            self._stats['skipped'] += 1
            return False
        if damped:
            self._stats['damped'] += 1
        else:
            self._stats['accepted'] += 1
        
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
        Get dense INVERSE Hessian approximation H ≈ (∇²L)^{-1}.

        WARNING: this is the inverse Hessian (what the two-loop recursion
        natively computes). For SQP QP subproblems you almost always want
        the direct Hessian B = H^{-1}; use `get_dense_B()` instead.

        Returns
        -------
        np.ndarray
            Dense n x n inverse-Hessian approximation matrix.
        """
        H = np.zeros((self.n, self.n))
        for i in range(self.n):
            e_i = np.zeros(self.n)
            e_i[i] = 1.0
            H[:, i] = self.apply_H(e_i)
        return H

    def get_compact_form(self):
        """Return (σ, R, D) so that B = σ·I + Rᵀ D R where R is (2m, n), D is (2m, 2m).

        This is the Byrd–Nocedal–Schnabel (1994) compact direct form rewritten
        for the Q + Rᵀ D R interface PDHCG-II accepts. Avoids materializing
        a dense n×n matrix when n is large.

        Construction (with σ = 1/γ, W = [σS | Y] of shape n×2m):
            B = σI − W·M⁻¹·Wᵀ
              = σI + (Wᵀ)ᵀ · (−M⁻¹) · (Wᵀ)
            ⇒  R = Wᵀ           shape (2m, n)
               D = −M⁻¹         shape (2m, 2m), symmetric indefinite
            where
               M = [[ σ Sᵀ S, L      ],
                    [   Lᵀ,   −D_sy  ]]
               L  = strict_lower(Sᵀ Y),
               D_sy = diag(sᵢᵀ yᵢ).

        Returns
        -------
        sigma : float
        R     : np.ndarray, shape (2m, n)   — None if no history
        D     : np.ndarray, shape (2m, 2m) — None if no history
        """
        state = self.state
        m = state.memory_size
        sigma = 1.0 / max(state.gamma, 1e-16)
        if m == 0:
            return sigma, None, None

        S = np.column_stack(state.s_history)           # n × m
        Y = np.column_stack(state.y_history)           # n × m

        SY = S.T @ Y                                   # m × m
        L = np.tril(SY, k=-1)
        D_sy = np.diag(np.diag(SY))
        STS = S.T @ S

        M_inner = np.block([
            [sigma * STS, L     ],
            [L.T,         -D_sy ]
        ])

        try:
            M_inv = np.linalg.inv(M_inner)
        except np.linalg.LinAlgError:
            M_inv = np.linalg.pinv(M_inner)

        # B = σI − W M⁻¹ Wᵀ = σI + (Wᵀ)ᵀ (−M⁻¹) (Wᵀ)
        W = np.hstack([sigma * S, Y])                  # n × 2m
        R = W.T                                        # 2m × n   ← shape PDHCG wants
        D = -M_inv
        D = 0.5 * (D + D.T)                            # symmetrize away roundoff

        return sigma, R, D

    def get_dense_B(self) -> np.ndarray:
        """
        Get dense DIRECT Hessian approximation B ≈ ∇²L.

        Uses the Byrd–Nocedal–Schnabel (1994) compact representation
        of the direct BFGS update:

            B = σ I - [σ S | Y] · M⁻¹ · [σ S | Y]ᵀ

        where
            σ = 1 / γ                                   (initial B₀ = σ I)
            M = [[ σ Sᵀ S ,   L  ],
                 [   Lᵀ   , -D_sy ]]
            L  = strict_lower(Sᵀ Y)
            D_sy = diag(sᵢᵀ yᵢ)

        Cost: O(n² m + n m² + m³). Suitable for n up to a few thousand.
        For larger problems, switch to the Q + R M Rᵀ low-rank interface
        and avoid materializing B.

        Returns
        -------
        np.ndarray
            Dense, symmetric, positive-definite (under Powell damping)
            n x n direct Hessian approximation.
        """
        state = self.state
        m = state.memory_size

        # B₀ = σ I where σ = 1/γ (so B₀ = H₀⁻¹)
        sigma = 1.0 / max(state.gamma, 1e-16)

        if m == 0:
            return sigma * np.eye(self.n)

        S = np.column_stack(state.s_history)          # (n, m)
        Y = np.column_stack(state.y_history)          # (n, m)

        SY = S.T @ Y                                  # (m, m)
        L = np.tril(SY, k=-1)                         # strict lower
        D_sy = np.diag(np.diag(SY))                   # diag(sᵢᵀyᵢ)
        STS = S.T @ S                                 # (m, m)

        # Inner 2m × 2m symmetric indefinite matrix
        M_inner = np.block([
            [sigma * STS, L     ],
            [L.T,         -D_sy ]
        ])

        # W = [σS | Y] of shape (n, 2m)
        W = np.hstack([sigma * S, Y])

        # Solve M_inner X = Wᵀ; fall back to pinv if near-singular
        try:
            X = np.linalg.solve(M_inner, W.T)
        except np.linalg.LinAlgError:
            X = np.linalg.pinv(M_inner) @ W.T

        B = sigma * np.eye(self.n) - W @ X

        # Symmetrize to kill roundoff asymmetry
        return 0.5 * (B + B.T)
    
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
