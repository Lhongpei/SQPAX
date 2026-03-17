"""
Sparse Jacobian Computation with Graph Coloring

This module implements efficient sparse Jacobian computation using:
1. Graph coloring to compress Jacobian structure
2. JAX JVP (Jacobian-Vector Product) for fast directional derivatives
3. Vectorized computation across all colors

Key advantages:
- Number of function evaluations = number of colors (<< n_vars)
- JIT-compiled for GPU acceleration
- Preserves sparsity pattern throughout

References:
-----------
[1] Gebremedhin et al. (2005). What color is your Jacobian?
    Graph coloring for computing derivatives.
[2] Curtis, Powell, Reid (1974). On the estimation of sparse 
    Jacobian matrices.
"""

from typing import Tuple, List, Optional, Callable
import numpy as np
import scipy.sparse as sp
import jax
import jax.numpy as jnp
from functools import partial

# Enable float64 for numerical stability
jax.config.update("jax_enable_x64", True)


def greedy_graph_coloring(J_pattern: sp.csc_matrix) -> Tuple[np.ndarray, int]:
    """
    Greedy graph coloring for Jacobian compression.
    
    Colors columns such that no two columns with nonzeros in the same row
    share the same color. This allows simultaneous computation of all
    columns with the same color.
    
    Parameters
    ----------
    J_pattern : sp.csc_matrix
        Sparsity pattern of Jacobian (binary matrix).
        
    Returns
    -------
    colors : np.ndarray
        Color assignment for each column (0-indexed).
    n_colors : int
        Total number of colors used.
    """
    n_cols = J_pattern.shape[1]
    
    # Build conflict graph: columns are adjacent if they share a row nonzero
    # This is given by J^T @ J structure
    A = J_pattern.T @ J_pattern
    A.setdiag(0)  # Remove self-loops
    
    colors = -np.ones(n_cols, dtype=np.int32)
    
    # Greedy coloring
    for i in range(n_cols):
        # Find colors used by neighbors
        neighbors = A.indices[A.indptr[i]:A.indptr[i+1]]
        used_colors = {int(colors[n]) for n in neighbors if colors[n] != -1}
        
        # Find first available color
        c = 0
        while c in used_colors:
            c += 1
        colors[i] = c
    
    n_colors = int(np.max(colors) + 1)
    return colors, n_colors


def build_seed_matrix(colors: np.ndarray, n_colors: int, n_cols: int) -> jnp.ndarray:
    """
    Build seed matrix for JVP computation.
    
    The seed matrix S has shape (n_colors, n_cols) where:
    S[c, i] = 1 if column i has color c, else 0
    
    Parameters
    ----------
    colors : np.ndarray
        Color assignments.
    n_colors : int
        Number of colors.
    n_cols : int
        Number of columns.
        
    Returns
    -------
    jnp.ndarray
        Seed matrix of shape (n_colors, n_cols).
    """
    S = np.zeros((n_colors, n_cols))
    for i in range(n_cols):
        S[colors[i], i] = 1.0
    return jnp.array(S, dtype=jnp.float64)


def build_extraction_indices(
    J_pattern: sp.csc_matrix,
    colors: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Build indices for extracting Jacobian from compressed form.
    
    Parameters
    ----------
    J_pattern : sp.csc_matrix
        Sparsity pattern.
    colors : np.ndarray
        Color assignments.
        
    Returns
    -------
    rows : np.ndarray
        Row indices of nonzeros.
    cols : np.ndarray
        Column indices of nonzeros.
    color_indices : np.ndarray
        Color index for each nonzero.
    """
    rows, cols = J_pattern.nonzero()
    color_indices = colors[cols]
    return rows, cols, color_indices


@partial(jax.jit, static_argnums=(0,))
def compute_compressed_jacobian(
    c_func: Callable,
    x: jnp.ndarray,
    seed_matrix: jnp.ndarray
) -> jnp.ndarray:
    """
    Compute compressed Jacobian using JVP.
    
    This computes J @ S^T where S is the seed matrix.
    Each row of the result corresponds to one color.
    
    Parameters
    ----------
    c_func : Callable
        Constraint function (vector-valued).
    x : jnp.ndarray
        Evaluation point.
    seed_matrix : jnp.ndarray
        Seed matrix of shape (n_colors, n_vars).
        
    Returns
    -------
    jnp.ndarray
        Compressed Jacobian of shape (n_colors, n_constraints).
    """
    def single_jvp(v):
        """Compute directional derivative along v."""
        _, jvp_result = jax.jvp(c_func, (x,), (v,))
        return jvp_result
    
    # Vectorize over all colors (rows of seed_matrix)
    compressed_J = jax.vmap(single_jvp)(seed_matrix)
    return compressed_J


def reconstruct_sparse_jacobian(
    compressed_J: jnp.ndarray,
    rows: np.ndarray,
    cols: np.ndarray,
    color_indices: np.ndarray,
    shape: Tuple[int, int]
) -> sp.csc_matrix:
    """
    Reconstruct full sparse Jacobian from compressed form.
    
    Parameters
    ----------
    compressed_J : jnp.ndarray
        Compressed Jacobian from compute_compressed_jacobian.
    rows, cols, color_indices : np.ndarray
        Extraction indices from build_extraction_indices.
    shape : Tuple[int, int]
        Shape of Jacobian (n_constraints, n_vars).
        
    Returns
    -------
    sp.csc_matrix
        Reconstructed sparse Jacobian.
    """
    # Extract values using color indices
    # compressed_J[color_idx, row_idx] gives the Jacobian entry
    data = compressed_J[color_indices, rows]
    
    # Build CSC matrix
    return sp.csc_matrix(
        (np.array(data), (rows, cols)),
        shape=shape
    )


class SparseJacobianCalculator:
    """
    Efficient sparse Jacobian calculator with graph coloring.
    
    This class handles the offline setup (coloring, seed matrix construction)
    and online computation (JVP-based Jacobian evaluation).
    
    Usage:
    ------
    >>> # Offline setup
    >>> J_pattern = sp.csc_matrix(...)  # Sparsity pattern
    >>> calc = SparseJacobianCalculator(J_pattern, n_constrs)
    >>> 
    >>> # Online computation (repeated)
    >>> J = calc.compute(c_func, x)
    """
    
    def __init__(
        self,
        J_pattern: sp.csc_matrix,
        n_constrs: int,
        jit_compile: bool = True
    ):
        """
        Initialize sparse Jacobian calculator.
        
        Parameters
        ----------
        J_pattern : sp.csc_matrix
            Sparsity pattern (binary matrix).
        n_constrs : int
            Number of constraints (rows).
        jit_compile : bool
            Whether to JIT compile the JVP computation.
        """
        self.J_pattern = J_pattern
        self.n_constrs = n_constrs
        self.n_vars = J_pattern.shape[1]
        
        # Offline: graph coloring
        self.colors, self.n_colors = greedy_graph_coloring(J_pattern)
        
        # Offline: build seed matrix
        self.seed_matrix = build_seed_matrix(
            self.colors, self.n_colors, self.n_vars
        )
        
        # Offline: build extraction indices
        self.rows, self.cols, self.color_indices = build_extraction_indices(
            J_pattern, self.colors
        )
        
        print(f"[SparseJacobian] Initialized: {self.n_vars} vars -> "
              f"{self.n_colors} colors (compression ratio: "
              f"{self.n_vars / self.n_colors:.2f}x)")
        
        # JIT compile if requested
        self._jit_compile = jit_compile
        if jit_compile:
            self._compressed_jac_fn = partial(jax.jit, static_argnums=(0,))(
                compute_compressed_jacobian
            )
        else:
            self._compressed_jac_fn = compute_compressed_jacobian
    
    def compute(
        self,
        c_func: Callable,
        x: jnp.ndarray
    ) -> sp.csc_matrix:
        """
        Compute sparse Jacobian at point x.
        
        Parameters
        ----------
        c_func : Callable
            Constraint function (must be JAX-traceable).
        x : jnp.ndarray
            Evaluation point.
            
        Returns
        -------
        sp.csc_matrix
            Sparse Jacobian matrix.
        """
        x = jnp.asarray(x)
        
        # Compute compressed Jacobian
        compressed_J = self._compressed_jac_fn(
            c_func, x, self.seed_matrix
        )
        
        # Reconstruct full Jacobian
        J = reconstruct_sparse_jacobian(
            compressed_J,
            self.rows,
            self.cols,
            self.color_indices,
            (self.n_constrs, self.n_vars)
        )
        
        return J
    
    def compute_dense(
        self,
        c_func: Callable,
        x: jnp.ndarray
    ) -> np.ndarray:
        """
        Compute Jacobian as dense matrix.
        
        Useful for debugging or small problems.
        """
        J_sparse = self.compute(c_func, x)
        return J_sparse.toarray()
    
    def get_compression_stats(self) -> dict:
        """Get statistics about compression."""
        nnz = len(self.rows)
        return {
            'n_vars': self.n_vars,
            'n_constrs': self.n_constrs,
            'n_colors': self.n_colors,
            'nnz': nnz,
            'compression_ratio': self.n_vars / self.n_colors,
            'fill_ratio': nnz / (self.n_vars * self.n_constrs)
        }


class BandedJacobianPattern:
    """
    Utility for creating banded Jacobian patterns.
    
    Common in optimal control, PDE-constrained optimization, etc.
    """
    
    @staticmethod
    def from_bands(
        n_constrs: int,
        n_vars: int,
        lower_bandwidth: int,
        upper_bandwidth: int
    ) -> sp.csc_matrix:
        """
        Create banded Jacobian pattern.
        
        Nonzero entries within [lower_bandwidth, upper_bandwidth] of diagonal.
        """
        rows = []
        cols = []
        
        for i in range(n_constrs):
            for j in range(max(0, i - lower_bandwidth),
                          min(n_vars, i + upper_bandwidth + 1)):
                rows.append(i)
                cols.append(j)
        
        data = np.ones(len(rows))
        return sp.csc_matrix((data, (rows, cols)), shape=(n_constrs, n_vars))
    
    @staticmethod
    def block_diagonal(
        n_blocks: int,
        block_size: int,
        n_constrs_per_block: int
    ) -> sp.csc_matrix:
        """Create block diagonal pattern."""
        rows = []
        cols = []
        
        for b in range(n_blocks):
            for i in range(n_constrs_per_block):
                for j in range(block_size):
                    rows.append(b * n_constrs_per_block + i)
                    cols.append(b * block_size + j)
        
        data = np.ones(len(rows))
        n_constrs = n_blocks * n_constrs_per_block
        n_vars = n_blocks * block_size
        return sp.csc_matrix((data, (rows, cols)), shape=(n_constrs, n_vars))
