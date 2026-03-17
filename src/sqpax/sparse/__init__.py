"""Sparse matrix computation utilities."""

from .jacobi import (
    SparseJacobianCalculator,
    greedy_graph_coloring,
    build_seed_matrix,
    build_extraction_indices,
    compute_compressed_jacobian,
    reconstruct_sparse_jacobian,
    BandedJacobianPattern
)

__all__ = [
    "SparseJacobianCalculator",
    "greedy_graph_coloring",
    "build_seed_matrix", 
    "build_extraction_indices",
    "compute_compressed_jacobian",
    "reconstruct_sparse_jacobian",
    "BandedJacobianPattern",
]
