"""Logging utilities for SQP solver."""

from enum import IntEnum
import time


class LogLevel(IntEnum):
    """Log level enumeration."""
    SILENT = 0
    SUMMARY = 1
    ITERATIONS = 2
    DETAILED = 3


class SQPLogger:
    """Structured logger for SQP solver."""
    
    def __init__(self, level: LogLevel = LogLevel.ITERATIONS):
        self.level = level
        self._start_time = None
        self._iteration = 0
    
    def start(self):
        """Mark solver start."""
        self._start_time = time.time()
        self._iteration = 0
    
    def header(self):
        """Print iteration header."""
        if self.level >= LogLevel.ITERATIONS:
            print("\n" + "="*100)
            print(f"{'Iter':>6} {'Objective':>14} {'||grad_L||':>12} {'||c||':>12} "
                  f"{'||d||':>10} {'alpha':>10} {'QP time':>10} {'Mode':>10}")
            print("="*100)
    
    def iteration(
        self,
        iteration: int,
        obj_val: float,
        grad_L_norm: float,
        constr_norm: float,
        step_norm: float,
        step_size: float,
        qp_time: float,
        status: str
    ):
        """Log iteration information."""
        self._iteration = iteration
        if self.level >= LogLevel.ITERATIONS:
            print(f"{iteration:>6} {obj_val:>14.6e} {grad_L_norm:>12.4e} "
                  f"{constr_norm:>12.4e} {step_norm:>10.4e} {step_size:>10.4e} "
                  f"{qp_time:>10.3f} {status:>10}")
    
    def info(self, message: str):
        """Log info message."""
        if self.level >= LogLevel.DETAILED:
            elapsed = time.time() - self._start_time if self._start_time else 0
            print(f"[{elapsed:8.3f}] {message}")
    
    def warning(self, message: str):
        """Log warning message."""
        if self.level >= LogLevel.SUMMARY:
            elapsed = time.time() - self._start_time if self._start_time else 0
            print(f"[{elapsed:8.3f}] WARNING: {message}")
    
    def summary(self, converged: bool, message: str, n_iter: int, obj_val: float):
        """Print final summary."""
        if self.level >= LogLevel.SUMMARY:
            elapsed = time.time() - self._start_time if self._start_time else 0
            print("\n" + "="*100)
            if converged:
                print(f"✓ CONVERGED: {message}")
            else:
                print(f"✗ NOT CONVERGED: {message}")
            print(f"  Iterations: {n_iter}")
            print(f"  Final objective: {obj_val:.6e}")
            print(f"  Total time: {elapsed:.3f}s")
            print("="*100 + "\n")
