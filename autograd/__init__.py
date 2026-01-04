"""
Autograd: Automatic Differentiation from Scratch

A minimal but complete implementation of reverse-mode automatic differentiation
for matrix operations, supporting gradient computation through arbitrary 
computation graphs.
"""

from .engine import (
    # Core classes
    Op,
    Var,
    
    # Operations
    add,
    sub,
    mul,
    matmul,
    inner,
    sum_op,
    exp,
    log,
    logsumexp,
    solve,
    logdet,
    
    # Differentiation
    backward,
    grad,
    get_topological_order,
)

__all__ = [
    'Op', 'Var',
    'add', 'sub', 'mul', 'matmul', 'inner', 'sum_op',
    'exp', 'log', 'logsumexp', 'solve', 'logdet',
    'backward', 'grad', 'get_topological_order',
]
