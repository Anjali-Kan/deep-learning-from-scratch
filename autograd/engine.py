"""
Automatic Differentiation Engine

A from-scratch implementation of reverse-mode automatic differentiation (backpropagation)
for matrix operations. Supports arbitrary computation graphs with automatic gradient computation.

Key Features:
- Computation graph construction with lazy evaluation
- Reverse-mode autodiff (backpropagation)
- Support for linear algebra operations (solve, logdet, etc.)
- Numerically stable implementations (logsumexp)

References:
- Baydin et al., "Automatic Differentiation in Machine Learning: a Survey" (2018)
- Griewank & Walther, "Evaluating Derivatives" (2008)
"""

import numpy as np
from typing import List, Tuple, Callable, Optional, Union


class Op:
    """
    Represents a differentiable operation in the computation graph.
    
    Each Op defines both forward computation and backward (gradient) computation.
    The backward function implements the vector-Jacobian product (VJP).
    
    Attributes:
        name: Human-readable operation name
        num_inputs: Number of input tensors
        forward_fn: Forward computation function
        backward_fn: Backward computation function (computes VJP)
    """
    
    def __init__(self, name: str, num_inputs: int, 
                 forward_fn: Callable, backward_fn: Callable):
        self.name = name
        self.num_inputs = num_inputs
        self.forward_fn = forward_fn
        self.backward_fn = backward_fn
    
    def __call__(self, *inputs: 'Var') -> 'Var':
        """Apply operation to input variables, creating new computation node."""
        if len(inputs) != self.num_inputs:
            raise ValueError(f"{self.name} expects {self.num_inputs} inputs, got {len(inputs)}")
        
        # Ensure all inputs are Var instances
        inputs = tuple(x if isinstance(x, Var) else Var(x) for x in inputs)
        
        # Compute forward pass
        input_values = [inp.value for inp in inputs]
        output_value = self.forward_fn(*input_values)
        
        # Create output node with graph connectivity
        return Var(output_value, op=self, parents=inputs)


class Var:
    """
    Represents a variable (node) in the computation graph.
    
    Variables can be:
    - Leaf nodes: Input variables with no parents
    - Interior nodes: Results of operations with parent dependencies
    
    Attributes:
        value: The tensor value at this node
        op: The operation that created this node (None for leaves)
        parents: Input variables to the operation
        grad: Accumulated gradient during backpropagation
    """
    
    def __init__(self, value: np.ndarray, op: Optional[Op] = None, 
                 parents: Tuple['Var', ...] = ()):
        self.value = np.asarray(value)
        self.op = op
        self.parents = parents
        self.grad = None
    
    def __repr__(self):
        op_name = self.op.name if self.op else "leaf"
        return f"Var({self.value.shape}, op={op_name})"


# =============================================================================
# Core Operations with Forward and Backward Functions
# =============================================================================

def _add_forward(x, y):
    return x + y

def _add_backward(grad_out, x, y):
    """∂(x+y)/∂x = 1, ∂(x+y)/∂y = 1"""
    grad_x = grad_out * np.ones_like(x) if np.isscalar(grad_out) else grad_out
    grad_y = grad_out * np.ones_like(y) if np.isscalar(grad_out) else grad_out
    # Handle broadcasting
    if grad_x.shape != x.shape:
        grad_x = np.sum(grad_x) * np.ones_like(x)
    if grad_y.shape != y.shape:
        grad_y = np.sum(grad_y) * np.ones_like(y)
    return grad_x, grad_y


def _sub_forward(x, y):
    return x - y

def _sub_backward(grad_out, x, y):
    """∂(x-y)/∂x = 1, ∂(x-y)/∂y = -1"""
    return grad_out, -grad_out


def _mul_forward(x, y):
    return x * y

def _mul_backward(grad_out, x, y):
    """∂(x*y)/∂x = y, ∂(x*y)/∂y = x"""
    return grad_out * y, grad_out * x


def _matmul_forward(X, Y):
    return X @ Y

def _matmul_backward(grad_out, X, Y):
    """
    For Z = XY:
    ∂L/∂X = (∂L/∂Z) @ Y^T
    ∂L/∂Y = X^T @ (∂L/∂Z)
    """
    if grad_out.ndim == 1:
        # Matrix-vector case
        grad_X = np.outer(grad_out, Y)
        grad_Y = X.T @ grad_out
    else:
        grad_X = grad_out @ Y.T
        grad_Y = X.T @ grad_out
    return grad_X, grad_Y


def _inner_forward(x, y):
    """Inner product: <x, y> = sum(x * y)"""
    return np.sum(x * y)

def _inner_backward(grad_out, x, y):
    """∂<x,y>/∂x = y, ∂<x,y>/∂y = x"""
    return grad_out * y, grad_out * x


def _sum_forward(x):
    return np.sum(x)

def _sum_backward(grad_out, x):
    """∂sum(x)/∂x = 1 (broadcasted)"""
    return np.ones_like(x) * grad_out


def _exp_forward(x):
    return np.exp(x)

def _exp_backward(grad_out, x):
    """∂exp(x)/∂x = exp(x)"""
    return grad_out * np.exp(x)


def _log_forward(x):
    return np.log(x)

def _log_backward(grad_out, x):
    """∂log(x)/∂x = 1/x"""
    return grad_out / x


def _logsumexp_forward(x):
    """
    Numerically stable log-sum-exp: log(sum(exp(x)))
    Uses the identity: logsumexp(x) = max(x) + log(sum(exp(x - max(x))))
    """
    max_x = np.max(x)
    return max_x + np.log(np.sum(np.exp(x - max_x)))

def _logsumexp_backward(grad_out, x):
    """
    ∂logsumexp(x)/∂x_i = exp(x_i) / sum(exp(x)) = softmax(x)_i
    """
    max_x = np.max(x)
    exp_x = np.exp(x - max_x)
    return grad_out * exp_x / np.sum(exp_x)


def _solve_forward(A, b):
    """Solve linear system Ax = b for x"""
    return np.linalg.solve(A, b)

def _solve_backward(grad_out, A, b):
    """
    For x = A^{-1}b:
    ∂L/∂A = -A^{-T}(∂L/∂x) x^T = -v x^T  where v = A^{-T}(∂L/∂x)
    ∂L/∂b = A^{-T}(∂L/∂x) = v
    
    Derivation uses implicit differentiation on Ax = b.
    """
    x = np.linalg.solve(A, b)
    grad_out_vec = grad_out * np.ones_like(x) if np.isscalar(grad_out) else grad_out
    v = np.linalg.solve(A.T, grad_out_vec)
    grad_A = -np.outer(v, x)
    grad_b = v
    return grad_A, grad_b


def _logdet_forward(A):
    """Log determinant: log(det(A))"""
    sign, logdet = np.linalg.slogdet(A)
    return logdet

def _logdet_backward(grad_out, A):
    """
    ∂log|A|/∂A = A^{-T}
    
    Derivation: d(log|A|) = tr(A^{-1} dA), so gradient is A^{-T}.
    """
    return grad_out * np.linalg.inv(A).T


# =============================================================================
# Operation Registry
# =============================================================================

add = Op('add', 2, _add_forward, _add_backward)
sub = Op('sub', 2, _sub_forward, _sub_backward)
mul = Op('mul', 2, _mul_forward, _mul_backward)
matmul = Op('matmul', 2, _matmul_forward, _matmul_backward)
inner = Op('inner', 2, _inner_forward, _inner_backward)
sum_op = Op('sum', 1, _sum_forward, _sum_backward)
exp = Op('exp', 1, _exp_forward, _exp_backward)
log = Op('log', 1, _log_forward, _log_backward)
logsumexp = Op('logsumexp', 1, _logsumexp_forward, _logsumexp_backward)
solve = Op('solve', 2, _solve_forward, _solve_backward)
logdet = Op('logdet', 1, _logdet_forward, _logdet_backward)


# =============================================================================
# Backpropagation Algorithm
# =============================================================================

def get_topological_order(output_node: Var) -> List[Var]:
    """
    Topological sort of computation graph via depth-first search.
    
    Returns nodes in order such that each node appears after all its dependencies.
    This ordering is essential for correct gradient accumulation.
    
    Args:
        output_node: The output variable to trace back from
        
    Returns:
        List of Var nodes in topological order (inputs first, output last)
    """
    topo_order = []
    visited = set()
    
    def visit(node: Var):
        if id(node) in visited:
            return
        visited.add(id(node))
        for parent in node.parents:
            visit(parent)
        topo_order.append(node)
    
    visit(output_node)
    return topo_order


def backward(output_node: Var, input_nodes: List[Var], 
             grad_output: float = 1.0) -> List[np.ndarray]:
    """
    Compute gradients via reverse-mode automatic differentiation.
    
    Implements the backpropagation algorithm:
    1. Initialize output gradient
    2. Traverse graph in reverse topological order
    3. Accumulate gradients using chain rule
    
    Args:
        output_node: Scalar output of computation
        input_nodes: Variables to compute gradients for
        grad_output: Gradient of loss w.r.t. output (default 1.0)
        
    Returns:
        List of gradients corresponding to input_nodes
    """
    # Initialize gradients
    output_node.grad = grad_output
    for node in input_nodes:
        node.grad = None
    
    # Get topological order and reverse it
    topo_order = get_topological_order(output_node)
    
    # Backpropagate in reverse order
    for node in reversed(topo_order):
        if node.grad is None:
            continue
        
        if node.op is not None and len(node.parents) > 0:
            # Compute gradients for parents using chain rule
            parent_values = [p.value for p in node.parents]
            grads = node.op.backward_fn(node.grad, *parent_values)
            
            if not isinstance(grads, tuple):
                grads = (grads,)
            
            # Accumulate gradients (handles multi-use variables)
            for parent, grad in zip(node.parents, grads):
                if parent.grad is None:
                    parent.grad = grad
                else:
                    parent.grad = parent.grad + grad
    
    return [node.grad for node in input_nodes]


def grad(func: Callable) -> Callable:
    """
    Higher-order function that transforms a function into its gradient function.
    
    This is the main user-facing API for automatic differentiation.
    
    Args:
        func: A function that takes Var inputs and returns a scalar Var
        
    Returns:
        A function that computes gradients w.r.t. all inputs
        
    Example:
        >>> def f(x, y): return inner(x, y)
        >>> grad_f = grad(f)
        >>> grads = grad_f(Var([1, 2]), Var([3, 4]))  # Returns [grad_x, grad_y]
    """
    def grad_fn(*inputs):
        # Ensure inputs are leaf Vars
        var_inputs = [x if isinstance(x, Var) else Var(x) for x in inputs]
        
        # Forward pass
        output = func(*var_inputs)
        
        # Backward pass
        grads = backward(output, var_inputs)
        
        return grads
    
    return grad_fn
