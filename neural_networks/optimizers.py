"""
Custom Optimizer Implementations

From-scratch implementations of popular optimization algorithms for neural networks.
These implementations follow the mathematical formulations exactly, making them
suitable for educational purposes and understanding optimizer behavior.

Optimizers included:
- SGD (Stochastic Gradient Descent)
- SGD with Momentum
- Adam (Adaptive Moment Estimation)

References:
- Robbins & Monro, "A Stochastic Approximation Method" (1951) - SGD
- Polyak, "Some methods of speeding up the convergence..." (1964) - Momentum
- Kingma & Ba, "Adam: A Method for Stochastic Optimization" (2014) - Adam
"""

import torch
from torch.optim import Optimizer
from typing import Iterable, Dict, Any


class SGD(Optimizer):
    """
    Vanilla Stochastic Gradient Descent.
    
    Update rule:
        w_{t+1} = w_t - lr * g_t
    
    where g_t is the gradient at step t.
    """
    
    def __init__(self, params: Iterable, lr: float = 0.01):
        """
        Args:
            params: Iterable of parameters to optimize
            lr: Learning rate (step size)
        """
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        
        defaults = dict(lr=lr)
        super().__init__(params, defaults)
    
    def step(self, closure=None):
        """Perform a single optimization step."""
        loss = None
        if closure is not None:
            loss = closure()
        
        for group in self.param_groups:
            lr = group['lr']
            
            for p in group['params']:
                if p.grad is None:
                    continue
                
                # w = w - lr * grad
                p.data.add_(p.grad.data, alpha=-lr)
        
        return loss


class SGDMomentum(Optimizer):
    """
    SGD with Momentum.
    
    Momentum accelerates convergence by accumulating a velocity vector
    in directions of persistent gradient descent.
    
    Update rule (weighted average formulation):
        v_t = (1 - β) * v_{t-1} + β * g_t
        w_{t+1} = w_t - lr * v_t
    
    Note: This uses an exponential moving average formulation. The classical
    formulation is v_t = β * v_{t-1} + g_t, which behaves slightly differently.
    """
    
    def __init__(self, params: Iterable, lr: float = 0.01, beta: float = 0.9):
        """
        Args:
            params: Iterable of parameters to optimize
            lr: Learning rate
            beta: Momentum coefficient (typically 0.9)
        """
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not 0.0 <= beta <= 1.0:
            raise ValueError(f"Invalid momentum coefficient: {beta}")
        
        defaults = dict(lr=lr, beta=beta)
        super().__init__(params, defaults)
    
    def step(self, closure=None):
        """Perform a single optimization step."""
        loss = None
        if closure is not None:
            loss = closure()
        
        for group in self.param_groups:
            lr = group['lr']
            beta = group['beta']
            
            for p in group['params']:
                if p.grad is None:
                    continue
                
                grad = p.grad.data
                param_state = self.state[p]
                
                # Initialize velocity
                if 'velocity' not in param_state:
                    param_state['velocity'] = torch.zeros_like(p.data)
                
                v = param_state['velocity']
                
                # v = (1 - β) * v + β * g
                v.mul_(1 - beta).add_(grad, alpha=beta)
                
                # w = w - lr * v
                p.data.add_(v, alpha=-lr)
        
        return loss


class Adam(Optimizer):
    """
    Adam optimizer (Adaptive Moment Estimation).
    
    Adam combines ideas from momentum and RMSprop, maintaining both
    first moment (mean) and second moment (uncentered variance) estimates
    of the gradients.
    
    Update rule:
        m_t = β₁ * m_{t-1} + (1 - β₁) * g_t           # First moment
        v_t = β₂ * v_{t-1} + (1 - β₂) * g_t²          # Second moment
        m̂_t = m_t / (1 - β₁^t)                        # Bias correction
        v̂_t = v_t / (1 - β₂^t)                        # Bias correction
        w_{t+1} = w_t - lr * m̂_t / (√v̂_t + ε)
    
    Reference: Kingma & Ba, "Adam: A Method for Stochastic Optimization" (2014)
    """
    
    def __init__(self, params: Iterable, lr: float = 0.001,
                 betas: tuple = (0.9, 0.999), eps: float = 1e-8):
        """
        Args:
            params: Iterable of parameters to optimize
            lr: Learning rate (default: 0.001)
            betas: Coefficients for computing running averages (β₁, β₂)
            eps: Term added to denominator for numerical stability
        """
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not 0.0 <= betas[0] < 1.0:
            raise ValueError(f"Invalid beta1: {betas[0]}")
        if not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"Invalid beta2: {betas[1]}")
        if eps < 0.0:
            raise ValueError(f"Invalid epsilon: {eps}")
        
        defaults = dict(lr=lr, betas=betas, eps=eps)
        super().__init__(params, defaults)
    
    def step(self, closure=None):
        """Perform a single optimization step."""
        loss = None
        if closure is not None:
            loss = closure()
        
        for group in self.param_groups:
            lr = group['lr']
            beta1, beta2 = group['betas']
            eps = group['eps']
            
            for p in group['params']:
                if p.grad is None:
                    continue
                
                grad = p.grad.data
                param_state = self.state[p]
                
                # Initialize state
                if len(param_state) == 0:
                    param_state['step'] = 0
                    param_state['m'] = torch.zeros_like(p.data)  # First moment
                    param_state['v'] = torch.zeros_like(p.data)  # Second moment
                
                m, v = param_state['m'], param_state['v']
                param_state['step'] += 1
                t = param_state['step']
                
                # Update first moment estimate: m = β₁ * m + (1 - β₁) * g
                m.mul_(beta1).add_(grad, alpha=1 - beta1)
                
                # Update second moment estimate: v = β₂ * v + (1 - β₂) * g²
                v.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
                
                # Bias correction
                bias_correction1 = 1 - beta1 ** t
                bias_correction2 = 1 - beta2 ** t
                
                # Compute step size with bias correction
                step_size = lr * (bias_correction2 ** 0.5) / bias_correction1
                
                # Update parameters: w = w - step_size * m / (√v + ε)
                p.data.addcdiv_(m, v.sqrt().add_(eps), value=-step_size)
        
        return loss


# =============================================================================
# Optimizer Registry
# =============================================================================

OPTIMIZERS = {
    'sgd': SGD,
    'sgd_momentum': SGDMomentum,
    'adam': Adam,
}


def create_optimizer(name: str, params: Iterable, **kwargs) -> Optimizer:
    """
    Factory function to create optimizers by name.
    
    Args:
        name: Optimizer name (sgd, sgd_momentum, adam)
        params: Model parameters to optimize
        **kwargs: Additional arguments for the optimizer
        
    Returns:
        Configured optimizer
    """
    if name not in OPTIMIZERS:
        raise ValueError(f"Unknown optimizer: {name}. "
                        f"Available: {list(OPTIMIZERS.keys())}")
    
    return OPTIMIZERS[name](params, **kwargs)
