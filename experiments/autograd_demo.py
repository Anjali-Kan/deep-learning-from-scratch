"""
Autograd Experiments

Demonstrations and tests of the automatic differentiation engine.

Experiments:
1. Basic operation gradients verification
2. Computation graph gradients
3. Gaussian log-likelihood gradients
4. Comparison with numerical gradients
"""

import numpy as np
import sys
sys.path.insert(0, '..')

from autograd import (
    Var, Op, grad, backward,
    add, sub, mul, matmul, inner, sum_op,
    exp, log, logsumexp, solve, logdet
)


def test_basic_operations():
    """Test forward and backward passes for basic operations."""
    print("=" * 60)
    print("Testing Basic Operations")
    print("=" * 60)
    
    x = np.array([1.0, 2.0, 3.0])
    y = np.array([2.0, -1.0, 0.5])
    A = np.array([
        [2.0, 1.0, 0.0],
        [1.0, 3.0, 1.0],
        [0.0, 1.0, 2.0]
    ])
    
    tests = [
        ('add(x, y)', add, [x, y]),
        ('mul(x, y)', mul, [x, y]),
        ('exp(x)', exp, [x]),
        ('log(x)', log, [x]),
        ('inner(x, y)', inner, [x, y]),
        ('logsumexp(x)', logsumexp, [x]),
        ('solve(A, x)', solve, [A, x]),
        ('logdet(A)', logdet, [A]),
    ]
    
    results = []
    for name, op, inputs in tests:
        # Forward
        fwd = op.forward_fn(*inputs)
        
        # Backward (with grad_out = 1.0)
        bwd = op.backward_fn(1.0, *inputs)
        
        results.append((name, fwd, bwd))
        print(f"\n{name}:")
        print(f"  Forward: {fwd}")
        print(f"  Backward: {bwd}")
    
    return results


def test_computation_graph():
    """Test gradient computation through computation graphs."""
    print("\n" + "=" * 60)
    print("Testing Computation Graphs")
    print("=" * 60)
    
    x_val = np.array([1.0, 2.0, 3.0])
    y_val = np.array([2.0, -1.0, 0.5])
    A_val = np.array([
        [2.0, 1.0, 0.0],
        [1.0, 3.0, 1.0],
        [0.0, 1.0, 2.0]
    ])
    
    # Test 1: z = inner(matmul(A, x), y)
    print("\nTest 1: z = inner(matmul(A, x), y)")
    
    A = Var(A_val)
    x = Var(x_val)
    y = Var(y_val)
    
    z1 = matmul(A, x)
    z = inner(z1, y)
    
    grads = backward(z, [A, x, y])
    
    print(f"  z = {z.value}")
    print(f"  grad_A shape: {grads[0].shape}")
    print(f"  grad_x: {grads[1]}")
    print(f"  grad_y: {grads[2]}")
    
    # Test 2: More complex graph
    print("\nTest 2: z = inner(solve(A, x), matmul(A, y))")
    
    B_val = np.array([
        [1.0, 2.0, 3.0],
        [0.0, 1.0, 4.0],
        [5.0, 6.0, 0.0]
    ])
    
    A = Var(A_val)
    B = Var(B_val)
    x = Var(x_val)
    y = Var(y_val)
    
    solved = solve(A, x)
    matmul_result = matmul(A, y)
    logdet_result = logdet(B)
    added = add(matmul_result, logdet_result)
    z = inner(solved, added)
    
    grads = backward(z, [A, B, x, y])
    
    print(f"  z = {z.value}")
    print(f"  grad_A shape: {grads[0].shape}")
    print(f"  grad_B shape: {grads[1].shape}")
    print(f"  grad_x: {grads[2]}")
    print(f"  grad_y: {grads[3]}")
    
    return grads


def test_grad_operator():
    """Test the grad() higher-order function."""
    print("\n" + "=" * 60)
    print("Testing grad() Operator")
    print("=" * 60)
    
    x_val = np.array([1.0, 2.0, 3.0])
    y_val = np.array([2.0, -1.0, 0.5])
    A_val = np.array([
        [2.0, 1.0, 0.0],
        [1.0, 3.0, 1.0],
        [0.0, 1.0, 2.0]
    ])
    
    def f(A, x, y):
        return inner(solve(A, x), matmul(A, y))
    
    grad_f = grad(f)
    
    A = Var(A_val)
    x = Var(x_val)
    y = Var(y_val)
    
    grads = grad_f(A, x, y)
    
    print(f"Function: f(A, x, y) = inner(solve(A, x), matmul(A, y))")
    print(f"\nGradients:")
    print(f"  grad_A:\n{grads[0]}")
    print(f"  grad_x: {grads[1]}")
    print(f"  grad_y: {grads[2]}")
    
    return grads


def gaussian_log_likelihood(X: np.ndarray, mu: Var, Sigma: Var) -> Var:
    """
    Compute multivariate Gaussian log-likelihood.
    
    log p(X | μ, Σ) = -N/2 * log|2πΣ| - 1/2 * Σ (x_i - μ)^T Σ^{-1} (x_i - μ)
    """
    n_samples, dim = X.shape
    
    # Log determinant term
    log_det = logdet(Sigma)
    const_term = np.log(2 * np.pi)
    
    term1 = Var(-n_samples / 2.0 * (dim * const_term))
    logdet_term = mul(Var(np.array(-n_samples / 2.0)), log_det)
    first_part = add(term1, logdet_term)
    
    # Mahalanobis distance term
    sum_mahal = Var(np.array(0.0))
    
    for i in range(n_samples):
        x_i = Var(X[i])
        diff = sub(x_i, mu)
        inv_cov_diff = solve(Sigma, diff)
        mahal = inner(diff, inv_cov_diff)
        sum_mahal = add(sum_mahal, mahal)
    
    second_part = mul(Var(np.array(-0.5)), sum_mahal)
    
    return add(first_part, second_part)


def test_gaussian_likelihood():
    """Test gradient computation for Gaussian log-likelihood."""
    print("\n" + "=" * 60)
    print("Testing Gaussian Log-Likelihood Gradients")
    print("=" * 60)
    
    # Generate synthetic data
    np.random.seed(42)
    true_mu = np.array([1.0, 2.0])
    true_Sigma = np.array([[1.0, 0.3], [0.3, 0.5]])
    
    n_samples = 100
    L = np.linalg.cholesky(true_Sigma)
    X = np.random.randn(n_samples, 2) @ L.T + true_mu
    
    print(f"Generated {n_samples} samples from N(μ, Σ)")
    print(f"True μ: {true_mu}")
    print(f"True Σ:\n{true_Sigma}")
    
    # Compute log-likelihood and gradients at MLE
    mu_est = np.mean(X, axis=0)
    Sigma_est = np.cov(X.T)
    
    print(f"\nMLE estimates:")
    print(f"μ_hat: {mu_est}")
    print(f"Σ_hat:\n{Sigma_est}")
    
    mu_var = Var(mu_est)
    Sigma_var = Var(Sigma_est)
    
    loglik = gaussian_log_likelihood(X, mu_var, Sigma_var)
    
    def loglik_fn(mu, Sigma):
        return gaussian_log_likelihood(X, mu, Sigma)
    
    grad_fn = grad(loglik_fn)
    grads = grad_fn(mu_var, Sigma_var)
    
    print(f"\nLog-likelihood at MLE: {loglik.value:.4f}")
    print(f"\nGradients (should be ~0 at MLE):")
    print(f"  grad_μ: {grads[0]}")
    print(f"  grad_Σ:\n{grads[1]}")
    
    return loglik.value, grads


def verify_with_numerical_gradient():
    """Verify analytical gradients match numerical gradients."""
    print("\n" + "=" * 60)
    print("Verifying Against Numerical Gradients")
    print("=" * 60)
    
    def numerical_gradient(f, x, eps=1e-5):
        """Compute numerical gradient using finite differences."""
        grad = np.zeros_like(x)
        for i in range(len(x)):
            x_plus = x.copy()
            x_plus[i] += eps
            x_minus = x.copy()
            x_minus[i] -= eps
            grad[i] = (f(x_plus) - f(x_minus)) / (2 * eps)
        return grad
    
    # Test logsumexp
    x = np.array([1.0, 2.0, 3.0])
    
    def f_logsumexp(x):
        return logsumexp.forward_fn(x)
    
    analytical = logsumexp.backward_fn(1.0, x)
    numerical = numerical_gradient(f_logsumexp, x)
    
    print("\nLogsumexp gradient:")
    print(f"  Analytical: {analytical}")
    print(f"  Numerical:  {numerical}")
    print(f"  Max diff: {np.max(np.abs(analytical - numerical)):.2e}")
    
    # Test logdet
    A = np.array([[2.0, 0.5], [0.5, 1.0]])
    
    def f_logdet(A_flat):
        A_mat = A_flat.reshape(2, 2)
        return logdet.forward_fn(A_mat)
    
    analytical_A = logdet.backward_fn(1.0, A)
    numerical_A = numerical_gradient(f_logdet, A.flatten()).reshape(2, 2)
    
    print("\nLogdet gradient:")
    print(f"  Analytical:\n{analytical_A}")
    print(f"  Numerical:\n{numerical_A}")
    print(f"  Max diff: {np.max(np.abs(analytical_A - numerical_A)):.2e}")


def main():
    """Run all experiments."""
    test_basic_operations()
    test_computation_graph()
    test_grad_operator()
    test_gaussian_likelihood()
    verify_with_numerical_gradient()
    
    print("\n" + "=" * 60)
    print("All experiments completed successfully!")
    print("=" * 60)


if __name__ == '__main__':
    main()
