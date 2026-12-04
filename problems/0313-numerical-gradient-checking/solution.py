
import numpy as np

def numerical_gradient_check(f, x, analytical_grad, epsilon=1e-7):
    """
    Compare analytical and numerical gradients using
    centered finite differences.

    Args:
        f: Function that takes a NumPy array and returns a scalar.
        x: NumPy array representing the input point.
        analytical_grad: Analytical gradient at x.
        epsilon: Small perturbation for finite differences.

    Returns:
        tuple: (numerical_grad, relative_error)
    """
    numerical_grad = np.zeros_like(x, dtype=float)
    for i in range(x.size):
        x_plus = x.copy()
        x_minus = x.copy()
        x_plus[i] += epsilon
        x_minus[i] -= epsilon
        numerical_grad[i] = (f(x_plus) - f(x_minus)) / (2 * epsilon)
    numerator = np.linalg.norm(numerical_grad - analytical_grad)
    denominator = np.linalg.norm(numerical_grad) + np.linalg.norm(analytical_grad)
    relative_error = numerator / denominator
    return numerical_grad, relative_error
