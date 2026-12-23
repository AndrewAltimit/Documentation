"""
Advanced Machine Learning Algorithms

Gaussian process regression, mean-field variational inference and Bayesian
optimization from scratch, written for reading rather than speed.
Requires NumPy and SciPy.
"""

from typing import Callable, List, Optional, Tuple

import numpy as np
from scipy.stats import norm


class GaussianProcess:
    """Zero-mean Gaussian process regression. Center y first if its mean is far from 0."""

    def __init__(self, kernel_func: Callable, noise_variance: float = 1e-6):
        self.kernel = kernel_func
        self.noise_variance = noise_variance
        self.X_train = None
        self.y_train = None
        self.K_inv = None

    def fit(self, X: np.ndarray, y: np.ndarray):
        """Fit GP to training data"""
        self.X_train = X
        self.y_train = y

        n = X.shape[0]
        K = np.zeros((n, n))

        # Compute covariance matrix
        for i in range(n):
            for j in range(n):
                K[i, j] = self.kernel(X[i], X[j])

        # Add noise to diagonal
        K += self.noise_variance * np.eye(n)

        # Compute inverse for predictions
        self.K_inv = np.linalg.inv(K)

    def _posterior(self, X_test: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Posterior mean and covariance of the noise-free function at test points

        μ* = K*ᵀ K⁻¹ y
        Σ* = K** - K*ᵀ K⁻¹ K*
        """
        k_star = np.array([[self.kernel(a, b) for b in X_test] for a in self.X_train])
        k_star_star = np.array([[self.kernel(a, b) for b in X_test] for a in X_test])

        mean = k_star.T @ self.K_inv @ self.y_train
        cov = k_star_star - k_star.T @ self.K_inv @ k_star
        return mean, cov

    def predict(self, X_test: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Predict mean and standard deviation at test points"""
        k_star = np.array([[self.kernel(a, b) for b in X_test] for a in self.X_train])
        prior_variance = np.array([self.kernel(x, x) for x in X_test])

        mean = k_star.T @ self.K_inv @ self.y_train
        variance = prior_variance - np.sum(k_star * (self.K_inv @ k_star), axis=0)

        # Rounding can push a zero variance slightly negative
        return mean, np.sqrt(np.maximum(variance, 0.0))

    def log_marginal_likelihood(self) -> float:
        """Compute log marginal likelihood for hyperparameter optimization"""
        n = self.X_train.shape[0]

        # log p(y|X) = -0.5 * (y^T K^{-1} y + log|K| + n log(2π))
        logdet = -np.linalg.slogdet(self.K_inv)[1]  # log|K| = -log|K^{-1}|

        return -0.5 * (
            self.y_train.T @ self.K_inv @ self.y_train + logdet + n * np.log(2 * np.pi)
        )

    def sample_posterior(self, X_test: np.ndarray, n_samples: int = 5) -> np.ndarray:
        """Sample whole functions: the full covariance keeps neighbouring points consistent"""
        mean, cov = self._posterior(X_test)
        eigenvalues, eigenvectors = np.linalg.eigh(cov)
        root = eigenvectors * np.sqrt(np.maximum(eigenvalues, 0.0))
        return mean + np.random.normal(size=(n_samples, len(mean))) @ root.T


class VariationalInference:
    """
    Mean-field Gaussian variational inference: q(z) = Πⱼ N(zⱼ; μⱼ, σⱼ²)

    model_log_prob(z) returns log p(x, z) for the fixed data x; z is a 1-D array.
    """

    def __init__(self, model_log_prob: Callable[[np.ndarray], float], dim: int):
        self.model_log_prob = model_log_prob
        self.dim = dim

    def elbo(
        self,
        mean: np.ndarray,
        log_std: np.ndarray,
        n_samples: int = 1000,
        noise: Optional[np.ndarray] = None,
    ) -> float:
        """
        Evidence Lower Bound (ELBO):
        ELBO = E_q[log p(x,z)] - E_q[log q(z)]

        The first term is a Monte Carlo average over z = μ + σε. The second is the
        entropy of a Gaussian, which is known exactly. Pass noise to fix the ε draws.
        """
        if noise is None:
            noise = np.random.normal(size=(n_samples, self.dim))
        z = mean + np.exp(log_std) * noise
        entropy = 0.5 * np.sum(1 + 2 * log_std + np.log(2 * np.pi))
        return np.mean([self.model_log_prob(row) for row in z]) + entropy

    def optimize(
        self,
        n_iterations: int = 1000,
        learning_rate: float = 0.05,
        n_samples: int = 16,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Stochastic gradient ascent on the ELBO. Returns (mean, log_std)."""
        mean = np.zeros(self.dim)
        log_std = np.zeros(self.dim)

        for iteration in range(n_iterations):
            grad_mean, grad_log_std = self._elbo_gradients(mean, log_std, n_samples)
            # A decaying step averages out the sampling noise
            step = learning_rate / np.sqrt(1 + iteration / 50)
            mean = mean + step * grad_mean
            log_std = log_std + step * grad_log_std

        return mean, log_std

    def _elbo_gradients(
        self, mean: np.ndarray, log_std: np.ndarray, n_samples: int
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Reparameterized gradients of the ELBO

        With z = μ + σε:  ∂/∂μ = E[∇log p(x,z)],  ∂/∂log σ = E[∇log p(x,z) σε] + 1
        where the +1 is the gradient of the entropy. ∇log p comes from central
        differences here; a real implementation uses automatic differentiation.
        """
        noise = np.random.normal(size=(n_samples, self.dim))
        std = np.exp(log_std)
        grads = np.array([self._grad_log_prob(mean + std * eps) for eps in noise])
        return grads.mean(axis=0), (grads * std * noise).mean(axis=0) + 1

    def _grad_log_prob(self, z: np.ndarray, h: float = 1e-5) -> np.ndarray:
        steps = h * np.eye(self.dim)
        return np.array(
            [
                (self.model_log_prob(z + s) - self.model_log_prob(z - s)) / (2 * h)
                for s in steps
            ]
        )


class BayesianOptimization:
    """Minimize an expensive function with a Gaussian process surrogate"""

    def __init__(
        self,
        objective_func: Callable,
        bounds: List[Tuple[float, float]],
        kernel_func: Callable,
        acquisition: str = "ei",
    ):
        self.objective = objective_func
        self.bounds = bounds
        self.kernel = kernel_func
        self.acquisition = acquisition
        self.gp = GaussianProcess(kernel_func)

        # History
        self.X_observed = []
        self.y_observed = []

    def expected_improvement(self, X: np.ndarray, xi: float = 0.01) -> np.ndarray:
        """Expected Improvement: E[max(f_best - f(x) - ξ, 0)]"""
        if len(self.X_observed) == 0:
            return np.ones(X.shape[0])

        mu, sigma = self.gp.predict(X)

        # Current best
        f_best = np.min(self.y_observed)

        # Calculate EI
        imp = f_best - mu - xi
        Z = imp / np.maximum(sigma, 1e-12)
        return np.where(sigma > 1e-12, imp * norm.cdf(Z) + sigma * norm.pdf(Z), 0.0)

    def upper_confidence_bound(self, X: np.ndarray, beta: float = 2.0) -> np.ndarray:
        """
        Confidence-bound acquisition function: β standard deviations of optimism

        For minimization the optimistic side is the lower bound μ - βσ, negated here
        so that every acquisition function is maximized.
        """
        if len(self.X_observed) == 0:
            return np.ones(X.shape[0])

        mu, sigma = self.gp.predict(X)
        return -mu + beta * sigma

    def probability_of_improvement(self, X: np.ndarray, xi: float = 0.01) -> np.ndarray:
        """Probability of Improvement: P(f(x) < f_best - ξ)"""
        if len(self.X_observed) == 0:
            return np.ones(X.shape[0])

        mu, sigma = self.gp.predict(X)
        f_best = np.min(self.y_observed)

        Z = (f_best - mu - xi) / np.maximum(sigma, 1e-12)
        return np.where(sigma > 1e-12, norm.cdf(Z), 0.0)

    def optimize(
        self, n_iterations: int = 50, n_initial: int = 5
    ) -> Tuple[np.ndarray, float]:
        """
        Run Bayesian optimization; n_iterations counts all objective calls

        Observations are used as they are, so scale the objective to roughly zero
        mean and the kernel's variance.
        """

        # Initial random sampling
        for _ in range(n_initial):
            x = np.array([np.random.uniform(low, high) for low, high in self.bounds])
            y = self.objective(x)
            self.X_observed.append(x)
            self.y_observed.append(y)

        # Convert to arrays and fit GP
        X_obs = np.array(self.X_observed)
        y_obs = np.array(self.y_observed)
        self.gp.fit(X_obs, y_obs)

        # Optimization loop
        for _ in range(n_iterations - n_initial):
            # Generate candidate points
            X_candidates = self._generate_candidates(1000)

            # Compute acquisition function
            if self.acquisition == "ei":
                acquisition_values = self.expected_improvement(X_candidates)
            elif self.acquisition == "ucb":
                acquisition_values = self.upper_confidence_bound(X_candidates)
            elif self.acquisition == "pi":
                acquisition_values = self.probability_of_improvement(X_candidates)
            else:
                raise ValueError(f"Unknown acquisition function: {self.acquisition}")

            # Select best candidate
            best_idx = np.argmax(acquisition_values)
            x_next = X_candidates[best_idx]

            # Evaluate objective
            y_next = self.objective(x_next)

            # Update observations
            self.X_observed.append(x_next)
            self.y_observed.append(y_next)

            # Refit GP
            X_obs = np.array(self.X_observed)
            y_obs = np.array(self.y_observed)
            self.gp.fit(X_obs, y_obs)

        # Return best found
        best_idx = np.argmin(self.y_observed)
        return self.X_observed[best_idx], self.y_observed[best_idx]

    def _generate_candidates(self, n_candidates: int) -> np.ndarray:
        """Generate random candidate points within bounds"""
        candidates = np.zeros((n_candidates, len(self.bounds)))
        for i, (low, high) in enumerate(self.bounds):
            candidates[:, i] = np.random.uniform(low, high, n_candidates)
        return candidates
