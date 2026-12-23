"""
Diffusion Models

DDPM training and ancestral sampling, DDIM, classifier and classifier-free
guidance, and the continuous-time (variance-exploding SDE) view. Requires PyTorch.

Networks are passed in. A noise model is called as model(x, t) with x of any shape
(batch, ...) and t a batch of integer timesteps, and returns an array shaped like x.
Run the file to train a small network on a two-peaked 1-D distribution.
"""

from typing import Callable, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def expand(values: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    """Reshape a batch of scalars so that it broadcasts against `like`"""
    return values.reshape(-1, *([1] * (like.dim() - 1)))


class DDPM:
    """Denoising Diffusion Probabilistic Models"""

    def __init__(
        self,
        model: Callable,
        T: int = 1000,
        beta_start: float = 0.0001,
        beta_end: float = 0.02,
        device: str = "cpu",
    ):
        self.model = model
        self.T = T
        self.device = device

        # Linear variance schedule. Index 0 is the first noising step.
        self.betas = torch.linspace(beta_start, beta_end, T, device=device)
        self.alphas = 1 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        alphas_cumprod_prev = torch.cat(
            [torch.ones(1, device=device), self.alphas_cumprod[:-1]]
        )

        # Variance of q(x_{t-1} | x_t, x_0)
        self.posterior_variance = (
            self.betas * (1 - alphas_cumprod_prev) / (1 - self.alphas_cumprod)
        )

    def q_sample(
        self, x_0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor
    ) -> torch.Tensor:
        """
        Forward diffusion process
        q(x_t | x_0) = N(x_t; √ᾱ_t x_0, (1 - ᾱ_t)I)
        """
        alpha_bar = expand(self.alphas_cumprod[t], x_0)
        return torch.sqrt(alpha_bar) * x_0 + torch.sqrt(1 - alpha_bar) * noise

    def loss(self, x_0: torch.Tensor) -> torch.Tensor:
        """
        Simplified loss: E_t,ε[||ε - ε_θ(x_t, t)||²], averaged over dimensions
        """
        t = torch.randint(0, self.T, (x_0.shape[0],), device=x_0.device)
        noise = torch.randn_like(x_0)
        return F.mse_loss(self.model(self.q_sample(x_0, t, noise), t), noise)

    def p_step(self, x_t: torch.Tensor, t: int, epsilon: torch.Tensor) -> torch.Tensor:
        """Sample x_{t-1} from p(x_{t-1} | x_t), given a noise prediction"""
        mean = (
            x_t - self.betas[t] / torch.sqrt(1 - self.alphas_cumprod[t]) * epsilon
        ) / torch.sqrt(self.alphas[t])
        if t == 0:
            return mean  # no noise on the last step
        return mean + torch.sqrt(self.posterior_variance[t]) * torch.randn_like(x_t)

    @torch.no_grad()
    def sample(
        self, shape: Tuple[int, ...], predict_noise: Optional[Callable] = None
    ) -> torch.Tensor:
        """Ancestral sampling: T network calls. predict_noise replaces the model."""
        predict_noise = predict_noise or self.model
        x = torch.randn(shape, device=self.device)
        for t in reversed(range(self.T)):
            t_batch = torch.full((shape[0],), t, device=self.device)
            x = self.p_step(x, t, predict_noise(x, t_batch))
        return x

    @torch.no_grad()
    def ddim_sample(
        self, shape: Tuple[int, ...], n_steps: int = 50, eta: float = 0.0
    ) -> torch.Tensor:
        """
        Denoising Diffusion Implicit Models (DDIM) sampling

        Jumps between n_steps of the T timesteps. eta = 0 is deterministic given
        the starting noise.
        """
        timesteps = torch.linspace(0, self.T - 1, n_steps).round().long().tolist()
        x = torch.randn(shape, device=self.device)

        for i in reversed(range(n_steps)):
            t = timesteps[i]
            epsilon = self.model(x, torch.full((shape[0],), t, device=self.device))

            # ᾱ at the previous timestep *of the subsequence*, not at t - 1
            alpha_t = self.alphas_cumprod[t]
            alpha_prev = (
                self.alphas_cumprod[timesteps[i - 1]]
                if i > 0
                else torch.ones_like(alpha_t)
            )

            x_0_pred = (x - torch.sqrt(1 - alpha_t) * epsilon) / torch.sqrt(alpha_t)
            sigma = eta * torch.sqrt(
                (1 - alpha_prev) / (1 - alpha_t) * (1 - alpha_t / alpha_prev)
            )
            x = (
                torch.sqrt(alpha_prev) * x_0_pred
                + torch.sqrt(1 - alpha_prev - sigma**2) * epsilon
                + sigma * torch.randn_like(x)
            )

        return x


class GuidedDiffusion:
    """Classifier and classifier-free guidance"""

    def __init__(self, ddpm: DDPM):
        self.ddpm = ddpm

    def classifier_guided_sample(
        self,
        shape: Tuple[int, ...],
        classifier: Callable,
        class_label: int,
        guidance_scale: float = 1.0,
    ) -> torch.Tensor:
        """
        ε̃ = ε - w √(1 - ᾱ_t) ∇ log p(y | x_t)

        classifier(x, t) returns logits and must be trained on noisy inputs.
        """

        def predict_noise(x, t):
            with torch.enable_grad():
                x_in = x.detach().requires_grad_(True)
                log_probs = F.log_softmax(classifier(x_in, t), dim=-1)
                gradient = torch.autograd.grad(log_probs[:, class_label].sum(), x_in)[0]
            scale = expand(torch.sqrt(1 - self.ddpm.alphas_cumprod[t]), x)
            return self.ddpm.model(x, t) - guidance_scale * scale * gradient

        return self.ddpm.sample(shape, predict_noise)

    def classifier_free_sample(
        self,
        shape: Tuple[int, ...],
        conditioning: torch.Tensor,
        guidance_scale: float = 7.5,
    ) -> torch.Tensor:
        """
        ε̃ = ε(x, ∅) + w (ε(x, c) - ε(x, ∅))

        The model is called as model(x, t, c), with None for the empty condition.
        """

        def predict_noise(x, t):
            cond = self.ddpm.model(x, t, conditioning)
            uncond = self.ddpm.model(x, t, None)
            return uncond + guidance_scale * (cond - uncond)

        return self.ddpm.sample(shape, predict_noise)


class ScoreBasedDiffusion:
    """
    Variance-exploding (VE) SDE: dx = g(t) dw, so x_t = x_0 + σ(t) ε

    σ(t) = σ_min (σ_max/σ_min)^t for t in [0, 1]. score_model(x, t) estimates
    ∇ₓ log p_t(x).
    """

    def __init__(
        self, score_model: Callable, sigma_min: float = 0.01, sigma_max: float = 50.0
    ):
        self.score_model = score_model
        self.sigma_min = sigma_min
        self.ratio = torch.tensor(sigma_max / sigma_min)

    def sigma(self, t: torch.Tensor) -> torch.Tensor:
        return self.sigma_min * self.ratio.to(t.device) ** t

    def g(self, t: torch.Tensor) -> torch.Tensor:
        """Diffusion coefficient: g(t)² = dσ²/dt = 2 σ(t)² log(σ_max/σ_min)"""
        return self.sigma(t) * torch.sqrt(2 * torch.log(self.ratio.to(t.device)))

    def loss(self, x_0: torch.Tensor) -> torch.Tensor:
        """Denoising score matching, weighted by σ²: E||σ s(x_t, t) + ε||²"""
        t = torch.rand(x_0.shape[0], device=x_0.device)
        sigma = expand(self.sigma(t), x_0)
        noise = torch.randn_like(x_0)
        score = self.score_model(x_0 + sigma * noise, t)
        return torch.mean((sigma * score + noise) ** 2)

    @torch.no_grad()
    def sample(
        self, shape: Tuple[int, ...], num_steps: int = 1000, device: str = "cpu"
    ) -> torch.Tensor:
        """Euler-Maruyama on the reverse SDE dx = -g² s(x, t) dt + g dw, t from 1 to 0"""
        x = torch.randn(shape, device=device) * self.sigma(torch.ones(1, device=device))
        dt = 1 / num_steps
        for i in range(num_steps, 0, -1):
            t = torch.full((shape[0],), i / num_steps, device=device)
            g = expand(self.g(t), x)
            x = x + g**2 * self.score_model(x, t) * dt
            x = x + g * dt**0.5 * torch.randn_like(x)
        return x


def demo() -> None:
    """Learn 0.3 N(-2, 0.3²) + 0.7 N(2, 0.3²) from samples"""

    class NoiseModel(nn.Module):
        def __init__(self, T: int):
            super().__init__()
            self.T = T
            self.net = nn.Sequential(
                nn.Linear(17, 128), nn.SiLU(), nn.Linear(128, 128), nn.SiLU()
            )
            self.out = nn.Linear(128, 1)

        def forward(self, x, t):
            phase = t[:, None] / self.T * torch.pi * 2.0 ** torch.arange(8)
            features = torch.cat([x, torch.sin(phase), torch.cos(phase)], dim=1)
            return self.out(self.net(features))

    torch.manual_seed(0)
    model = NoiseModel(1000)
    ddpm = DDPM(model)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    for _ in range(4000):
        side = torch.where(torch.rand(512, 1) < 0.7, 2.0, -2.0)
        loss = ddpm.loss(side + 0.3 * torch.randn(512, 1))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    print("              right mode   mean of |x|   std of |x|")
    print("data (exact)    0.700         2.000         0.300")
    for name, x in [
        ("DDPM, 1000", ddpm.sample((5000, 1))),
        ("DDIM, 50  ", ddpm.ddim_sample((5000, 1), n_steps=50)),
    ]:
        right = (x > 0).float().mean()
        print(
            f"{name}      {right:.3f}         {x.abs().mean():.3f}         {x.abs().std():.3f}"
        )


if __name__ == "__main__":
    demo()
