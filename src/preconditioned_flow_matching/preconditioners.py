"""Affine and conditional RealNVP maps used by the released experiments."""

import math

import torch
from torch import Tensor, nn


class AffinePreconditioner(nn.Module):
    """Map rows x to (x - center) Aᵀ + bias and solve the inverse system."""

    def __init__(self, center: Tensor, *, learnable: bool = False) -> None:
        super().__init__()
        self.register_buffer("center", center.detach().clone())
        matrix = torch.eye(center.numel(), device=center.device, dtype=center.dtype)
        bias = torch.zeros_like(center)
        if learnable:
            self.matrix = nn.Parameter(matrix)
            self.bias = nn.Parameter(bias)
        else:
            self.register_buffer("matrix", matrix)
            self.register_buffer("bias", bias)

    def forward(self, data: Tensor) -> Tensor:
        return (self.matrix @ (data - self.center).T).T + self.bias

    def inverse(self, latent: Tensor) -> Tensor:
        return torch.linalg.solve(self.matrix, (latent - self.bias).T).T + self.center

    @classmethod
    def from_whitening(cls, samples: Tensor, epsilon: float = 1e-6):
        """Estimate global ZCA whitening from an [N, D] sample."""
        mean = samples.mean(0)
        centered = samples - mean
        covariance = (centered.T @ centered) / (samples.shape[0] - 1)
        eigenvalues, basis = torch.linalg.eigh(covariance)
        matrix = basis @ torch.diag(1.0 / torch.sqrt(eigenvalues + epsilon)) @ basis.T
        result = cls(torch.zeros_like(mean))
        result.matrix.copy_(matrix)
        result.bias.copy_(-mean @ matrix.T)
        return result


class _ScaleAndShift(nn.Module):
    def __init__(self, dimension: int, classes: int, width: int, depth: int) -> None:
        super().__init__()
        self.embed = nn.Embedding(classes, 64)
        layers = [nn.Linear(dimension + 64, width), nn.ReLU(inplace=True)]
        for _ in range(depth - 1):
            layers.extend([nn.Linear(width, width), nn.ReLU(inplace=True)])
        self.net = nn.Sequential(*layers)
        self.out = nn.Linear(width, 2 * dimension)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, masked: Tensor, labels: Tensor) -> tuple[Tensor, Tensor]:
        features = self.net(torch.cat([masked, self.embed(labels)], dim=1))
        scale, shift = self.out(features).chunk(2, dim=1)
        return scale.tanh(), shift


class _Coupling(nn.Module):
    def __init__(self, mask: Tensor, classes: int, width: int, depth: int) -> None:
        super().__init__()
        self.register_buffer("mask", mask[None])
        self.st_net = _ScaleAndShift(mask.numel(), classes, width, depth)

    def forward(
        self, value: Tensor, labels: Tensor, *, reverse: bool = False
    ) -> tuple[Tensor, Tensor]:
        masked = value * self.mask
        selected = 1 - self.mask
        scale, shift = self.st_net(masked, labels)
        scale, shift = scale * selected, shift * selected
        if reverse:
            return masked + selected * ((value - shift) * (-scale).exp()), -scale.sum(1)
        return masked + selected * (value * scale.exp() + shift), scale.sum(1)


class NormalizingFlowPreconditioner(nn.Module):
    """Conditional RealNVP for [batch, dimension] latents and integer class labels."""

    def __init__(
        self,
        dimension: int,
        classes: int = 10,
        width: int = 256,
        layers: int = 8,
        depth: int = 2,
    ) -> None:
        super().__init__()
        self.dimension = dimension
        mask = torch.zeros(dimension)
        mask[::2] = 1
        self.layers = nn.ModuleList(
            [
                _Coupling(mask if index % 2 == 0 else 1 - mask, classes, width, depth)
                for index in range(layers)
            ]
        )

    def forward(self, data: Tensor, labels: Tensor) -> tuple[Tensor, Tensor]:
        """Return the Gaussianized latents and per-sample log Jacobian determinants."""
        return self._transform(data, labels, reverse=False)

    def inverse(self, latent: Tensor, labels: Tensor) -> tuple[Tensor, Tensor]:
        """Return decoded latents and log determinants of the inverse map."""
        return self._transform(latent, labels, reverse=True)

    def _transform(
        self, value: Tensor, labels: Tensor, reverse: bool
    ) -> tuple[Tensor, Tensor]:
        log_det = value.new_zeros(value.shape[0])
        layers = reversed(self.layers) if reverse else self.layers
        for layer in layers:
            value, increment = layer(value, labels, reverse=reverse)
            log_det = log_det + increment
        return value, log_det


def gaussian_negative_log_likelihood(latent: Tensor, log_det: Tensor) -> Tensor:
    """Mean negative log likelihood under a standard Gaussian base density."""
    constant = 0.5 * latent.shape[1] * math.log(2 * math.pi)
    return (0.5 * latent.square().sum(1) + constant - log_det).mean()
