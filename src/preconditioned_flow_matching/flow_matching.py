"""Probability paths and fixed-step integration for flow matching."""

import math
from collections.abc import Callable

import torch
from torch import Tensor, nn

EVALUATIONS_PER_STEP = {
    "euler": 1,
    "midpoint": 2,
    "rk4": 4,
    "sine_cosine_rk4": 4,
    "endpoint_euler": 1,
    "archive_midpoint": 2,
}


def interpolate(
    source: Tensor, target: Tensor, time: Tensor, path: str = "linear"
) -> tuple[Tensor, Tensor]:
    """Return the interpolated state and its time derivative.

    Endpoints have shape [batch, ...]. Time contains one scalar per endpoint pair.
    """
    t = time.reshape(-1, *([1] * (source.ndim - 1)))
    if path == "linear":
        return (1 - t) * source + t * target, target - source
    if path == "sine_cosine":
        angle = (math.pi / 2) * t
        s, c = angle.sin(), angle.cos()
        return s * target + c * source, (math.pi / 2) * (c * target - s * source)
    raise ValueError(f"Unknown probability path {path!r}")


@torch.no_grad()
def integrate(
    field: Callable[[Tensor, Tensor], Tensor],
    state: Tensor,
    steps: int,
    solver: str = "euler",
    *,
    reverse: bool = False,
) -> Tensor:
    """Integrate a batch with a field called as field(state, time).

    `endpoint_euler` retains the synthetic experiments' inclusive time grid.
    `archive_midpoint` retains the image archive's reverse-time grid.
    `sine_cosine_rk4` evaluates each RK4 stage along the MNIST interpolation.
    """
    if steps < 1 or (solver == "endpoint_euler" and steps < 2):
        raise ValueError(f"Too few integration steps for {solver}")
    if solver not in EVALUATIONS_PER_STEP:
        raise ValueError(f"Unknown sampling solver {solver!r}")
    if solver == "sine_cosine_rk4" and reverse:
        raise ValueError(
            "The sine/cosine RK4 sampler is defined in the forward direction"
        )

    step_size = (1.0 / (steps - 1)) if solver == "endpoint_euler" else (1.0 / steps)
    delta = -step_size if reverse else step_size
    start = 1.0 if reverse else 0.0
    time_grid = None
    if solver == "endpoint_euler":
        time_grid = torch.linspace(start, 1.0 - start, steps, device=state.device)
        delta = time_grid[1] - time_grid[0]
    endpoint = torch.randn_like(state) if solver == "sine_cosine_rk4" else None

    def velocity(x: Tensor, t: Tensor) -> Tensor:
        if endpoint is not None:
            x, _ = interpolate(x, endpoint, t, "sine_cosine")
        return field(x, t)

    for index in range(steps):
        if time_grid is not None:
            t = time_grid[index].expand(state.shape[0])
        elif reverse and solver == "archive_midpoint":
            t = state.new_full((state.shape[0],), (steps - 1 - index) * step_size)
        else:
            t = state.new_full((state.shape[0],), start + index * delta)
        k1 = velocity(state, t)
        if solver in {"euler", "endpoint_euler"}:
            state = state + delta * k1
            continue
        midpoint = t + 0.5 * delta
        if solver in {"rk4", "sine_cosine_rk4"}:
            midpoint = state.new_full((state.shape[0],), start + (index + 0.5) * delta)
        k2 = velocity(state + 0.5 * delta * k1, midpoint)
        if solver in {"midpoint", "archive_midpoint"}:
            state = state + delta * k2
            continue
        k3 = velocity(state + 0.5 * delta * k2, midpoint)
        end = state.new_full((state.shape[0],), start + (index + 1) * delta)
        k4 = velocity(state + delta * k3, end)
        state = state + (delta / 6) * (k1 + 2 * k2 + 2 * k3 + k4)
    return state


class FlowMatchingPreconditioner(nn.Module):
    """Integrate a learned field from data to noise and back.

    Set `data_at_end` for a field trained with the data endpoint at time one.
    Fields may take class labels as a third positional argument.
    """

    def __init__(
        self,
        field: nn.Module,
        steps: int,
        solver: str,
        *,
        data_at_end: bool,
        inverse_solver: str | None = None,
        inverse_steps: int | None = None,
    ) -> None:
        super().__init__()
        self.field = field
        self.steps = steps
        self.solver = solver
        self.data_at_end = data_at_end
        self.inverse_solver = inverse_solver or solver
        self.inverse_steps = steps if inverse_steps is None else inverse_steps

    def forward(self, data: Tensor, labels: Tensor | None = None) -> Tensor:
        """Map a batch of data into the preconditioned space."""
        return integrate(
            lambda x, t: self._velocity(x, t, labels),
            data,
            self.steps,
            self.solver,
            reverse=self.data_at_end,
        )

    def inverse(self, latent: Tensor, labels: Tensor | None = None) -> Tensor:
        """Map preconditioned samples back into data space."""
        return integrate(
            lambda x, t: self._velocity(x, t, labels),
            latent,
            self.inverse_steps,
            self.inverse_solver,
            reverse=not self.data_at_end,
        )

    def _velocity(self, state: Tensor, time: Tensor, labels: Tensor | None) -> Tensor:
        if labels is None:
            return self.field(state, time)
        return self.field(state, time, labels)
