"""Single-Gaussian and Gaussian-mixture training and sampling."""

import logging
import math
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .config import choice, count, number
from .flow_matching import FlowMatchingPreconditioner, integrate, interpolate
from .preconditioners import AffinePreconditioner
from .runtime import (
    Runtime,
    fingerprint,
    fit,
    load_checkpoint,
    restore_model,
    save_checkpoint,
    save_config,
)

logger = logging.getLogger(__name__)


class GaussianTarget:
    """A single Gaussian or a finite mixture with two-dimensional components."""

    def __init__(
        self, settings: dict, device: torch.device, *, single: bool = False
    ) -> None:
        self.single = single
        weights = torch.tensor(settings["weights"], dtype=torch.float32, device=device)
        if (
            weights.ndim != 1
            or not weights.numel()
            or not torch.isfinite(weights).all()
        ):
            raise ValueError(
                "target.weights must be a finite list with one weight per component"
            )
        if (weights < 0).any() or not weights.sum() > 0:
            raise ValueError("target.weights must be nonnegative with positive sum")
        components = weights.numel()
        if single != (components == 1):
            raise ValueError(
                "A Gaussian has one component and a mixture has at least two"
            )
        self.weights = weights / weights.sum()

        if "ellipse" in settings:
            ellipse = settings["ellipse"]
            center = torch.tensor(ellipse["center"], device=device)
            radii = torch.tensor(ellipse["radii"], device=device)
            phases = torch.linspace(0, 2 * math.pi, components + 1, device=device)[:-1]
            means = center + radii * torch.stack([phases.cos(), phases.sin()], dim=1)
        elif "line" in settings:
            line = settings["line"]
            angle = number(line, "angle", minimum=-float("inf"))
            axis = torch.tensor([math.cos(angle), math.sin(angle)], device=device)
            offsets = torch.linspace(
                -(components - 1) / 2, (components - 1) / 2, components, device=device
            )
            means = offsets[:, None] * number(line, "spacing", minimum=1e-12) * axis
        else:
            means = torch.tensor(settings["means"], dtype=torch.float32, device=device)
        if means.shape != (components, 2) or not torch.isfinite(means).all():
            raise ValueError(
                "target means must have two finite coordinates per component"
            )

        eigenvalues = torch.tensor(
            settings["eigenvalues"], dtype=torch.float32, device=device
        )
        if (
            eigenvalues.shape != means.shape
            or not torch.isfinite(eigenvalues).all()
            or (eigenvalues <= 0).any()
        ):
            raise ValueError(
                "target.eigenvalues must have two positive variances per component"
            )
        angles = settings["angles"]
        if len(angles) != components or not all(
            math.isfinite(angle) for angle in angles
        ):
            raise ValueError(
                "target.angles must have one finite angle in radians per component"
            )
        covariances = []
        for angle, variances in zip(angles, eigenvalues, strict=True):
            c, s = math.cos(angle), math.sin(angle)
            rotation = means.new_tensor([[c, -s], [s, c]])
            covariances.append(rotation @ torch.diag(variances) @ rotation.T)
        self.means = means
        self.covariances = torch.stack(covariances)
        self.distribution = torch.distributions.MultivariateNormal(
            means[0] if single else means,
            self.covariances[0] if single else self.covariances,
        )

    def sample(self, size: int) -> Tensor:
        points = self.distribution.sample((size,))
        if self.single:
            return points
        labels = torch.multinomial(self.weights, size, replacement=True)
        return points[torch.arange(size, device=points.device), labels]


class VectorField(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(3, width),
            nn.Tanh(),
            nn.Linear(width, width),
            nn.Tanh(),
            nn.Linear(width, 2),
        )

    def forward(self, state: Tensor, time: Tensor) -> Tensor:
        return self.net(torch.cat([state, time.reshape(-1, 1)], dim=1))


def _target(config: dict, runtime: Runtime) -> GaussianTarget:
    return GaussianTarget(
        config["target"], runtime.device, single=config["experiment"] == "gaussian"
    )


def _preconditioner(config: dict, target: GaussianTarget) -> nn.Module | None:
    settings = config["preconditioner"]
    kind = choice(
        settings, "type", {"none", "affine_moments", "whitening", "flow_matching"}
    )
    if kind == "none":
        return None
    if kind == "affine_moments":
        return AffinePreconditioner(target.means[0], learnable=True)
    if kind == "whitening":
        return AffinePreconditioner(torch.zeros_like(target.means[0]))
    solver = choice(settings, "solver", {"euler", "midpoint", "rk4"})
    return FlowMatchingPreconditioner(
        VectorField(count(settings, "width")),
        count(settings, "encode_steps"),
        solver,
        data_at_end=False,
        inverse_steps=count(settings, "decode_steps"),
    )


def _source(size: int, config: dict, runtime: Runtime) -> Tensor:
    return torch.randn(size, 2, device=runtime.device) * number(
        config, "source_std", minimum=1e-12
    )


def _path(config: dict) -> str:
    return choice(config, "path", {"linear", "sine_cosine"})


def _training_preconditioner(
    config: dict,
    runtime: Runtime,
    target: GaussianTarget,
    model: nn.Module,
    resume: Path | None,
) -> Path:
    settings = config["preconditioner"]
    kind = settings["type"]
    directory = Path(config["output_dir"]) / "preconditioner"
    if kind == "whitening":
        if resume is not None:
            raise ValueError("Whitening is fitted in one step")
        checkpoint = directory / "last.pt"
        if checkpoint.exists():
            raise FileExistsError(
                f"Found {checkpoint}. Choose a different --output-dir."
            )
        size = max(
            count(settings, "min_stat_samples", minimum=2),
            count(config["training"], "batch_size") * 50,
        )
        model = AffinePreconditioner.from_whitening(
            target.sample(size), number(settings, "epsilon")
        )
        save_checkpoint(
            checkpoint,
            {
                "experiment": config["experiment"],
                "stage": "preconditioner",
                "preconditioner": kind,
                "model": model.state_dict(),
            },
        )
        save_config(directory, config)
        return checkpoint

    batch_size = count(settings, "batch_size")

    def loss_for_batch(trainable: nn.Module, _batch) -> tuple[Tensor, dict, int]:
        if kind == "affine_moments":
            transformed = trainable(target.sample(batch_size))
            loss = (
                transformed.mean(0).square().sum()
                + (transformed.std(0) - 1).square().sum()
            )
        else:
            data = target.sample(batch_size)
            noise = _source(batch_size, config, runtime)
            time = torch.rand(batch_size, device=runtime.device)
            state, velocity = interpolate(data, noise, time, _path(config))
            loss = F.mse_loss(trainable(state, time), velocity)
        return loss, {}, batch_size

    trainable = model.field if isinstance(model, FlowMatchingPreconditioner) else model
    return fit(
        trainable,
        settings,
        config,
        runtime,
        "preconditioner",
        loss_for_batch,
        resume=resume,
    )


def _load_preconditioner(
    model: nn.Module, path: Path, config: dict, runtime: Runtime
) -> None:
    trainable = model.field if isinstance(model, FlowMatchingPreconditioner) else model
    restore_model(trainable.to(runtime.device), path, config, "preconditioner")
    model.eval()


def _mmd(first: Tensor, second: Tensor, sigma: float) -> float:
    def mean_kernel(left: Tensor, right: Tensor) -> Tensor:
        square_distance = (left[:, None] - right[None]).square().sum(-1)
        return torch.exp(-square_distance / (2 * sigma**2)).mean()

    return (
        mean_kernel(first, first)
        + mean_kernel(second, second)
        - 2 * mean_kernel(first, second)
    ).item()


def train(config: dict, runtime: Runtime, args) -> None:
    if args.stage == "vae":
        raise ValueError("Synthetic experiments do not use a VAE")
    settings = config["training"]
    target = _target(config, runtime)
    model = _preconditioner(config, target)
    preconditioner_checkpoint = args.preconditioner_checkpoint
    if (
        args.stage in {"all", "preconditioner"}
        and model is not None
        and preconditioner_checkpoint is None
    ):
        preconditioner_checkpoint = _training_preconditioner(
            config, runtime, target, model, args.resume
        )
    if args.stage == "preconditioner":
        if model is None or args.preconditioner_checkpoint is not None:
            raise ValueError(
                "Select a preconditioned recipe and train this stage without an input preconditioner"
            )
        return
    dependencies = {
        "target": config["target"],
        "source_std": config["source_std"],
        "path": config["path"],
    }
    if model is not None:
        path = (
            preconditioner_checkpoint
            or Path(config["output_dir"]) / "preconditioner" / "last.pt"
        )
        _load_preconditioner(model, path, config, runtime)
        dependencies["preconditioner"] = fingerprint(path)
    elif preconditioner_checkpoint is not None:
        raise ValueError("This recipe does not use a preconditioner checkpoint")

    width = count(settings, "width")
    batch_size = count(settings, "batch_size")
    vector_field = VectorField(width)
    probability_path = _path(config)
    eval_every = count(settings, "evaluate_every", minimum=0)
    eval_source = reference = None
    if eval_every:
        eval_size = count(settings, "evaluate_samples", minimum=2)
        eval_source = _source(eval_size, config, runtime)
        reference = target.sample(eval_size)
    native_space_metric = target.single and model is not None
    if eval_every and native_space_metric:
        with torch.no_grad():
            reference = model(reference)

    def loss_for_batch(field: nn.Module, _batch) -> tuple[Tensor, dict, int]:
        source = _source(batch_size, config, runtime)
        data = target.sample(batch_size)
        if model is not None:
            with torch.no_grad():
                data = model(data)
        time = torch.rand(batch_size, device=runtime.device)
        state, velocity = interpolate(source, data, time, probability_path)
        return F.mse_loss(field(state, time), velocity), {}, batch_size

    def evaluate(field: nn.Module, index: int) -> dict[str, float]:
        if not eval_every or ((index - 1) % eval_every and index != settings["steps"]):
            return {"mmd": float("nan")}
        sampling = config["sampling"]
        generated = integrate(field, eval_source, sampling["steps"], sampling["solver"])
        if model is not None and not native_space_metric:
            generated = model.inverse(generated)
        return {
            "mmd": _mmd(
                generated, reference, number(settings, "mmd_bandwidth", minimum=1e-12)
            )
        }

    checkpoint = fit(
        vector_field,
        settings,
        config,
        runtime,
        "flow",
        loss_for_batch,
        resume=args.resume,
        evaluate=evaluate if eval_every else None,
        dependencies=dependencies,
    )
    logger.info("Saved %s", checkpoint)


def _plot(
    path: Path,
    target: Tensor,
    source: Tensor | None = None,
    generated: Tensor | None = None,
    transformed: Tensor | None = None,
) -> None:
    from matplotlib.figure import Figure

    figure = Figure(figsize=(6.5, 5.5), layout="constrained")
    axes = figure.subplots()
    if source is not None:
        x, y = source.cpu().numpy().T
        axes.scatter(x, y, s=7, alpha=0.35, label="Source", color="#4d8aaf")
    x, y = target.cpu().numpy().T
    axes.scatter(x, y, s=9, alpha=0.5, label="Target", color="#35805c")
    if transformed is not None:
        x, y = transformed.cpu().numpy().T
        axes.scatter(
            x,
            y,
            s=9,
            alpha=0.38,
            label="Preconditioned target",
            color="#66508e",
            marker="^",
        )
    if generated is not None:
        x, y = generated.cpu().numpy().T
        axes.scatter(
            x,
            y,
            s=12,
            alpha=0.55,
            label="Generated",
            facecolors="none",
            edgecolors="#bd583e",
        )
    axes.set(xlabel="x", ylabel="y", aspect="equal")
    axes.legend(frameon=False)
    figure.savefig(path, dpi=170)


def prepare(config: dict, runtime: Runtime, args) -> None:
    directory = Path(config["output_dir"])
    directory.mkdir(parents=True, exist_ok=True)
    points = _target(config, runtime).sample(args.num_samples)
    np.save(directory / "target.npy", points.cpu().numpy())
    if args.plot:
        _plot(directory / "target.png", points)


@torch.no_grad()
def sample(config: dict, runtime: Runtime, args) -> None:
    target = _target(config, runtime)
    preconditioner = _preconditioner(config, target)
    state = load_checkpoint(args.checkpoint, config, "flow")
    if any(
        state["dependencies"][key] != config[key]
        for key in ("target", "source_std", "path")
    ):
        raise ValueError(
            "The target distribution or source settings differ from training"
        )
    field = VectorField(count(config["training"], "width")).to(runtime.device).eval()
    field.load_state_dict(state["model"])
    if preconditioner is not None:
        path = (
            args.preconditioner_checkpoint
            or args.checkpoint.parent.parent / "preconditioner" / "last.pt"
        )
        _load_preconditioner(preconditioner, path, config, runtime)
        if state["dependencies"]["preconditioner"] != fingerprint(path):
            raise ValueError(
                "The generator was trained with a different preconditioner checkpoint"
            )
    elif args.preconditioner_checkpoint is not None:
        raise ValueError("This recipe does not use a preconditioner checkpoint")
    if (
        isinstance(preconditioner, FlowMatchingPreconditioner)
        and args.preconditioner_steps is not None
    ):
        preconditioner.inverse_steps = args.preconditioner_steps
    sources, samples = [], []
    for offset in range(0, args.num_samples, args.batch_size):
        source = _source(
            min(args.batch_size, args.num_samples - offset), config, runtime
        )
        generated = integrate(field, source, args.steps, args.solver)
        if preconditioner is not None:
            generated = preconditioner.inverse(generated)
        sources.append(source.cpu())
        samples.append(generated.cpu())
    output = Path(config["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    generated = torch.cat(samples)
    np.save(output / "samples.npy", generated.numpy())
    if args.plot:
        reference = target.sample(args.num_samples)
        transformed = preconditioner(reference) if preconditioner is not None else None
        _plot(
            output / "samples.png",
            reference,
            torch.cat(sources),
            generated,
            transformed,
        )
