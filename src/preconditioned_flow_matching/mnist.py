"""Class-conditioned flow matching in the MNIST VAE latent space."""

import logging
import math
from functools import partial
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.data import ConcatDataset, TensorDataset
from torchvision.datasets import MNIST
from torchvision.transforms import ToTensor

from .config import choice, count, number
from .flow_matching import FlowMatchingPreconditioner, integrate, interpolate
from .image_output import save_samples
from .mnist_vae import MNISTVariationalAutoencoder, PerceptualLoss
from .preconditioners import (
    NormalizingFlowPreconditioner,
    gaussian_negative_log_likelihood,
)
from .runtime import (
    Runtime,
    fingerprint,
    fit,
    load_checkpoint,
    restore_model,
    save_checkpoint,
)

logger = logging.getLogger(__name__)
NUM_CLASSES = 10


class ConditionalVectorField(nn.Module):
    """A seven-convolution field on 8×8 latent maps with time and class features."""

    def __init__(self, dimension: int, width: int, time_frequencies: int) -> None:
        super().__init__()
        if dimension not in {32, 64}:
            raise ValueError(
                "The MNIST vector field supports latent dimensions 32 and 64"
            )
        self.height = dimension // 8
        self.time_frequencies = time_frequencies
        self.time_proj = nn.Sequential(
            nn.Linear(1 + 2 * time_frequencies, 128),
            nn.SiLU(),
            nn.Linear(128, 64),
            nn.SiLU(),
            nn.Linear(64, 32),
        )
        self.label_proj = nn.Sequential(
            nn.Linear(NUM_CLASSES, 128),
            nn.SiLU(),
            nn.Linear(128, 64),
            nn.SiLU(),
            nn.Linear(64, 32),
        )
        self.conv = nn.Sequential(
            nn.Conv2d(65, width, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(width, width, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(width, width, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(width, width, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(width, width // 2, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(width // 2, width // 4, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(width // 4, 1, 1),
        )

    def forward(self, state: Tensor, time: Tensor, labels: Tensor) -> Tensor:
        times = time[:, None]
        frequencies = (
            2.0
            ** torch.arange(self.time_frequencies, device=time.device, dtype=time.dtype)
        ) * math.pi
        phase = times * frequencies
        time_features = self.time_proj(
            torch.cat([times, phase.sin(), phase.cos()], dim=1)
        )
        label_features = self.label_proj(F.one_hot(labels, NUM_CLASSES).to(state.dtype))
        time_map = time_features[:, :, None, None].expand(-1, -1, self.height, 8)
        label_map = label_features[:, :, None, None].expand_as(time_map)
        latent_map = state.reshape(-1, 1, self.height, 8)
        return self.conv(torch.cat([latent_map, time_map, label_map], dim=1)).flatten(1)


def _field(config: dict, stage: str) -> ConditionalVectorField:
    settings = config["training" if stage == "flow" else stage]
    return ConditionalVectorField(
        count(config["vae"], "latent_dim"),
        count(settings, "width", minimum=4),
        count(settings, "time_frequencies"),
    )


def _vae(config: dict) -> MNISTVariationalAutoencoder:
    settings = config["vae"]
    base = count(settings, "base_channels", minimum=8)
    dropout = number(settings, "dropout")
    if base % 8 or dropout >= 1:
        raise ValueError(
            "VAE base_channels must be divisible by 8 and dropout must be below 1"
        )
    return MNISTVariationalAutoencoder(
        latent_dim=count(settings, "latent_dim"),
        base_channels=base,
        n_res_blocks=count(settings, "residual_blocks"),
        dropout=dropout,
    )


def _datasets(config: dict, *, download: bool) -> tuple[MNIST, MNIST]:
    return tuple(
        MNIST(config["data_dir"], train=train, transform=ToTensor(), download=download)
        for train in (True, False)
    )


def prepare(config: dict, _runtime: Runtime, _args) -> None:
    train_set, test_set = _datasets(config, download=True)
    logger.info(
        "MNIST data prepared (%d training, %d test images)",
        len(train_set),
        len(test_set),
    )


def _train_vae(
    config: dict, runtime: Runtime, train_set, test_set, resume: Path | None
) -> Path:
    settings = config["vae"]
    batch_size = count(settings, "batch_size")
    workers = count(settings, "workers", minimum=0)
    train_loader = runtime.loader(
        train_set, batch_size, workers, drop_last=True, shuffle=True
    )
    test_loader = runtime.loader(test_set, batch_size, workers)
    model = _vae(config)
    beta = number(settings, "kl_weight")
    perceptual_weight = number(settings, "perceptual_weight")
    perceptual = None
    if perceptual_weight:
        if not runtime.primary:
            runtime.barrier()
        perceptual = PerceptualLoss().to(runtime.device)
        if runtime.primary:
            runtime.barrier()

    def loss_for_batch(model: nn.Module, batch) -> tuple[Tensor, dict, int]:
        images = batch[0].to(runtime.device, non_blocking=True)
        reconstruction, mean, log_variance = model(images)
        mse = F.mse_loss(reconstruction, images)
        kl = (
            -0.5
            * (1 + log_variance - mean.square() - log_variance.exp()).sum(dim=1).mean()
        )
        features = (
            perceptual(reconstruction, images)
            if perceptual is not None
            else mse.new_zeros(())
        )
        loss = mse + perceptual_weight * features + beta * kl
        return (
            loss,
            {"reconstruction_mse": mse.detach().item(), "kl": kl.detach().item()},
            len(images),
        )

    def evaluate(model: nn.Module, _epoch: int) -> dict[str, float]:
        reconstruction_sum = 0.0
        total = 0
        for batch in test_loader:
            _, metrics, size = loss_for_batch(model, batch)
            reconstruction_sum += metrics["reconstruction_mse"] * size
            total += size
        return runtime.means(
            {"validation_reconstruction_mse": reconstruction_sum}, total
        )

    return fit(
        model,
        settings,
        config,
        runtime,
        "vae",
        loss_for_batch,
        loader=train_loader,
        resume=resume,
        evaluate=evaluate,
        best_metric="validation_reconstruction_mse",
    )


@torch.no_grad()
def _latents(model: MNISTVariationalAutoencoder, images: Tensor, source: str) -> Tensor:
    mean, log_variance = model.encode(images)
    return model.reparameterize(mean, log_variance) if source == "posterior" else mean


def _normalizing_flow(config: dict) -> NormalizingFlowPreconditioner:
    settings = config["preconditioner"]
    return NormalizingFlowPreconditioner(
        count(config["vae"], "latent_dim"),
        NUM_CLASSES,
        count(settings, "width"),
        count(settings, "coupling_layers", minimum=2),
        count(settings, "hidden_layers"),
    )


def _flow_preconditioner(config: dict, field: nn.Module) -> FlowMatchingPreconditioner:
    settings = config["preconditioner"]
    solvers = {"euler", "midpoint", "rk4"}
    return FlowMatchingPreconditioner(
        field,
        count(settings, "encode_steps"),
        choice(settings, "encode_solver", solvers),
        data_at_end=True,
        inverse_solver=choice(settings, "decode_solver", solvers),
        inverse_steps=count(settings, "decode_steps"),
    )


def _train_normalizing_flow(
    config: dict,
    runtime: Runtime,
    dataset,
    vae: nn.Module,
    source: str,
    resume: Path | None,
    dependencies: dict,
) -> Path:
    settings = config["preconditioner"]
    loader = runtime.loader(
        dataset,
        count(settings, "batch_size"),
        count(settings, "workers", minimum=0),
        shuffle=True,
        drop_last=True,
        partition_drop_last=True,
    )

    def loss_for_batch(model: nn.Module, batch) -> tuple[Tensor, dict, int]:
        images, labels = (
            value.to(runtime.device, non_blocking=True) for value in batch
        )
        latent = _latents(vae, images, source)
        transformed, log_det = model(latent, labels)
        return gaussian_negative_log_likelihood(transformed, log_det), {}, len(images)

    return fit(
        _normalizing_flow(config),
        settings,
        config,
        runtime,
        "preconditioner",
        loss_for_batch,
        loader=loader,
        resume=resume,
        dependencies=dependencies,
    )


@torch.no_grad()
def _transformed_latents(
    config: dict,
    runtime: Runtime,
    dataset,
    vae: nn.Module,
    preconditioner: FlowMatchingPreconditioner,
    source: str,
    dependencies: dict,
) -> TensorDataset:
    path = Path(config["output_dir"]) / "flow" / "preconditioned_latents.pt"
    metadata = {
        **dependencies,
        "encode_steps": preconditioner.steps,
        "encode_solver": preconditioner.solver,
        "source": source,
        "seed": config["seed"],
        "size": len(dataset),
    }
    if runtime.primary:
        cached = (
            torch.load(path, map_location="cpu", weights_only=True)
            if path.exists()
            else None
        )
        if cached is None or cached.get("metadata") != metadata:
            settings = config["preconditioner"]
            loader = runtime.loader(
                dataset,
                count(settings, "encoding_batch_size"),
                count(settings, "workers", minimum=0),
                partition=False,
            )
            latents, labels = [], []
            logger.info("Encoding MNIST latents with the learned flow")
            for images, digits in loader:
                latent = _latents(
                    vae, images.to(runtime.device, non_blocking=True), source
                )
                latents.append(preconditioner(latent, digits.to(runtime.device)).cpu())
                labels.append(digits)
            save_checkpoint(
                path,
                {
                    "values": torch.cat(latents),
                    "labels": torch.cat(labels),
                    "metadata": metadata,
                },
            )
    runtime.barrier()
    cached = torch.load(path, map_location="cpu", weights_only=True)
    return TensorDataset(cached["values"], cached["labels"])


def _train_field(
    config: dict,
    runtime: Runtime,
    dataset,
    vae: nn.Module,
    source: str,
    stage: str,
    resume: Path | None,
    dependencies: dict,
    preconditioner: nn.Module | None = None,
) -> Path:
    settings = config["training" if stage == "flow" else stage]
    precomputed = isinstance(preconditioner, FlowMatchingPreconditioner)
    if precomputed:
        dataset = _transformed_latents(
            config, runtime, dataset, vae, preconditioner, source, dependencies
        )
    loader = runtime.loader(
        dataset,
        count(settings, "batch_size"),
        count(settings, "workers", minimum=0),
        shuffle=True,
        drop_last=True,
    )
    time_distribution = torch.distributions.Beta(
        torch.tensor(
            number(settings, "time_alpha", minimum=1e-12), device=runtime.device
        ),
        torch.tensor(
            number(settings, "time_beta", minimum=1e-12), device=runtime.device
        ),
    )
    late_weight = number(settings, "late_time_weight")
    late_threshold = number(settings, "late_time_threshold")
    if late_threshold > 1:
        raise ValueError("late_time_threshold must be between zero and one")

    def loss_for_batch(model: nn.Module, batch) -> tuple[Tensor, dict, int]:
        values, labels = (
            value.to(runtime.device, non_blocking=True) for value in batch
        )
        with torch.no_grad():
            target = values if precomputed else _latents(vae, values, source)
            if isinstance(preconditioner, NormalizingFlowPreconditioner):
                target, _ = preconditioner(target, labels)
        noise = torch.randn_like(target)
        time = time_distribution.sample((len(target),))
        state, velocity = interpolate(noise, target, time, "sine_cosine")
        loss = (model(state, time, labels) - velocity).square().mean(1)
        if late_weight != 1:
            loss = loss * torch.where(time >= late_threshold, late_weight, 1.0)
        return loss.mean(), {}, len(target)

    return fit(
        _field(config, stage),
        settings,
        config,
        runtime,
        stage,
        loss_for_batch,
        loader=loader,
        resume=resume,
        dependencies=dependencies,
        best_metric="loss" if stage == "preconditioner" else None,
    )


def train(config: dict, runtime: Runtime, args) -> None:
    kind = choice(
        config["preconditioner"], "type", {"none", "flow_matching", "normalizing_flow"}
    )
    source = choice(config["data"], "latent_source", {"mu", "posterior"})
    train_set, test_set = _datasets(config, download=False)
    directory = Path(config["output_dir"])
    vae_path = args.vae_checkpoint or directory / "vae" / "best.pt"
    if args.stage == "vae" or (
        args.stage == "all" and args.vae_checkpoint is None and not vae_path.exists()
    ):
        vae_path = _train_vae(config, runtime, train_set, test_set, args.resume)
    if args.stage == "vae":
        return

    vae = restore_model(_vae(config).to(runtime.device), vae_path, config, "vae")
    dependencies = {"vae": fingerprint(vae_path), "latent_source": source}
    full_set = ConcatDataset([train_set, test_set])
    preconditioner_path = args.preconditioner_checkpoint
    if (
        args.stage in {"all", "preconditioner"}
        and kind != "none"
        and preconditioner_path is None
    ):
        if kind == "normalizing_flow":
            preconditioner_path = _train_normalizing_flow(
                config,
                runtime,
                full_set,
                vae,
                source,
                args.resume,
                dependencies,
            )
        else:
            preconditioner_path = _train_field(
                config,
                runtime,
                full_set,
                vae,
                source,
                "preconditioner",
                args.resume,
                dependencies,
            )
    if args.stage == "preconditioner":
        if kind == "none" or args.preconditioner_checkpoint is not None:
            raise ValueError(
                "Select a preconditioned recipe and train this stage without an input preconditioner"
            )
        return

    preconditioner = None
    if kind != "none":
        name = "best.pt" if kind == "flow_matching" else "last.pt"
        path = preconditioner_path or directory / "preconditioner" / name
        preconditioner = _load_preconditioner(config, runtime, kind, path, dependencies)
        dependencies["preconditioner"] = fingerprint(path)
        if isinstance(preconditioner, FlowMatchingPreconditioner):
            dependencies["encoding"] = {
                "steps": preconditioner.steps,
                "solver": preconditioner.solver,
                "batch_size": config["preconditioner"]["encoding_batch_size"],
            }
    elif preconditioner_path is not None:
        raise ValueError("This recipe does not use a preconditioner checkpoint")
    _train_field(
        config,
        runtime,
        full_set,
        vae,
        source,
        "flow",
        args.resume,
        dependencies,
        preconditioner,
    )


def _load_preconditioner(
    config: dict, runtime: Runtime, kind: str, path: Path, dependencies: dict
) -> nn.Module:
    state = load_checkpoint(path, config, "preconditioner")
    if state["dependencies"] != dependencies:
        raise ValueError(
            "The preconditioner was trained with a different VAE or latent source"
        )
    if kind == "normalizing_flow":
        model = _normalizing_flow(config).to(runtime.device)
        model.load_state_dict(state["model"])
    else:
        field = _field(config, "preconditioner").to(runtime.device)
        field.load_state_dict(state["ema"] or state["model"], strict=True)
        model = _flow_preconditioner(config, field)
    return model.eval()


@torch.no_grad()
def sample(config: dict, runtime: Runtime, args) -> None:
    kind = choice(
        config["preconditioner"], "type", {"none", "flow_matching", "normalizing_flow"}
    )
    source = choice(config["data"], "latent_source", {"mu", "posterior"})
    directory = args.checkpoint.parent.parent
    vae_path = args.vae_checkpoint or directory / "vae" / "best.pt"
    vae = restore_model(_vae(config).to(runtime.device), vae_path, config, "vae")
    dependencies = {"vae": fingerprint(vae_path), "latent_source": source}
    field = _field(config, "flow").to(runtime.device).eval()
    state = load_checkpoint(args.checkpoint, config, "flow")
    field.load_state_dict(state["ema"] or state["model"], strict=True)

    preconditioner = None
    if kind != "none":
        name = "best.pt" if kind == "flow_matching" else "last.pt"
        path = args.preconditioner_checkpoint or directory / "preconditioner" / name
        preconditioner = _load_preconditioner(config, runtime, kind, path, dependencies)
        dependencies["preconditioner"] = fingerprint(path)
    elif args.preconditioner_checkpoint is not None:
        raise ValueError("This recipe does not use a preconditioner checkpoint")
    if any(state["dependencies"][key] != value for key, value in dependencies.items()):
        raise ValueError(
            "The generator was trained with different VAE or preconditioner weights"
        )
    if (
        isinstance(preconditioner, FlowMatchingPreconditioner)
        and args.preconditioner_steps is not None
    ):
        preconditioner.inverse_steps = args.preconditioner_steps

    classes = torch.arange(NUM_CLASSES, device=runtime.device)
    if args.label is None:
        whole, remainder = divmod(args.num_samples, NUM_CLASSES)
        digits = classes.repeat_interleave(whole + (classes < remainder).long())
    else:
        digits = torch.full(
            (args.num_samples,), args.label, dtype=torch.long, device=runtime.device
        )

    def batches():
        for labels in digits.split(args.batch_size):
            noise = torch.randn(len(labels), vae.latent_dim, device=runtime.device)
            latent = integrate(
                partial(field, labels=labels), noise, args.steps, args.solver
            )
            if isinstance(preconditioner, NormalizingFlowPreconditioner):
                latent, _ = preconditioner.inverse(latent, labels)
            elif preconditioner is not None:
                latent = preconditioner.inverse(latent, labels)
            yield vae.decode(latent)

    save_samples(
        batches(),
        Path(config["output_dir"]),
        columns=count(config["sampling"], "grid_columns"),
    )
