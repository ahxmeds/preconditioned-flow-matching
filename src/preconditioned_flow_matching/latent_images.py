"""Latent UNet training for LSUN Churches and Oxford Flowers-102."""

import logging
import math
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.data import ConcatDataset, Dataset, TensorDataset
from torchvision import transforms
from torchvision.datasets import Flowers102

from .config import choice, count, number
from .flow_matching import FlowMatchingPreconditioner, integrate, interpolate
from .image_output import save_samples
from .runtime import Runtime, fingerprint, fit, load_checkpoint, save_checkpoint

logger = logging.getLogger(__name__)


class _ChurchImages(Dataset):
    def __init__(self, records, transform) -> None:
        self.records = records
        self.transform = transform

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int):
        return self.transform(self.records[index]["image"].convert("RGB")), 0


def _dataset(config: dict, *, download: bool) -> Dataset:
    settings = config["data"]
    resolution = count(settings, "resolution", minimum=8)
    transform = transforms.Compose(
        [
            transforms.Resize(resolution),
            transforms.CenterCrop(resolution),
            transforms.ToTensor(),
            transforms.Normalize((0.5,) * 3, (0.5,) * 3),
        ]
    )
    if config["experiment"] == "oxford_flowers":
        return ConcatDataset(
            [
                Flowers102(
                    config["data_dir"],
                    split=split,
                    transform=transform,
                    download=download,
                )
                for split in ("train", "val", "test")
            ]
        )
    from datasets import DownloadConfig, load_dataset

    records = load_dataset(
        settings["dataset_id"],
        split="train",
        cache_dir=Path(config["data_dir"]) / "huggingface",
        download_config=DownloadConfig(local_files_only=not download),
        revision=settings["dataset_revision"],
    )
    return _ChurchImages(records, transform)


def prepare(config: dict, _runtime: Runtime, _args) -> None:
    dataset = _dataset(config, download=True)
    resolution = config["data"]["resolution"]
    logger.info("Prepared %d images at %d × %d", len(dataset), resolution, resolution)


class _StableDiffusionLatents:
    def __init__(self, config: dict, device: torch.device) -> None:
        from diffusers import AutoencoderKL

        settings = config["data"]
        self.scale = number(settings, "latent_scale", minimum=1e-12)
        self.model = (
            AutoencoderKL.from_pretrained(
                settings["vae_id"],
                revision=settings["vae_revision"],
                cache_dir=Path(config["data_dir"]) / "models",
                use_safetensors=True,
            )
            .to(device)
            .eval()
            .requires_grad_(False)
        )

    @torch.no_grad()
    def encode(self, images: Tensor) -> Tensor:
        return self.model.encode(images).latent_dist.sample() * self.scale

    @torch.no_grad()
    def decode(self, latents: Tensor) -> Tensor:
        return self.model.decode(latents / self.scale).sample


class _UNetField(nn.Module):
    def __init__(self, config: dict, settings: dict) -> None:
        super().__init__()
        from torchcfm.models.unet.unet import UNetModelWrapper

        size = _latent_size(config)
        scales = settings["channel_multipliers"]
        attention = settings["attention_resolutions"]
        if (
            not isinstance(scales, list)
            or not scales
            or any(type(s) is not int or s <= 0 for s in scales)
        ):
            raise ValueError("channel_multipliers must be a list of positive integers")
        if size % (2 ** (len(scales) - 1)):
            raise ValueError(
                "The latent resolution is incompatible with the UNet downsampling depth"
            )
        if (
            not isinstance(attention, list)
            or not attention
            or any(type(s) is not int or s <= 0 or size % s for s in attention)
        ):
            raise ValueError(
                "Each attention resolution must evenly divide the latent resolution"
            )
        width = count(settings, "width", minimum=32)
        heads = count(settings, "attention_heads")
        dropout = number(settings, "dropout")
        if width % 32 or width % heads or dropout >= 1:
            raise ValueError(
                "UNet width must be divisible by 32 and by attention_heads, and dropout below 1"
            )
        self.unet = UNetModelWrapper(
            dim=(4, size, size),
            num_channels=width,
            num_res_blocks=count(settings, "residual_blocks"),
            channel_mult=tuple(scales),
            num_heads=heads,
            attention_resolutions=",".join(map(str, attention)),
            dropout=dropout,
        )

    def forward(self, state: Tensor, time: Tensor) -> Tensor:
        return self.unet(time, state)


def _latent_size(config: dict) -> int:
    image_size = count(config["data"], "resolution", minimum=8)
    if image_size % 8:
        raise ValueError("The image resolution must be divisible by 8")
    return image_size // 8


def _latent_settings(config: dict) -> dict:
    data = config["data"]
    return {
        key: data[key]
        for key in ("resolution", "latent_scale", "vae_id", "vae_revision")
    }


def _preconditioner(
    config: dict, runtime: Runtime, path: Path
) -> FlowMatchingPreconditioner:
    settings = config["preconditioner"]
    model = _UNetField(config, settings).to(runtime.device)
    state = load_checkpoint(path, config, "preconditioner")
    if state["dependencies"]["latents"] != _latent_settings(config):
        raise ValueError(
            "The preconditioner was trained with a different VAE or latent representation"
        )
    model.load_state_dict(state["model"])
    return FlowMatchingPreconditioner(
        model,
        count(settings, "encode_steps"),
        choice(settings, "encode_solver", {"euler", "midpoint", "rk4"}),
        data_at_end=False,
        inverse_solver=choice(
            config["sampling"],
            "preconditioner_solver",
            {"euler", "midpoint", "rk4", "archive_midpoint"},
        ),
        inverse_steps=count(config["sampling"], "preconditioner_steps"),
    ).eval()


@torch.no_grad()
def _training_pairs(
    config: dict,
    runtime: Runtime,
    dataset: Dataset,
    vae: _StableDiffusionLatents,
    preconditioner: FlowMatchingPreconditioner,
    preconditioner_digest: str,
) -> TensorDataset:
    from scipy.optimize import linear_sum_assignment

    path = Path(config["output_dir"]) / "flow" / "latent_pairs.pt"
    settings = config["data"]
    group_size = count(settings, "pair_batch_size", minimum=2)
    encoding_size = count(settings, "encoding_batch_size")
    if len(dataset) < group_size:
        raise ValueError(
            f"pair_batch_size is {group_size}, but the dataset contains {len(dataset)} images"
        )
    metadata = {
        "preconditioner": preconditioner_digest,
        "encode_steps": preconditioner.steps,
        "encode_solver": preconditioner.solver,
        "data": settings,
        "seed": config["seed"],
        "size": len(dataset),
    }
    if path.exists():
        cache = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        if cache["metadata"] == metadata:
            return TensorDataset(cache["latents"], cache["noise"])

    loader = runtime.loader(
        dataset,
        group_size,
        count(settings, "workers", minimum=0),
        shuffle=True,
        drop_last=True,
    )
    groups = math.ceil(len(dataset) / group_size)
    size = _latent_size(config)
    latents = torch.empty((groups * group_size, 4, size, size))
    noise = torch.empty_like(latents)
    iterator = iter(loader)
    logger.info("Building latent pairs in groups of %d", group_size)
    for index in range(groups):
        try:
            images, _ = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            images, _ = next(iterator)
        mapped = torch.cat(
            [
                preconditioner(vae.encode(batch.to(runtime.device, non_blocking=True)))
                for batch in images.split(encoding_size)
            ]
        )
        candidates = torch.randn_like(mapped)
        distances = torch.cdist(mapped.flatten(1), candidates.flatten(1)).square()
        _, assignment = linear_sum_assignment(distances.cpu().numpy())
        start = index * group_size
        latents[start : start + group_size] = mapped.cpu()
        noise[start : start + group_size] = candidates[assignment].cpu()
        if (index + 1) % 10 == 0 or index + 1 == groups:
            logger.info("Prepared %d of %d pairing groups", index + 1, groups)
    save_checkpoint(path, {"latents": latents, "noise": noise, "metadata": metadata})
    return TensorDataset(latents, noise)


def _train_field(
    config: dict,
    runtime: Runtime,
    vae: _StableDiffusionLatents,
    dataset: Dataset,
    stage: str,
    resume: Path | None,
    dependencies: dict,
    *,
    paired: bool,
) -> Path:
    settings = config["training" if stage == "flow" else stage]
    loader = runtime.loader(
        dataset,
        count(settings, "batch_size"),
        count(config["data"], "workers", minimum=0),
        shuffle=True,
        drop_last=True,
    )

    def loss_for_batch(model: nn.Module, batch) -> tuple[Tensor, dict, int]:
        first = batch[0].to(runtime.device, non_blocking=True)
        if paired:
            data, noise = first, batch[1].to(runtime.device, non_blocking=True)
        else:
            data = vae.encode(first)
            noise = torch.randn_like(data)
        time = torch.rand(data.shape[0], device=data.device)
        state, velocity = interpolate(data, noise, time, "sine_cosine")
        return F.mse_loss(model(state, time), velocity), {}, len(data)

    return fit(
        _UNetField(config, settings),
        settings,
        config,
        runtime,
        stage,
        loss_for_batch,
        loader=loader,
        resume=resume,
        dependencies=dependencies,
    )


def train(config: dict, runtime: Runtime, args) -> None:
    if args.stage == "vae":
        raise ValueError("This experiment uses a public Stable Diffusion VAE")
    kind = choice(config["preconditioner"], "type", {"none", "flow_matching"})
    preconditioner_path = args.preconditioner_checkpoint
    if args.stage == "preconditioner" and (
        kind == "none" or preconditioner_path is not None
    ):
        raise ValueError(
            "Select a preconditioned recipe and train this stage without an input preconditioner"
        )
    if kind == "none" and preconditioner_path is not None:
        raise ValueError("This recipe does not use a preconditioner checkpoint")
    dataset = _dataset(config, download=False)
    vae = _StableDiffusionLatents(config, runtime.device)
    dependencies = {"latents": _latent_settings(config)}
    if (
        args.stage in {"all", "preconditioner"}
        and kind == "flow_matching"
        and preconditioner_path is None
    ):
        preconditioner_path = _train_field(
            config,
            runtime,
            vae,
            dataset,
            "preconditioner",
            args.resume,
            dependencies,
            paired=False,
        )
    if args.stage == "preconditioner":
        return

    if kind == "flow_matching":
        path = (
            preconditioner_path
            or Path(config["output_dir"]) / "preconditioner" / "last.pt"
        )
        preconditioner = _preconditioner(config, runtime, path)
        dependencies["preconditioner"] = fingerprint(path)
        dataset = _training_pairs(
            config,
            runtime,
            dataset,
            vae,
            preconditioner,
            dependencies["preconditioner"],
        )
        dependencies["pairs"] = {
            "batch_size": config["data"]["pair_batch_size"],
            "encoding_batch_size": config["data"]["encoding_batch_size"],
            "encode_steps": preconditioner.steps,
            "encode_solver": preconditioner.solver,
        }
        del preconditioner
    _train_field(
        config,
        runtime,
        vae,
        dataset,
        "flow",
        args.resume,
        dependencies,
        paired=kind == "flow_matching",
    )


@torch.no_grad()
def sample(config: dict, runtime: Runtime, args) -> None:
    kind = choice(config["preconditioner"], "type", {"none", "flow_matching"})
    state = load_checkpoint(args.checkpoint, config, "flow")
    if state["dependencies"]["latents"] != _latent_settings(config):
        raise ValueError("The selected VAE or latent scaling differs from training")
    model = _UNetField(config, config["training"]).to(runtime.device).eval()
    model.load_state_dict(state["model"])
    preconditioner = None
    if kind == "flow_matching":
        path = (
            args.preconditioner_checkpoint
            or args.checkpoint.parent.parent / "preconditioner" / "last.pt"
        )
        preconditioner = _preconditioner(config, runtime, path)
        if state["dependencies"]["preconditioner"] != fingerprint(path):
            raise ValueError(
                "The generator was trained with a different preconditioner checkpoint"
            )
        if args.preconditioner_steps is not None:
            preconditioner.inverse_steps = args.preconditioner_steps
    elif args.preconditioner_checkpoint is not None:
        raise ValueError("This recipe does not use a preconditioner checkpoint")

    vae = _StableDiffusionLatents(config, runtime.device)
    size = _latent_size(config)

    def batches():
        for offset in range(0, args.num_samples, args.batch_size):
            batch_size = min(args.batch_size, args.num_samples - offset)
            noise = torch.randn(batch_size, 4, size, size, device=runtime.device)
            latent = integrate(model, noise, args.steps, args.solver, reverse=True)
            if preconditioner is not None:
                latent = preconditioner.inverse(latent)
            yield (vae.decode(latent).clamp(-1, 1) + 1) / 2

    save_samples(
        batches(),
        Path(config["output_dir"]),
        columns=count(config["sampling"], "grid_columns"),
    )
