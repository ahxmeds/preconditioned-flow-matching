"""Training loops, distributed PyTorch setup, and checkpoint persistence."""

import csv
import logging
import math
import os
import random
import tempfile
from collections.abc import Callable, Iterator
from contextlib import contextmanager, nullcontext
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
import yaml
from torch import Tensor, nn
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, Dataset, DistributedSampler

from .config import choice, count, number

logger = logging.getLogger(__name__)


class Runtime:
    def __init__(self, config: dict, *, distributed: bool = False) -> None:
        requested = config["device"]
        world_size = int(os.environ.get("WORLD_SIZE", "1"))
        self.world_size = world_size if distributed else 1
        if world_size > 1 and not distributed:
            raise ValueError("This command uses a single process")
        self.rank = int(os.environ.get("RANK", "0")) if distributed else 0
        self.seed = config["seed"]
        self.distributed_timeout = (
            timedelta(seconds=count(config, "distributed_timeout_seconds"))
            if self.world_size > 1
            else None
        )
        if requested == "auto":
            requested = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(requested)
        if self.device.type == "cuda":
            if not torch.cuda.is_available():
                raise ValueError("CUDA is unavailable in this PyTorch installation")
            index = self.device.index
            if self.world_size > 1:
                if index is not None:
                    raise ValueError(
                        "Use --device cuda with torchrun and select visible GPUs externally"
                    )
                index = int(os.environ["LOCAL_RANK"])
            if index is None:
                index = torch.cuda.current_device()
            if not 0 <= index < torch.cuda.device_count():
                raise ValueError(f"CUDA device {index} is unavailable")
            self.device = torch.device("cuda", index)
            torch.cuda.set_device(self.device)
        elif self.device.type != "cpu" or self.device.index is not None:
            raise ValueError("Choose device auto, cpu, cuda, or cuda:INDEX")

    @property
    def primary(self) -> bool:
        return self.rank == 0

    def __enter__(self):
        if self.world_size > 1:
            dist.init_process_group(
                "nccl" if self.device.type == "cuda" else "gloo",
                timeout=self.distributed_timeout,
            )
        rank_seed = self.seed + self.rank
        random.seed(rank_seed)
        torch.manual_seed(rank_seed)
        return self

    def __exit__(self, *_exc) -> None:
        if self.world_size > 1:
            dist.destroy_process_group()

    def barrier(self) -> None:
        if self.world_size > 1:
            dist.barrier()

    def wrap(self, model: nn.Module) -> nn.Module:
        if self.world_size == 1:
            return model
        devices = [self.device.index] if self.device.type == "cuda" else None
        return DistributedDataParallel(model, device_ids=devices)

    def loader(
        self,
        dataset: Dataset,
        batch_size: int,
        workers: int,
        *,
        shuffle: bool = False,
        drop_last: bool = False,
        partition: bool = True,
        partition_drop_last: bool = False,
    ) -> DataLoader:
        sampler = None
        if partition and self.world_size > 1:
            sampler = DistributedSampler(
                dataset,
                self.world_size,
                self.rank,
                shuffle=shuffle,
                drop_last=partition_drop_last,
            )
        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle and sampler is None,
            sampler=sampler,
            num_workers=workers,
            pin_memory=self.device.type == "cuda",
            drop_last=drop_last,
            generator=torch.Generator().manual_seed(self.seed + self.rank),
        )

    def means(self, totals: dict[str, float], seen: int) -> dict[str, float]:
        values = torch.tensor(
            [*totals.values(), seen], dtype=torch.float64, device=self.device
        )
        if self.world_size > 1:
            dist.all_reduce(values)
        if not values[-1]:
            raise ValueError(
                "No training batches. Check the dataset size and batch size."
            )
        return dict(zip(totals, (values[:-1] / values[-1]).tolist(), strict=True))


def save_checkpoint(path: Path, state: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=path.parent, suffix=".partial", delete=False
    ) as file:
        temporary = Path(file.name)
    try:
        torch.save(state, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def save_config(directory: Path, config: dict) -> None:
    (directory / "config.yaml").write_text(
        yaml.safe_dump(config, sort_keys=False), encoding="utf-8"
    )


def load_checkpoint(path: Path, config: dict, stage: str) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"{stage} checkpoint not found at {path}")
    state = torch.load(path, map_location="cpu", weights_only=True)
    if (state.get("experiment"), state.get("stage")) != (config["experiment"], stage):
        raise ValueError(f"{path} is not a {config['experiment']} {stage} checkpoint")
    if (
        stage in {"preconditioner", "flow"}
        and state["preconditioner"] != config["preconditioner"]["type"]
    ):
        raise ValueError(f"{path} uses a different preconditioner")
    return state


def restore_model(
    model: nn.Module, path: Path, config: dict, stage: str, *, use_ema: bool = True
) -> nn.Module:
    state = load_checkpoint(path, config, stage)
    model.load_state_dict(state["model"])
    if use_ema and state.get("ema") is not None:
        model.load_state_dict(state["ema"], strict=False)
    return model.eval()


def fingerprint(path: Path) -> str:
    """Identify an upstream checkpoint without persisting its original file path."""
    from hashlib import sha256

    digest = sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class _EMA:
    def __init__(self, model: nn.Module, decay: float) -> None:
        self.decay = decay
        self.weights = {
            name: p.detach().clone() for name, p in model.named_parameters()
        }

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        for name, parameter in model.named_parameters():
            self.weights[name] = (
                self.decay * self.weights[name] + (1 - self.decay) * parameter
            )


def _configure_optimizer(model: nn.Module, settings: dict, duration: int):
    name = choice(settings, "optimizer", {"adam", "adamw"})
    optimizer_type = torch.optim.Adam if name == "adam" else torch.optim.AdamW
    optimizer = optimizer_type(
        model.parameters(),
        lr=number(settings, "learning_rate", minimum=1e-12),
        weight_decay=number(settings, "weight_decay"),
    )
    schedule = choice(settings, "schedule", {"constant", "cosine"})
    scheduler = None
    if schedule == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=duration,
            eta_min=number(settings, "minimum_learning_rate"),
        )
    return optimizer, scheduler


@contextmanager
def _precision(name: str, device: torch.device) -> Iterator[None]:
    if name == "float32":
        context = nullcontext()
    else:
        dtype = torch.bfloat16 if name == "bfloat16" else torch.float16
        context = torch.autocast(device.type, dtype=dtype)
    with context:
        yield


def _set_pass(loader: DataLoader, index: int) -> None:
    if isinstance(loader.sampler, DistributedSampler):
        loader.sampler.set_epoch(index)


class _BatchStream:
    """An update-counted loader that can resume within a pass over the data."""

    def __init__(self, loader: DataLoader, state: dict | None = None) -> None:
        self.loader = loader
        self.offset = 0
        if state:
            self.loader.generator.set_state(state["generator"])
        self._new_pass()
        if state:
            for _ in range(state["offset"]):
                next(self)

    def _new_pass(self) -> None:
        self.generator_state = self.loader.generator.get_state()
        self.iterator = iter(self.loader)
        self.offset = 0

    def __next__(self):
        if self.offset == len(self.loader):
            self._new_pass()
        batch = next(self.iterator)
        self.offset += 1
        return batch

    def state_dict(self) -> dict:
        return {"generator": self.generator_state, "offset": self.offset}


BatchLoss = Callable[[nn.Module, object], tuple[Tensor, dict[str, float], int]]
EpochMetrics = Callable[[nn.Module, int], dict[str, float]]


def fit(
    model: nn.Module,
    settings: dict,
    config: dict,
    runtime: Runtime,
    stage: str,
    loss_for_batch: BatchLoss,
    *,
    loader: DataLoader | None = None,
    resume: Path | None = None,
    evaluate: EpochMetrics | None = None,
    best_metric: str | None = None,
    dependencies: dict[str, str] | None = None,
) -> Path:
    """Fit one stage and write local metrics plus resumable checkpoints."""
    duration_key = "steps" if "steps" in settings else "epochs"
    duration = count(settings, duration_key)
    save_every = count(settings, "save_every")
    log_every = count(settings, "log_every")
    extra_epochs = settings.get("save_at", [])
    if not isinstance(extra_epochs, list) or any(
        type(value) is not int or value < 1 for value in extra_epochs
    ):
        raise ValueError("save_at must list positive integers")
    precision = choice(settings, "precision", {"float32", "bfloat16", "float16"})
    if precision == "float16" and runtime.device.type != "cuda":
        raise ValueError("float16 training requires CUDA")
    grad_clip = number(settings, "gradient_clip")
    decay = number(settings, "ema_decay")
    if decay >= 1:
        raise ValueError("ema_decay must be below 1")
    if loader is not None and not len(loader):
        raise ValueError(
            "The batch size is larger than the available training partition"
        )

    directory = Path(config["output_dir"]) / stage
    last = directory / "last.pt"
    if last.exists() and resume is None:
        raise FileExistsError(
            f"Found {last}. Pass --resume or choose a different --output-dir."
        )

    model = model.to(runtime.device)
    wrapped = runtime.wrap(model)
    optimizer, scheduler = _configure_optimizer(model, settings, duration)
    scaler = torch.amp.GradScaler("cuda", enabled=precision == "float16")
    ema = _EMA(model, decay) if decay else None
    dependencies = dependencies or {}
    first = 1
    best = float("inf")
    stream_state = None
    if resume is not None:
        state = load_checkpoint(resume, config, stage)
        if (
            state["world_size"] != runtime.world_size
            or state["device_type"] != runtime.device.type
        ):
            raise ValueError(
                "Resume with the same process count and device type as the checkpoint"
            )
        if state["dependencies"] != dependencies:
            raise ValueError(
                "The checkpoint was trained with different upstream weights or data"
            )
        if state["seed"] != config["seed"]:
            raise ValueError("Resume with the same seed as the checkpoint")
        saved_settings = state["settings"]
        controls = {"epochs", "steps", "save_every", "log_every", "save_at"}
        if {k: v for k, v in saved_settings.items() if k not in controls} != {
            k: v for k, v in settings.items() if k not in controls
        }:
            raise ValueError("Resume with the same model and optimization settings")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        if scheduler is not None:
            if saved_settings[duration_key] != duration:
                raise ValueError(
                    "Keep the planned duration when resuming a cosine schedule"
                )
            scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        if ema is not None:
            ema.weights = {
                key: value.to(runtime.device) for key, value in state["ema"].items()
            }
        first = state["index"] + 1
        if first > duration:
            raise ValueError(f"Checkpoint already reached {duration} {duration_key}")
        if (directory / "best.pt").exists():
            best = state["best"]
        rng = state["rng"][runtime.rank]
        random.setstate(rng["python"])
        torch.set_rng_state(rng["cpu"])
        if runtime.device.type == "cuda":
            torch.cuda.set_rng_state(rng["cuda"], runtime.device)
        if loader is not None:
            loader.generator.set_state(rng["loader"])
            stream_state = rng.get("stream")
    stream = (
        _BatchStream(loader, stream_state)
        if loader is not None and duration_key == "steps"
        else None
    )

    if runtime.primary:
        directory.mkdir(parents=True, exist_ok=True)
        metrics_path = directory / "metrics.csv"
        if resume is not None and metrics_path.exists():
            _truncate_metrics(metrics_path, duration_key, first - 1)
        save_config(directory, config)

    for index in range(first, duration + 1):
        if stream is not None:
            batches = (next(stream),)
        elif loader is not None:
            _set_pass(loader, index - settings.get("sampler_epoch_offset", 0))
            batches = loader
        else:
            batches = (None,)
        wrapped.train()
        totals: dict[str, float] = {}
        seen = 0
        for batch in batches:
            optimizer.zero_grad(set_to_none=True)
            with _precision(precision, runtime.device):
                loss, metrics, size = loss_for_batch(wrapped, batch)
            scaler.scale(loss).backward()
            if grad_clip:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(wrapped.parameters(), grad_clip)
            previous_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if ema is not None and scaler.get_scale() >= previous_scale:
                ema.update(model)
            for name, value in {"loss": loss.detach().item(), **metrics}.items():
                totals[name] = totals.get(name, 0.0) + value * size
            seen += size

        rate = optimizer.param_groups[0]["lr"]
        if scheduler is not None:
            scheduler.step()
        stats = runtime.means(totals, seen)
        evaluated = False
        if evaluate is not None:
            with torch.no_grad():
                evaluation = evaluate(model.eval(), index)
            evaluated = any(math.isfinite(value) for value in evaluation.values())
            stats.update(evaluation)
        improved = best_metric is not None and stats[best_metric] < best
        if improved:
            best = stats[best_metric]

        if runtime.primary and (
            index == 1 or index % log_every == 0 or index == duration or evaluated
        ):
            _log_metrics(metrics_path, duration_key, index, stats, rate)
        periodic = index % save_every == 0 or index == duration
        if periodic or improved or index in extra_epochs:
            rng = {"python": random.getstate(), "cpu": torch.get_rng_state()}
            if runtime.device.type == "cuda":
                rng["cuda"] = torch.cuda.get_rng_state(runtime.device)
            if loader is not None:
                rng["loader"] = loader.generator.get_state()
            if stream is not None:
                rng["stream"] = stream.state_dict()
            all_rng = [rng]
            if runtime.world_size > 1:
                all_rng = [None] * runtime.world_size
                dist.all_gather_object(all_rng, rng)
            if runtime.primary:
                state = {
                    "experiment": config["experiment"],
                    "stage": stage,
                    "index": index,
                    "preconditioner": config["preconditioner"]["type"],
                    "best": best,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict()
                    if scheduler is not None
                    else None,
                    "scaler": scaler.state_dict(),
                    "ema": ema.weights if ema else None,
                    "world_size": runtime.world_size,
                    "device_type": runtime.device.type,
                    "rng": all_rng,
                    "settings": settings,
                    "dependencies": dependencies,
                    "seed": config["seed"],
                }
                if periodic or improved:
                    save_checkpoint(last, state)
                if improved:
                    save_checkpoint(directory / "best.pt", state)
                if index in extra_epochs:
                    save_checkpoint(
                        directory / f"{duration_key.rstrip('s')}_{index:04d}.pt", state
                    )

    runtime.barrier()
    return directory / "best.pt" if best_metric is not None else last


def _truncate_metrics(path: Path, unit: str, index: int) -> None:
    """Keep the metrics that belong to the restored checkpoint."""
    with path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        fields = reader.fieldnames
        rows = [
            row
            for row in reader
            if (row.get(unit) or "").isdigit() and int(row[unit]) <= index
        ]
    if fields is None:
        return
    with tempfile.NamedTemporaryFile(
        dir=path.parent,
        suffix=".partial",
        delete=False,
        mode="w",
        newline="",
        encoding="utf-8",
    ) as file:
        temporary = Path(file.name)
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def _log_metrics(
    path: Path, unit: str, index: int, stats: dict[str, float], learning_rate: float
) -> None:
    row = {unit: index, "learning_rate": learning_rate, **stats}
    with path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(row))
        if file.tell() == 0:
            writer.writeheader()
        writer.writerow(row)
    logger.info("%s %d  loss=%.6g", unit, index, stats["loss"])
