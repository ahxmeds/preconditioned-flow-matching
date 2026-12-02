"""Save generated image batches and a preview grid."""

from collections.abc import Iterable
from pathlib import Path

import torch
from torch import Tensor
from torchvision.utils import save_image


def save_samples(batches: Iterable[Tensor], output: Path, *, columns: int) -> None:
    directory = output / "images"
    directory.mkdir(parents=True, exist_ok=True)
    if any(directory.iterdir()):
        raise FileExistsError(
            f"{directory} already contains samples. Choose a different --output-dir."
        )
    index = 0
    preview = []
    for images in batches:
        images = images.clamp(0, 1).cpu()
        if index < 64:
            preview.append(images[: 64 - index])
        for image in images:
            save_image(image, directory / f"{index:06d}.png")
            index += 1
    save_image(torch.cat(preview), output / "grid.png", nrow=columns)
