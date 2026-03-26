"""Dataset helpers for style transfer training."""

from __future__ import annotations

from pathlib import Path

from torchvision import datasets, transforms


def build_training_dataset(dataset_root: str, image_size: int = 256) -> datasets.ImageFolder:
    """Build an ImageFolder dataset for content images."""
    dataset_path = Path(dataset_root)
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset root does not exist: {dataset_root}")

    transform = transforms.Compose(
        [
            transforms.Resize(image_size),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Lambda(lambda x: x.mul(255.0)),
        ]
    )
    return datasets.ImageFolder(str(dataset_path), transform=transform)
