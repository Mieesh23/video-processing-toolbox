"""Training entrypoint for custom style model weights."""

from __future__ import annotations

import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms

from core.debug import log_info, log_warn
from style.dataset import build_training_dataset
from style.losses import gram_matrix
from style.model import TransformerNetwork
from style.vgg_features import VGG16FeatureExtractor


class TrainStyleConfig:
    """Configuration object for style-model training."""

    def __init__(
        self,
        dataset_root: str,
        style_image_path: str,
        output_dir: str,
        image_size: int = 256,
        batch_size: int = 4,
        num_epochs: int = 1,
        learning_rate: float = 1e-3,
        content_weight: float = 8.0,
        style_weight: float = 50.0,
        save_every_n_steps: int = 500,
        seed: int = 35,
    ):
        self.dataset_root = dataset_root
        self.style_image_path = style_image_path
        self.output_dir = output_dir
        self.image_size = image_size
        self.batch_size = batch_size
        self.num_epochs = num_epochs
        self.learning_rate = learning_rate
        self.content_weight = content_weight
        self.style_weight = style_weight
        self.save_every_n_steps = save_every_n_steps
        self.seed = seed


def _load_style_tensor(style_image_path: str, image_size: int) -> torch.Tensor:
    image = cv2.imread(style_image_path)
    if image is None:
        raise FileNotFoundError(f"Could not read style image: {style_image_path}")
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    transform = transforms.Compose(
        [
            transforms.ToPILImage(),
            transforms.Resize(image_size),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Lambda(lambda x: x.mul(255.0)),
        ]
    )
    return transform(image).unsqueeze(0)


def _save_sample_image(tensor: torch.Tensor, save_path: Path) -> None:
    array = tensor.detach().cpu().clamp(0, 255).byte().squeeze(0).permute(1, 2, 0).numpy()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(save_path), cv2.cvtColor(array, cv2.COLOR_RGB2BGR))
    log_info(f"Saved training sample image: {save_path}")


def train_style_model(config: TrainStyleConfig) -> dict[str, str]:
    """Train a custom style model and write checkpoints to disk."""
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)

    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    log_info(f"Training device: {device}")

    output_dir = Path(config.output_dir)
    checkpoints_dir = output_dir / "checkpoints"
    samples_dir = output_dir / "samples"
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    samples_dir.mkdir(parents=True, exist_ok=True)

    dataset = build_training_dataset(config.dataset_root, image_size=config.image_size)
    loader = DataLoader(dataset, batch_size=config.batch_size, shuffle=True)
    if len(loader) == 0:
        raise RuntimeError("Training dataloader is empty. Check your dataset structure.")

    model = TransformerNetwork().to(device)
    feature_extractor = VGG16FeatureExtractor(use_pretrained=True).to(device)
    optimizer = optim.Adam(model.parameters(), lr=config.learning_rate)
    mse = nn.MSELoss().to(device)

    imagenet_neg_mean = torch.tensor([-103.939, -116.779, -123.68], dtype=torch.float32).view(1, 3, 1, 1).to(device)
    style_tensor = _load_style_tensor(config.style_image_path, config.image_size).to(device)
    style_features = feature_extractor(style_tensor.add(imagenet_neg_mean).expand(config.batch_size, -1, -1, -1))
    style_grams = {key: gram_matrix(value) for key, value in style_features.items()}

    step = 0
    start_time = time.time()
    for epoch in range(config.num_epochs):
        log_info(f"Starting epoch {epoch + 1}/{config.num_epochs}")
        for batch, _ in loader:
            step += 1
            batch = batch[:, [2, 1, 0]].to(device)
            optimizer.zero_grad()

            generated = model(batch)
            content_features = feature_extractor(batch.add(imagenet_neg_mean))
            generated_features = feature_extractor(generated.add(imagenet_neg_mean))

            content_loss = config.content_weight * mse(
                generated_features["relu2_2"],
                content_features["relu2_2"],
            )

            style_loss = 0.0
            current_batch_size = batch.shape[0]
            for key, generated_value in generated_features.items():
                style_loss = style_loss + mse(
                    gram_matrix(generated_value),
                    style_grams[key][:current_batch_size],
                )
            style_loss = style_loss * config.style_weight

            total_loss = content_loss + style_loss
            total_loss.backward()
            optimizer.step()

            if step % 10 == 0:
                log_info(
                    f"Step {step}: content={content_loss.item():.4f}, style={style_loss.item():.4f}, total={total_loss.item():.4f}"
                )

            if step % config.save_every_n_steps == 0:
                checkpoint_path = checkpoints_dir / f"checkpoint_step_{step}.pth"
                torch.save(model.state_dict(), checkpoint_path)
                log_info(f"Saved checkpoint: {checkpoint_path}")
                _save_sample_image(generated[0:1], samples_dir / f"sample_step_{step}.png")

    final_model_path = output_dir / "transformer_weight.pth"
    torch.save(model.cpu().state_dict(), final_model_path)
    elapsed = time.time() - start_time
    log_info(f"Training complete after {elapsed:.2f} seconds.")

    if step == 0:
        log_warn("Training ended without any optimization step. This should not happen.")

    return {
        "final_model_path": str(final_model_path),
        "checkpoints_dir": str(checkpoints_dir),
        "samples_dir": str(samples_dir),
    }
