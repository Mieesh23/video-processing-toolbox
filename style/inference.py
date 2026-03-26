"""Inference helpers for image and frame stylization."""

from __future__ import annotations

from pathlib import Path

import cv2
import torch
from PIL import Image
from tqdm.auto import tqdm

from core.debug import log_info, log_warn
from core.frame_ops import list_numbered_frames
from style.model import TransformerNetwork


def resolve_best_device() -> torch.device:
    """Choose the best available local device."""
    if torch.backends.mps.is_available():
        log_info("Using Apple Silicon MPS backend for style inference.")
        return torch.device("mps")
    if torch.cuda.is_available():
        log_info("Using CUDA backend for style inference.")
        return torch.device("cuda")
    log_info("No GPU backend found. Falling back to CPU.")
    return torch.device("cpu")


@torch.inference_mode()
def run_style_inference(
    model_path: str,
    input_dir: str,
    output_dir: str,
    device: torch.device,
    batch_size: int = 4,
) -> None:
    """Apply a style model to all numbered frames in a directory."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    if not Path(model_path).exists():
        raise FileNotFoundError(f"Style model not found: {model_path}")

    log_info(f"Loading style model from: {model_path}")
    model = TransformerNetwork().to(device)
    state_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()

    frame_paths = list_numbered_frames(input_dir)
    if not frame_paths:
        raise RuntimeError(f"No numbered input frames found in: {input_dir}")

    log_info(f"Starting style inference on {len(frame_paths)} frames with batch size {batch_size}.")
    for start_index in tqdm(range(0, len(frame_paths), batch_size), desc="Stylizing frames"):
        batch_paths = frame_paths[start_index : start_index + batch_size]
        tensors: list[torch.Tensor] = []
        names: list[str] = []

        for frame_path in batch_paths:
            image_bgr = cv2.imread(str(frame_path), cv2.IMREAD_COLOR)
            if image_bgr is None:
                log_warn(f"Skipping unreadable frame during style inference: {frame_path.name}")
                continue
            image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
            tensor = torch.from_numpy(image_rgb).permute(2, 0, 1).float()
            tensors.append(tensor)
            names.append(frame_path.name)

        if not tensors:
            log_warn("Entire batch was unreadable. Continuing with next batch.")
            continue

        batch_tensor = torch.stack(tensors).to(device)
        outputs = model(batch_tensor).clamp(0, 255).to("cpu")

        for batch_index, name in enumerate(names):
            rendered = outputs[batch_index].byte().permute(1, 2, 0).numpy()
            rendered_bgr = cv2.cvtColor(rendered, cv2.COLOR_RGB2BGR)
            write_ok = cv2.imwrite(str(output_path / name), rendered_bgr)
            if not write_ok:
                log_warn(f"Failed to save stylized frame: {name}")

        if device.type == "mps":
            try:
                torch.mps.empty_cache()
            except Exception:
                log_warn("torch.mps.empty_cache() was unavailable. Continuing anyway.")

    log_info(f"Style inference completed. Output directory: {output_dir}")


@torch.inference_mode()
def stylize_single_image(
    input_image_path: str,
    model_path: str,
    output_image_path: str,
    device: torch.device | None = None,
) -> str:
    """Stylize one image and write it to disk."""
    device = device or resolve_best_device()
    model = TransformerNetwork().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    image = Image.open(input_image_path).convert("RGB")
    tensor = torch.from_numpy(__import__("numpy").array(image)).permute(2, 0, 1).float().unsqueeze(0).to(device)
    output = model(tensor).clamp(0, 255)[0].cpu().byte().permute(1, 2, 0).numpy()
    Image.fromarray(output).save(output_image_path)
    log_info(f"Stylized image saved to: {output_image_path}")
    return output_image_path
