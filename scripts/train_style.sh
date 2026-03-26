#!/usr/bin/env bash
set -e
cd "$(dirname "$0")/.."
python - <<'PY'
from style.trainer import TrainStyleConfig, train_style_model

config = TrainStyleConfig(
    dataset_root="./dataset",
    style_image_path="./assets/style_images/custom_style.jpg",
    output_dir="./assets/styles/custom_training_run",
)
print(train_style_model(config))
PY
