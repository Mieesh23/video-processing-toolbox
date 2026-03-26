from __future__ import annotations

import streamlit as st

from style.trainer import TrainStyleConfig, train_style_model
from ui.components.sidebar import render_sidebar_header
from ui.components.status_box import show_status

st.title("Train Style Model")
render_sidebar_header()

with st.form("train_style_form"):
    dataset_root = st.text_input("Dataset root (ImageFolder structure)", value="./dataset")
    style_image_path = st.text_input("Style image path", value="./assets/style_images/custom_style.jpg")
    output_dir = st.text_input("Output directory", value="./assets/styles/custom_training_run")
    image_size = st.number_input("Training image size", min_value=64, max_value=1024, value=256, step=32)
    batch_size = st.number_input("Batch size", min_value=1, max_value=64, value=4, step=1)
    num_epochs = st.number_input("Epochs", min_value=1, max_value=100, value=1, step=1)
    learning_rate = st.number_input("Learning rate", min_value=0.00001, max_value=0.01, value=0.001, step=0.0001, format="%.5f")
    content_weight = st.number_input("Content weight", min_value=0.1, max_value=1000.0, value=8.0, step=0.5)
    style_weight = st.number_input("Style weight", min_value=0.1, max_value=5000.0, value=50.0, step=1.0)
    save_every_n_steps = st.number_input("Save checkpoint every n steps", min_value=1, max_value=50000, value=500, step=1)
    submit = st.form_submit_button("Start training")

if submit:
    try:
        config = TrainStyleConfig(
            dataset_root=dataset_root,
            style_image_path=style_image_path,
            output_dir=output_dir,
            image_size=int(image_size),
            batch_size=int(batch_size),
            num_epochs=int(num_epochs),
            learning_rate=float(learning_rate),
            content_weight=float(content_weight),
            style_weight=float(style_weight),
            save_every_n_steps=int(save_every_n_steps),
        )
        with st.spinner("Training style model. This can take a while depending on your hardware."):
            result = train_style_model(config)
        show_status("Training", "Training completed successfully.", kind="success")
        st.json(result)
    except Exception as exc:
        show_status("Training error", str(exc), kind="error")
        st.exception(exc)
