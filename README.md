# Video Processing Toolbox

A modular local toolbox for video transformation, neural style transfer, audio manipulation, watermarking, preview generation, thumbnail creation, and custom style-model training.

## Features
- Frame-based neural style transfer for videos
- Custom `.pth` style model training
- Video speed, volume, and pitch controls
- Watermark generation and overlay
- Preview clip generation
- Side-by-side thumbnail generation
- Streamlit UI for local demos
- CLI for scripted workflows

## Quick start
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run ui/streamlit_app.py
```

## Notes
- Optimized for local usage on macOS, including Apple Silicon (`mps`) when available.
- FFmpeg must be installed and available either in PATH or at `/opt/homebrew/bin/ffmpeg`.
- Style weights are not included by default. Place them in `assets/styles/`.
