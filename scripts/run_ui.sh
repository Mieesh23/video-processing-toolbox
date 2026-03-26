#!/usr/bin/env bash
set -e
cd "$(dirname "$0")/.."
streamlit run ui/streamlit_app.py
