#!/bin/sh
# Docker entrypoint — choose service to start

set -e

case "$1" in
  api)
    echo "Starting Adaptive-RAG FastAPI..."
    exec uvicorn src.main:app --host 0.0.0.0 --port 8000
    ;;
  streamlit)
    echo "Starting Adaptive-RAG Streamlit UI..."
    exec streamlit run streamlit_app/home.py \
      --server.port=8501 \
      --server.address=0.0.0.0 \
      --server.headless=true
    ;;
  *)
    echo "Usage: docker run <image> [api|streamlit]"
    exit 1
    ;;
esac
