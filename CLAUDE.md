# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

FastAPI service that serves OpenAI's CLIP ViT-B/32 model for image and text vectorization. The model is loaded from a local directory (not from HuggingFace Hub) and produces L2-normalized embedding vectors.

## Commands

```bash
# Install dependencies
pip install -r requirements.txt

# Run the server (port 8001)
python main.py

# Smoke-test the running server
python client_example.py
```

## Architecture

`main.py` is the entire server. Three endpoints:

| Endpoint | Method | Input | Output |
|----------|--------|-------|--------|
| `/health` | GET | — | `{status, device, model_path}` |
| `/image2vec` | POST | multipart image file | `{embedding: [float], dimension: int}` |
| `/text2vec` | POST | JSON `{text: str}` | `{embedding: [float], dimension: int}` |

**Key details:**
- Model path defaults to `/data-sdc/models/clip-vit-base-patch32`; override with `CLIP_MODEL_PATH` env var.
- Runs on GPU if CUDA is available, otherwise CPU.
- Embeddings are always L2-normalized (unit vectors).
- The `_get_embeds_from_output` helper handles variation in model output format (tensor, `pooler_output` attribute, or tuple) — a defensive pattern for different CLIP model variants.
- Model and processor are loaded once at startup via FastAPI's lifespan context manager.
