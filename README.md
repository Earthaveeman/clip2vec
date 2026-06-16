# CLIP ViT-B/32 Vectorization Service

FastAPI service that serves OpenAI's [CLIP](https://openai.com/research/clip) ViT-B/32 model for image and text vectorization. Produces L2-normalized embedding vectors suitable for similarity search, zero-shot classification, and multimodal retrieval.

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Ensure the CLIP model is available locally
export CLIP_MODEL_PATH=/path/to/clip-vit-base-patch32

# Start the server
python main.py
```

The server runs on `http://0.0.0.0:8001` by default.

## Configuration

| Variable | Default | Description |
|----------|---------|-------------|
| `CLIP_MODEL_PATH` | `/data-sdc/models/clip-vit-base-patch32` | Path to local CLIP model directory |
| `HOST` | `0.0.0.0` | Server bind address |
| `PORT` | `8001` | Server port |
| `MAX_IMAGE_SIZE_MB` | `10` | Maximum uploaded image file size |
| `MAX_IMAGE_PIXELS` | `4096` | Maximum image width/height in pixels per side |

## API

### `GET /health`

Check server status.

```bash
curl http://127.0.0.1:8001/health
```

### `POST /image2vec`

Extract embedding from an image (multipart file upload).

```bash
curl -F "file=@demo.jpg" http://127.0.0.1:8001/image2vec
```

Response:
```json
{"embedding": [0.012, -0.034, ...], "dimension": 512}
```

### `POST /text2vec`

Extract embedding from text.

```bash
curl -X POST http://127.0.0.1:8001/text2vec \
  -H "Content-Type: application/json" \
  -d '{"text": "a cute cat"}'
```

Response:
```json
{"embedding": [0.021, -0.015, ...], "dimension": 512}
```

## Smoke Test

```bash
python client_example.py
```
