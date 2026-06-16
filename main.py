import io
import os
import logging
from contextlib import asynccontextmanager
from typing import List

import torch
import uvicorn
from fastapi import FastAPI, File, UploadFile, HTTPException
from pydantic import BaseModel
from PIL import Image
from transformers import CLIPProcessor, CLIPModel

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

MODEL_PATH = os.getenv("CLIP_MODEL_PATH", "/data-sdc/models/clip-vit-base-patch32")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

model: CLIPModel | None = None
processor: CLIPProcessor | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global model, processor
    logger.info("Loading CLIP model from %s on %s", MODEL_PATH, DEVICE)
    model = CLIPModel.from_pretrained(MODEL_PATH, local_files_only=True).to(DEVICE)
    processor = CLIPProcessor.from_pretrained(MODEL_PATH, local_files_only=True)
    model.eval()
    logger.info("CLIP model loaded successfully")
    yield


app = FastAPI(title="CLIP Image Vectorization Service", version="1.0.0", lifespan=lifespan)


class EmbeddingResponse(BaseModel):
    embedding: List[float]
    dimension: int


class TextEmbeddingRequest(BaseModel):
    text: str


class TextEmbeddingResponse(BaseModel):
    embedding: List[float]
    dimension: int


@app.get("/health")
async def health():
    return {"status": "ok", "device": DEVICE, "model_path": MODEL_PATH}


def load_image_from_bytes(data: bytes) -> Image.Image:
    try:
        return Image.open(io.BytesIO(data)).convert("RGB")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid image: {e}")


@torch.no_grad()
def _get_embeds_from_output(output) -> torch.Tensor:
    if isinstance(output, torch.Tensor):
        return output
    if hasattr(output, "pooler_output"):
        return output.pooler_output
    return output[0]


@torch.no_grad()
def _encode_image(image: Image.Image) -> List[float]:
    pixel_values = processor(images=image, return_tensors="pt")["pixel_values"].to(DEVICE)
    output = model.get_image_features(pixel_values=pixel_values)
    embeds = _get_embeds_from_output(output)
    embeds = embeds / embeds.norm(p=2, dim=-1, keepdim=True)
    return embeds[0].cpu().tolist()


@torch.no_grad()
def _encode_text(text: str) -> List[float]:
    inputs = processor(text=[text], return_tensors="pt", padding=True)
    inputs = {k: v.to(DEVICE) for k, v in inputs.items()}
    output = model.get_text_features(**inputs)
    embeds = _get_embeds_from_output(output)
    embeds = embeds / embeds.norm(p=2, dim=-1, keepdim=True)
    return embeds[0].cpu().tolist()


@app.post("/image2vec", response_model=EmbeddingResponse)
async def image_to_vector(file: UploadFile = File(...)):
    data = await file.read()
    image = load_image_from_bytes(data)
    embedding = _encode_image(image)
    return EmbeddingResponse(embedding=embedding, dimension=len(embedding))


@app.post("/text2vec", response_model=TextEmbeddingResponse)
async def text_to_vector(req: TextEmbeddingRequest):
    if not req.text.strip():
        raise HTTPException(status_code=400, detail="Text must not be empty")
    embedding = _encode_text(req.text)
    return TextEmbeddingResponse(embedding=embedding, dimension=len(embedding))


if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8001, reload=False)
