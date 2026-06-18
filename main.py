"""CLIP ViT-B/32 向量化服务。

本模块基于 FastAPI 将 OpenAI CLIP（ViT-B/32）封装为 HTTP 服务，提供：
  - GET  /health          健康检查，返回模型加载状态、设备与模型路径
  - POST /image2vec       上传图片，返回 L2 归一化后的 512 维图像向量
  - POST /text2vec        输入文本，返回 L2 归一化后的 512 维文本向量
  - POST /remove_bg       使用 Rembg (U2Net) 去除图片背景，返回 PNG 图片
  - POST /image2vec_dual  双模式编码：同时返回含背景与去背景两种向量

所有向量均经过 L2 归一化，可直接用于余弦相似度计算、以图搜图、零样本分类等场景。

设计要点：
  1. 模型在 FastAPI lifespan 启动阶段加载一次，全局复用；加载失败时各推理端点返回 503。
  2. 推理为 CPU/GPU 阻塞操作，通过 asyncio.to_thread 放入线程池执行，避免阻塞事件循环。
  3. 上传文件采用分块流式读取并设大小上限，防止超大请求耗尽内存。
  4. 图片在完整解码前先校验尺寸，并配合 PIL 解压炸弹阈值防御超大图攻击。
  5. 文本编码启用截断，避免超过 CLIP 上下文长度（77 token）导致异常。
  6. Rembg 背景去除作为可选预处理模块，通过环境变量 ENABLE_REMBG 控制是否启用，
     默认关闭不影响现有流程；启用后可在 /image2vec 中通过 remove_bg 参数触发，
     或直接调用 /remove_bg 和 /image2vec_dual 端点。
"""

import asyncio
import io
import os
import logging
from contextlib import asynccontextmanager
from typing import List, Optional

from dotenv import load_dotenv

import torch
import uvicorn
from fastapi import FastAPI, File, UploadFile, HTTPException, Response
from pydantic import BaseModel, Field
from PIL import Image
from transformers import CLIPProcessor, CLIPModel

# 从项目根目录的 .env 文件加载环境变量（文件不存在时静默跳过，不影响运行）。
# load_dotenv 不会覆盖已存在的系统环境变量，仅填充缺失项，便于容器/CI 覆盖配置。
load_dotenv()

# 全局日志配置：输出到标准输出，级别 INFO，便于排查启动与推理过程
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 运行时配置（均支持通过环境变量覆盖）
# ---------------------------------------------------------------------------
# CLIP 模型文件所在本地目录；强制 local_files_only，避免联网下载
MODEL_PATH = os.getenv("CLIP_MODEL_PATH", "/path/to/clip-vit-base-patch32")
# 推理设备：有 CUDA 则用 GPU，否则回退 CPU
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# 上传图片文件大小上限（MB）
MAX_IMAGE_SIZE_MB = int(os.getenv("MAX_IMAGE_SIZE_MB", "10"))
# 图片单边（宽或高）像素上限；用于尺寸校验与解压炸弹阈值
MAX_IMAGE_PIXELS = int(os.getenv("MAX_IMAGE_PIXELS", "4096"))
# 文本最大字符数，作为 Pydantic 校验上限（CLIP 实际 token 上限为 77）
MAX_TEXT_LENGTH = int(os.getenv("MAX_TEXT_LENGTH", "1000"))

# ---------------------------------------------------------------------------
# Rembg 背景去除配置（可选预处理模块）
# ---------------------------------------------------------------------------
# 是否启用 Rembg；默认关闭，不影响现有推理流程
ENABLE_REMBG = os.getenv("ENABLE_REMBG", "false").lower() in ("1", "true", "yes")
# Rembg 使用的模型：u2net（通用）、u2netp（轻量）、u2net_human_seg（人像）、
#   silueta、isnet-general-use、isnet-anime 等
REMBG_MODEL = os.getenv("REMBG_MODEL", "u2net")
# Rembg 模型存放目录；Rembg 底层通过 pooch.retrieve 检查此目录下是否已存在
# {model_name}.onnx，存在且校验和匹配则跳过下载直接使用，否则从 GitHub releases 下载。
# 离线/生产环境应预先将模型文件放入此目录并设置该变量，避免运行时联网。
# 对应 rembg 源码 sessions/base.py 中的 u2net_home() 方法。
U2NET_HOME = os.getenv("U2NET_HOME", os.path.join(os.path.expanduser("~"), ".u2net"))
# 去背景后 RGBA 透明区域填充颜色（white / black），CLIP 需要 3 通道输入
REMBG_FILL_COLOR = os.getenv("REMBG_FILL_COLOR", "white").lower()
# 确保 Rembg 能读取到自定义的模型目录（在 import rembg 之前设置即可生效）
os.environ.setdefault("U2NET_HOME", U2NET_HOME)

# 防止 PIL 解压炸弹：限制单张图片总像素数（宽 × 高）。
# 注意：总像素 = MAX_IMAGE_PIXELS ** 2，与单边尺寸校验保持一致，
# 不应再乘以通道数（旧实现误乘 3 会导致阈值比尺寸校验放宽约 1.73 倍）。
Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS * MAX_IMAGE_PIXELS

# ---------------------------------------------------------------------------
# 全局模型与处理器：在 lifespan 中加载，启动前为 None
# 使用 Optional 类型注解，便于类型检查与 _check_model_ready 守卫
# ---------------------------------------------------------------------------
model: CLIPModel | None = None
processor: CLIPProcessor | None = None
# Rembg 推理会话；仅在 ENABLE_REMBG=True 时加载，否则保持 None
rembg_session: Optional[object] = None


def _check_model_ready() -> None:
    """确保模型和处理器已加载，否则抛出 503 服务不可用。

    在每个推理函数入口调用，避免在模型未就绪时执行推理导致 AttributeError。
    """
    if model is None or processor is None:
        raise HTTPException(
            status_code=503,
            detail="Model is not loaded yet, please retry later",
        )


@asynccontextmanager
async def lifespan(app: FastAPI):
    """FastAPI 生命周期管理：启动时加载模型，关闭时释放资源。

    - CLIP 加载失败时不抛异常（避免进程崩溃），而是将 model/processor 置为 None，
      由 _check_model_ready 返回 503，等待运维介入或重启。
    - Rembg 仅在 ENABLE_REMBG=True 时加载；加载失败不影响 CLIP 服务，
      仅背景去除相关端点返回 503。
    - 关闭阶段显式释放模型对象并清空 CUDA 缓存（仅在卸载时调用，
      切勿在每次推理后调用 empty_cache，否则会引发显存碎片与性能下降）。
    """
    global model, processor, rembg_session
    logger.info("Loading CLIP model from %s on %s", MODEL_PATH, DEVICE)
    try:
        # local_files_only=True：仅使用本地模型文件，禁止联网拉取
        model = CLIPModel.from_pretrained(MODEL_PATH, local_files_only=True).to(DEVICE)
        processor = CLIPProcessor.from_pretrained(MODEL_PATH, local_files_only=True)
        # 切换到评估模式：关闭 Dropout 等训练期行为，保证推理结果稳定
        model.eval()
        logger.info("CLIP model loaded successfully")
    except Exception as e:
        logger.exception("Failed to load CLIP model: %s", e)
        model = None
        processor = None

    # ---- Rembg 背景去除模型（可选）----
    if ENABLE_REMBG:
        try:
            from rembg import new_session
            logger.info("Loading Rembg model: %s", REMBG_MODEL)
            rembg_session = new_session(REMBG_MODEL)
            logger.info("Rembg model loaded successfully")
        except Exception as e:
            logger.exception("Failed to load Rembg model: %s", e)
            rembg_session = None
    else:
        logger.info("Rembg is disabled (ENABLE_REMBG=false)")

    yield
    # ---- 关闭阶段：释放资源 ----
    if model is not None:
        del model
    if processor is not None:
        del processor
    if rembg_session is not None:
        del rembg_session
        rembg_session = None
    if DEVICE == "cuda":
        torch.cuda.empty_cache()
    logger.info("CLIP model unloaded")


app = FastAPI(title="CLIP Image Vectorization Service", version="1.0.0", lifespan=lifespan)


# ---------------------------------------------------------------------------
# 请求 / 响应数据模型
# ---------------------------------------------------------------------------
class EmbeddingResponse(BaseModel):
    """图像向量响应。"""
    embedding: List[float]  # L2 归一化后的向量
    dimension: int          # 向量维度（ViT-B/32 为 512）


class TextEmbeddingRequest(BaseModel):
    """文本向量请求：text 字段必填，长度不超过 MAX_TEXT_LENGTH。"""
    text: str = Field(..., max_length=MAX_TEXT_LENGTH)


class TextEmbeddingResponse(BaseModel):
    """文本向量响应。"""
    embedding: List[float]
    dimension: int


class DualEmbeddingResponse(BaseModel):
    """双模式图像向量响应：同时返回原始向量与去背景向量，及两者余弦相似度。"""
    embedding_raw: List[float]       # 原始图片向量（含背景）
    embedding_nobg: List[float]      # 去背景后图片向量
    dimension: int                   # 向量维度
    similarity: float                # 两种向量的余弦相似度


@app.get("/health")
async def health():
    """健康检查。

    返回模型就绪状态、当前推理设备、模型路径以及 Rembg 背景去除模块状态，
    便于运维监控与 README 文档对齐。
    """
    is_ready = model is not None and processor is not None
    return {
        "status": "ok" if is_ready else "not_ready",
        "device": DEVICE,
        "model_path": MODEL_PATH,
        "rembg_enabled": ENABLE_REMBG,
        "rembg_ready": rembg_session is not None,
        "rembg_model": REMBG_MODEL if ENABLE_REMBG else None,
    }


# ---------------------------------------------------------------------------
# 图片上传与解码工具
# ---------------------------------------------------------------------------
# 分块读取上传文件时的单次读取大小（1MB），兼顾内存占用与读取次数
_UPLOAD_CHUNK_SIZE = 1024 * 1024


async def _read_upload_with_limit(file: UploadFile, max_bytes: int) -> bytes:
    """分块流式读取上传文件，超过 max_bytes 立即中止。

    相比 `await file.read()` 一次性读入内存，此方式可在超大恶意请求
    达到上限时及时抛出 413，避免内存被占满（DoS 防护）。

    Args:
        file: FastAPI 上传文件对象
        max_bytes: 允许的最大字节数

    Returns:
        完整文件内容字节串
    """
    chunks: List[bytes] = []
    total = 0
    while True:
        chunk = await file.read(_UPLOAD_CHUNK_SIZE)
        if not chunk:
            # 读到 EOF，文件传输完毕
            break
        total += len(chunk)
        if total > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"Image too large (max {MAX_IMAGE_SIZE_MB} MB)",
            )
        chunks.append(chunk)
    return b"".join(chunks)


def load_image_from_bytes(data: bytes) -> Image.Image:
    """从字节流加载并校验图片，返回 RGB 模式 PIL 图像。

    处理流程：
      1. 校验非空；
      2. Image.open 仅读取文件头即可获得尺寸，先做尺寸校验，
         避免对超大图片执行完整解码造成内存峰值（DoS 防护）；
      3. img.load() 触发完整解码，同时激活 PIL 解压炸弹检测；
      4. 统一转换为 RGB（CLIP 处理器期望 3 通道输入）。

    注意：尺寸校验抛出的 HTTPException 必须单独 re-raise，
    否则会被后续 `except Exception` 捕获并改写为 400，丢失原始语义。
    """
    if len(data) == 0:
        raise HTTPException(status_code=400, detail="Empty image data")
    try:
        img = Image.open(io.BytesIO(data))
        # 先校验尺寸：Image.open 通常无需完整解码即可读取 header 中的宽高
        if img.width > MAX_IMAGE_PIXELS or img.height > MAX_IMAGE_PIXELS:
            raise HTTPException(
                status_code=400,
                detail=f"Image dimensions too large (max {MAX_IMAGE_PIXELS}px per side)",
            )
        # 强制立即解码：触发解压炸弹检测（像素总数超 Image.MAX_IMAGE_PIXELS 抛错）
        img.load()
        return img.convert("RGB")
    except Image.DecompressionBombError:
        raise HTTPException(
            status_code=400,
            detail="Image exceeds maximum allowed pixel count",
        )
    except HTTPException:
        # 避免上面主动抛出的尺寸校验异常被通用 except 改写
        raise
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid image: {e}")


# ---------------------------------------------------------------------------
# 向量编码核心
# ---------------------------------------------------------------------------
def _l2_normalize(embeds: torch.Tensor) -> List[float]:
    """对向量做 L2 归一化并返回 Python list。

    CLIP 的 get_image_features / get_text_features 输出经投影层后
    并未归一化，需要手动 L2 归一化才能直接用于余弦相似度计算。

    - 沿最后一维计算 L2 范数（keepdim=True 以便广播相除）；
    - clamp(min=1e-12) 防止全零向量导致除零；
    - 取第 0 个样本（本服务每批次固定为 1）转 CPU 并转为 list。
    """
    norm = embeds.norm(p=2, dim=-1, keepdim=True)
    norm = norm.clamp(min=1e-12)
    embeds = embeds / norm
    return embeds[0].cpu().tolist()


@torch.no_grad()
def _encode_image(image: Image.Image) -> List[float]:
    """对单张图片编码，返回 L2 归一化向量。

    使用 @torch.no_grad() 装饰器关闭梯度计算，降低显存占用并加速推理。
    注意：此处不再在每次调用后 torch.cuda.empty_cache()，
    频繁调用会同步 GPU 并造成显存碎片，仅在服务卸载时清理即可。
    """
    _check_model_ready()
    # processor 将 PIL 图片缩放/归一化为模型输入张量，并搬移到目标设备
    pixel_values = processor(images=image, return_tensors="pt")["pixel_values"].to(DEVICE)
    output = model.get_image_features(pixel_values=pixel_values)
    # 兼容不同 transformers 版本：部分版本返回 Tensor，部分返回带 pooler_output 的对象
    features = output.pooler_output if hasattr(output, "pooler_output") else output
    return _l2_normalize(features)


@torch.no_grad()
def _encode_text(text: str) -> List[float]:
    """对单段文本编码，返回 L2 归一化向量。

    truncation=True：CLIP 文本编码器上下文长度仅 77 token，
    超长文本必须截断，否则可能抛出异常或产生非预期行为。
    padding=True：单条文本下虽无实际填充，但保持与批处理一致的健壮写法。
    """
    _check_model_ready()
    inputs = processor(text=[text], return_tensors="pt", padding=True, truncation=True)
    # 将所有输入张量（input_ids / attention_mask 等）搬移到目标设备
    inputs = {k: v.to(DEVICE) for k, v in inputs.items()}
    output = model.get_text_features(**inputs)
    features = output.pooler_output if hasattr(output, "pooler_output") else output
    return _l2_normalize(features)


# ---------------------------------------------------------------------------
# 背景去除（Rembg / U2Net）
# ---------------------------------------------------------------------------
def _check_rembg_ready() -> None:
    """确保 Rembg 会话已加载，否则抛出 503。"""
    if rembg_session is None:
        raise HTTPException(
            status_code=503,
            detail="Background removal model is not loaded (set ENABLE_REMBG=true to enable)",
        )


def _remove_background(image: Image.Image) -> Image.Image:
    """使用 Rembg 去除背景，返回 RGB 模式 PIL 图像。

    Rembg 基于 U2Net 生成前景 alpha 蒙版，输出为 RGBA 图像。
    CLIP 处理器期望 3 通道输入，因此根据 REMBG_FILL_COLOR 将透明区域
    填充为白色或黑色，避免透明通道导致的编码偏差。

    Args:
        image: 输入 RGB 图像

    Returns:
        去背景后的 RGB 图像（透明区域已填充）
    """
    _check_rembg_ready()
    from rembg import remove as rembg_remove
    result = rembg_remove(image, session=rembg_session)
    if result.mode == "RGBA":
        fill_color = (255, 255, 255) if REMBG_FILL_COLOR != "black" else (0, 0, 0)
        background = Image.new("RGB", result.size, fill_color)
        background.paste(result, mask=result.split()[3])
        return background
    return result.convert("RGB")


def _remove_background_rgba(image: Image.Image) -> Image.Image:
    """使用 Rembg 去除背景，保留 RGBA 透明通道（用于 /remove_bg 图片输出端点）。

    Args:
        image: 输入 RGB 图像

    Returns:
        去背景后的 RGBA 图像（透明背景）
    """
    _check_rembg_ready()
    from rembg import remove as rembg_remove
    result = rembg_remove(image, session=rembg_session)
    return result.convert("RGBA") if result.mode != "RGBA" else result


# ---------------------------------------------------------------------------
# HTTP 端点
# ---------------------------------------------------------------------------
@app.post("/image2vec", response_model=EmbeddingResponse)
async def image_to_vector(
    file: UploadFile = File(...),
    remove_bg: bool = False,
):
    """图片转向量端点。

    流程：分块读取并校验大小 -> 解码与尺寸校验 -> (可选) Rembg 去背景 -> 线程池内执行推理。
    推理为阻塞操作，通过 asyncio.to_thread 放入线程池执行，
    避免阻塞事件循环，保证其他请求可并发处理。

    Args:
        file: 上传的图片文件
        remove_bg: 是否在编码前去除背景（需服务端启用 ENABLE_REMBG=true）
    """
    try:
        # 流式读取并在超限时立即返回 413
        data = await _read_upload_with_limit(file, MAX_IMAGE_SIZE_MB * 1024 * 1024)
        # 图片解码（含尺寸/解压炸弹校验）较耗 CPU，放入线程池执行
        image = await asyncio.to_thread(load_image_from_bytes, data)
        # 可选：Rembg 去除背景，减少背景噪声对 CLIP 语义编码的干扰
        if remove_bg:
            image = await asyncio.to_thread(_remove_background, image)
        # 模型推理（GPU/CPU 阻塞），同样放入线程池
        embedding = await asyncio.to_thread(_encode_image, image)
        return EmbeddingResponse(embedding=embedding, dimension=len(embedding))
    finally:
        # 无论成功或异常都关闭上传文件，释放底层资源
        await file.close()


@app.post("/text2vec", response_model=TextEmbeddingResponse)
async def text_to_vector(req: TextEmbeddingRequest):
    """文本转向量端点。

    Pydantic 已校验非空与最大长度；此处额外拦截纯空白文本，
    随后在线程池中执行阻塞推理。
    """
    if not req.text.strip():
        raise HTTPException(status_code=400, detail="Text must not be empty")
    embedding = await asyncio.to_thread(_encode_text, req.text)
    return TextEmbeddingResponse(embedding=embedding, dimension=len(embedding))


@app.post("/remove_bg")
async def remove_background(file: UploadFile = File(...)):
    """去除图片背景端点。

    使用 Rembg (U2Net) 自动分离前景，返回 RGBA PNG 图片（背景透明）。
    适用于抠图、商品图处理等场景，也可作为 CLIP 编码前的可视化预览。

    Returns:
        PNG 图片字节流（media_type="image/png"）
    """
    try:
        data = await _read_upload_with_limit(file, MAX_IMAGE_SIZE_MB * 1024 * 1024)
        image = await asyncio.to_thread(load_image_from_bytes, data)
        result = await asyncio.to_thread(_remove_background_rgba, image)
        # 将 RGBA 图像编码为 PNG 字节流
        buf = io.BytesIO()
        result.save(buf, format="PNG")
        return Response(content=buf.getvalue(), media_type="image/png")
    finally:
        await file.close()


@app.post("/image2vec_dual", response_model=DualEmbeddingResponse)
async def image_to_vector_dual(file: UploadFile = File(...)):
    """双模式图像向量端点。

    对同一张图片同时执行两种编码：
      1. 原始图片直接编码（embedding_raw）
      2. 去背景后编码（embedding_nobg）
    并返回两者余弦相似度，用于评估背景对语义编码的影响程度。
    适用于背景杂乱、主体不突出的图片，辅助判断是否需要去背景预处理。
    """
    try:
        data = await _read_upload_with_limit(file, MAX_IMAGE_SIZE_MB * 1024 * 1024)
        image = await asyncio.to_thread(load_image_from_bytes, data)
        # 原始编码
        embedding_raw = await asyncio.to_thread(_encode_image, image)
        # 去背景后编码
        image_nobg = await asyncio.to_thread(_remove_background, image)
        embedding_nobg = await asyncio.to_thread(_encode_image, image_nobg)
        # 计算余弦相似度（向量已 L2 归一化，点积即为余弦相似度）
        similarity = sum(a * b for a, b in zip(embedding_raw, embedding_nobg))
        return DualEmbeddingResponse(
            embedding_raw=embedding_raw,
            embedding_nobg=embedding_nobg,
            dimension=len(embedding_raw),
            similarity=similarity,
        )
    finally:
        await file.close()


if __name__ == "__main__":
    # 通过环境变量配置监听地址与端口，默认 0.0.0.0:8001
    # reload=False：生产环境关闭热重载，避免重复加载大模型
    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "8001"))
    uvicorn.run("main:app", host=host, port=port, reload=False)
