# CLIP ViT-B/32 Vectorization Service

FastAPI 服务，将 [OpenAI CLIP](https://openai.com/research/clip) ViT-B/32 模型封装为 HTTP API，提供图片和文本的向量化能力。所有向量经过 L2 归一化，可直接用于余弦相似度计算、以图搜图、零样本分类等场景。

服务集成了 [Rembg](https://github.com/danielgatis/rembg)（基于 U2Net）作为可选的图像预处理模块，支持在 CLIP 编码前自动去除图片背景，减少杂乱背景噪声对语义特征的稀释。通过环境变量 `ENABLE_REMBG` 控制是否启用，默认关闭不影响现有流程。

## 环境要求

- Python ≥ 3.10
- PyTorch ≥ 1.9（推荐 CUDA，CPU 也可运行）
- 本地已下载的 CLIP ViT-B/32 模型文件

## 快速开始

```bash
pip install -r requirements.txt

# 复制环境变量模板并按需修改
cp .env.example .env
# 编辑 .env，至少设置 CLIP_MODEL_PATH 指向本地模型目录

python main.py
```

服务启动时通过 `python-dotenv` 自动读取项目根目录的 `.env` 文件，也支持通过系统环境变量覆盖（系统变量优先级更高）。`.env` 已被 `.gitignore` 忽略，不会提交到仓库。

服务默认监听 `0.0.0.0:8001`，可通过 `HOST` 和 `PORT` 环境变量修改。

## 配置

| 环境变量 | 默认值 | 说明 |
|---|---|---|
| `CLIP_MODEL_PATH` | `/path/to/clip-vit-base-patch32` | CLIP 模型文件所在目录 |
| `HOST` | `0.0.0.0` | 服务监听地址 |
| `PORT` | `8001` | 服务端口 |
| `MAX_IMAGE_SIZE_MB` | `10` | 上传图片文件大小上限 |
| `MAX_IMAGE_PIXELS` | `4096` | 图片宽/高像素上限（单边） |
| `ENABLE_REMBG` | `false` | 是否启用 Rembg 背景去除模块 |
| `REMBG_MODEL` | `u2net` | Rembg 模型（u2net / u2netp / u2net_human_seg / silueta 等） |
| `U2NET_HOME` | `~/.u2net` | Rembg 模型存放目录；预置模型文件可跳过运行时联网下载 |
| `REMBG_FILL_COLOR` | `white` | 去背景后透明区域填充色（white / black） |

## API

### GET /health

健康检查，返回当前使用的设备、模型路径以及 Rembg 背景去除模块状态。

```bash
curl http://127.0.0.1:8001/health
```

```json
{"status": "ok", "device": "cuda", "model_path": "/path/to/clip-vit-base-patch32", "rembg_enabled": true, "rembg_ready": true, "rembg_model": "u2net"}
```

### POST /image2vec

上传图片，返回 L2 归一化的 512 维向量。

支持可选查询参数 `remove_bg`（默认 `false`）：设为 `true` 时在编码前使用 Rembg 去除背景，减少杂乱背景对语义编码的干扰（需服务端启用 `ENABLE_REMBG=true`）。

```bash
# 常规编码
curl -F "file=@demo.jpg" http://127.0.0.1:8001/image2vec

# 去背景后编码
curl -F "file=@demo.jpg" "http://127.0.0.1:8001/image2vec?remove_bg=true"
```

```json
{
  "embedding": [0.012, -0.034, 0.007, ...],
  "dimension": 512
}
```

大小超过 `MAX_IMAGE_SIZE_MB` 或像素超过 `MAX_IMAGE_PIXELS` 会返回 413 / 400。

### POST /text2vec

输入文本，返回 L2 归一化的 512 维向量。

```bash
curl -X POST http://127.0.0.1:8001/text2vec \
  -H "Content-Type: application/json" \
  -d '{"text": "a cute cat"}'
```

```json
{
  "embedding": [0.021, -0.015, 0.003, ...],
  "dimension": 512
}
```

空文本返回 400。

### POST /remove_bg

使用 Rembg (U2Net) 去除图片背景，返回 RGBA PNG 图片（背景透明）。需启用 `ENABLE_REMBG=true`，否则返回 503。

```bash
curl -F "file=@demo.jpg" http://127.0.0.1:8001/remove_bg -o demo_nobg.png
```

适用于抠图、商品图处理等场景，也可作为 CLIP 编码前的可视化预览。

### POST /image2vec_dual

双模式图像向量编码：对同一张图片同时返回含背景向量（`embedding_raw`）与去背景向量（`embedding_nobg`），以及两者的余弦相似度（`similarity`）。需启用 `ENABLE_REMBG=true`，否则返回 503。

```bash
curl -F "file=@demo.jpg" http://127.0.0.1:8001/image2vec_dual
```

```json
{
  "embedding_raw": [0.012, -0.034, ...],
  "embedding_nobg": [0.008, -0.041, ...],
  "dimension": 512,
  "similarity": 0.8723
}
```

`similarity` 越低说明背景对语义编码影响越大，建议在检索流水线中启用去背景预处理。

## 验证

```bash
python client_example.py
```

期望输出：

```
Health: {'status': 'ok', 'device': 'cuda', 'model_path': '/path/to/clip-vit-base-patch32', 'rembg_enabled': True, 'rembg_ready': True, 'rembg_model': 'u2net'}
Image embedding dim: 512
Image embedding (first 8 dims): [0.012, -0.034, ...]
Text embedding dim: 512
Text embedding (first 8 dims): [0.021, -0.015, ...]

--- Background Removal (Rembg) ---
Background removed, saved to demo_nobg.png

--- Image2vec with remove_bg=true ---
Image embedding (no bg) dim: 512
Image embedding (no bg, first 8 dims): [0.008, -0.041, ...]

--- Image2vec Dual (raw vs no-bg) ---
Dimension: 512
Similarity (raw vs no-bg): 0.8723
Raw embedding (first 8 dims): [0.012, -0.034, ...]
No-bg embedding (first 8 dims): [0.008, -0.041, ...]
```

## 许可证

MIT
