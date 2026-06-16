# CLIP ViT-B/32 Vectorization Service

FastAPI 服务，将 [OpenAI CLIP](https://openai.com/research/clip) ViT-B/32 模型封装为 HTTP API，提供图片和文本的向量化能力。所有向量经过 L2 归一化，可直接用于余弦相似度计算、以图搜图、零样本分类等场景。

## 环境要求

- Python ≥ 3.10
- PyTorch ≥ 1.9（推荐 CUDA，CPU 也可运行）
- 本地已下载的 CLIP ViT-B/32 模型文件

## 快速开始

```bash
pip install -r requirements.txt
export CLIP_MODEL_PATH=/path/to/clip-vit-base-patch32
python main.py
```

服务默认监听 `0.0.0.0:8001`，可通过 `HOST` 和 `PORT` 环境变量修改。

## 配置

| 环境变量 | 默认值 | 说明 |
|---|---|---|
| `CLIP_MODEL_PATH` | `/path/to/clip-vit-base-patch32` | CLIP 模型文件所在目录 |
| `HOST` | `0.0.0.0` | 服务监听地址 |
| `PORT` | `8001` | 服务端口 |
| `MAX_IMAGE_SIZE_MB` | `10` | 上传图片文件大小上限 |
| `MAX_IMAGE_PIXELS` | `4096` | 图片宽/高像素上限（单边） |

## API

### GET /health

健康检查，同时返回当前使用的设备和模型路径。

```bash
curl http://127.0.0.1:8001/health
```

```json
{"status": "ok", "device": "cuda", "model_path": "/path/to/clip-vit-base-patch32"}
```

### POST /image2vec

上传图片，返回 L2 归一化的 512 维向量。

```bash
curl -F "file=@demo.jpg" http://127.0.0.1:8001/image2vec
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

## 验证

```bash
python client_example.py
```

期望输出：

```
Health: {'status': 'ok', 'device': 'cuda', 'model_path': '/path/to/clip-vit-base-patch32'}
Image embedding dim: 512
Image embedding (first 8 dims): [0.012, -0.034, ...]
Text embedding dim: 512
Text embedding (first 8 dims): [0.021, -0.015, ...]
```

## 许可证

MIT
