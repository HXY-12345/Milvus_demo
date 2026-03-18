# Milvus 多模态图文检索系统

基于 Visualized-BGE 多模态编码器和 Milvus 向量数据库实现的图像-文本联合检索系统。

## 功能特点

- 支持纯图像检索
- 支持纯文本检索
- 支持图像+文本联合检索（多模态）
- 自动生成检索结果可视化
- 基于 HNSW 索引的高性能向量搜索

## 项目结构

```
Milvus/
├── data/                   # 数据目录
│   ├── dragon/            # 示例图像数据
│   ├── imgs/              # 其他图像
│   ├── pdf/               # PDF 文档
│   └── excel/             # Excel 文件
├── model/                 # 模型权重目录
│   └── Visualized_base_en_v1.5.pth
├── visual_bge/            # Visualized-BGE 模型代码
│   └── visual_bge/
│       ├── modeling.py    # 多模态编码器实现
│       └── eva_clip/      # EVA-CLIP 视觉编码器
├── multi_milvus.py        # 多模态检索示例（主程序）
├── testConnect.py         # Milvus 连接测试
├── download_model.py      # 模型下载脚本
└── .gitignore             # Git 忽略配置
```

## 环境要求

- Python >= 3.8
- CUDA (推荐，用于 GPU 加速)

## 安装依赖

### 1. 安装 PyTorch 和 torchvision

访问 [PyTorch 官网](https://pytorch.org/get-started/locally/) 获取适合你系统的安装命令。

例如（CUDA 12.4）：
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
```

### 2. 安装项目依赖

```bash
pip install pymilvus tqdm opencv-python pillow timm einops ftfy transformers
```

| 依赖包 | 用途 |
|--------|------|
| pymilvus | Milvus 向量数据库客户端 |
| torch | PyTorch 深度学习框架 |
| torchvision | 视觉模型库 |
| transformers | HuggingFace 模型库 |
| timm | PyTorch Image Models |
| opencv-python | 图像处理 |
| pillow | 图像读写 |
| tqdm | 进度条显示 |

### 3. 启动 Milvus 服务

使用 Docker 启动 Milvus（单机版）：

```bash
docker run -d --name milvus-standalone \
  -p 19530:19530 \
  -p 9091:9091 \
  -v $(pwd)/volumes/milvus:/var/lib/milvus \
  milvusdb/milvus:latest
```

验证连接：
```bash
python testConnect.py
```

## 使用方法

### 1. 下载模型权重

将 `Visualized_base_en_v1.5.pth` 放入 `model/` 目录，或运行：
```bash
python download_model.py
```

### 2. 准备数据

将待检索的图像放入 `data/dragon/` 目录，确保：
- 图像格式为 `.png`
- 包含查询图像（如 `query.png`）

### 3. 运行检索

```bash
python multi_milvus.py
```

### 4. 查看结果

检索结果会保存在 `data/search_result.png`，并自动打开显示。

## 代码示例

### 基本使用

```python
from visual_bge.visual_bge.modeling import Visualized_BGE
from pymilvus import MilvusClient

# 初始化编码器
encoder = Visualized_BGE(
    model_name_bge="BAAI/bge-base-en-v1.5",
    model_weight="./model/Visualized_base_en_v1.5.pth"
)

# 编码查询
query_vector = encoder.encode(
    image="path/to/query.png",
    text="一条龙"
)

# Milvus 搜索
client = MilvusClient(uri="http://localhost:19530")
results = client.search(
    collection_name="multimodal_demo",
    data=[query_vector.tolist()[0]],
    limit=5
)
```

## 配置说明

在 `multi_milvus.py` 中可修改以下配置：

```python
# 模型配置
MODEL_NAME = "BAAI/bge-base-en-v1.5"
MODEL_PATH = "./model/Visualized_base_en_v1.5.pth"

# 数据路径
DATA_DIR = "./data"

# Milvus 配置
COLLECTION_NAME = "multimodal_demo"
MILVUS_URI = "http://localhost:19530"

# 搜索参数
limit = 5                                    # Top-K 结果数量
search_params = {
    "metric_type": "COSINE",                 # 相似度度量
    "params": {"ef": 128}                    # HNSW 搜索参数
}
```

## 常见问题

### Q: 提示 ModuleNotFoundError: No module named 'timm'
```bash
pip install timm einops ftfy transformers
```

### Q: PyTorch 和 torchvision 版本不兼容
访问 [PyTorch 官网](https://pytorch.org/get-started/locally/) 获取匹配的版本并重新安装。

### Q: Milvus 连接失败
检查 Milvus 服务是否正常运行：
```bash
docker ps | grep milvus
```

## 参考资料

- [Milvus 官方文档](https://milvus.io/docs)
- [Visualized-BGE](https://github.com/FlagOpen/FlagEmbedding/tree/master/research/visual_bge)
- [BAAI/bge-base-en-v1.5](https://huggingface.co/BAAI/bge-base-en-v1.5)

## License

MIT
