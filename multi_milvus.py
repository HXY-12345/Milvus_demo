"""
多模态图文检索示例
使用 Visualized-BGE 模型和 Milvus 向量数据库实现图像-文本联合检索
"""

import os
from tqdm import tqdm
from glob import glob
import torch
from visual_bge.visual_bge.modeling import Visualized_BGE
from pymilvus import MilvusClient, FieldSchema, CollectionSchema, DataType
import numpy as np
import cv2
from PIL import Image

# ==================== 1. 全局配置 ====================

# BGE 模型配置：使用 Visualized-BGE 进行多模态编码
MODEL_NAME = "BAAI/bge-base-en-v1.5"           # HuggingFace 模型名称
MODEL_PATH = "./model/Visualized_base_en_v1.5.pth"  # 本地权重文件路径

# 数据路径配置
DATA_DIR = "./data"                     # 数据集根目录

# Milvus 向量数据库配置
COLLECTION_NAME = "multimodal_demo"            # Collection 名称（类似数据库表）
MILVUS_URI = "http://localhost:19530"          # Milvus 服务器地址

# ==================== 2. 工具类定义 ====================
class Encoder:
    """
    多模态编码器类
    使用 Visualized-BGE 模型将图像和文本编码为统一的向量表示
    """
    def __init__(self, model_name: str, model_path: str):
        """
        初始化编码器
        Args:
            model_name: BGE 基础模型名称
            model_path: 预训练权重文件路径
        """
        # 加载 Visualized-BGE 模型（支持图像+文本联合编码）
        self.model = Visualized_BGE(model_name_bge=model_name, model_weight=model_path)
        self.model.eval()  # 设置为评估模式，禁用 dropout 等训练特性

    def encode_query(self, image_path: str, text: str) -> list[float]:
        """
        将图像+文本查询编码为向量
        用于图文联合检索的场景
        Args:
            image_path: 查询图像路径
            text: 查询文本描述
        Returns:
            归一化的嵌入向量 (list[float])
        """
        with torch.no_grad():  # 禁用梯度计算以节省内存
            query_emb = self.model.encode(image=image_path, text=text)
        return query_emb.tolist()[0]  # 转换为 Python 列表

    def encode_image(self, image_path: str) -> list[float]:
        """
        将单个图像编码为向量
        用于构建图像索引
        Args:
            image_path: 图像文件路径
        Returns:
            归一化的嵌入向量 (list[float])
        """
        with torch.no_grad():
            query_emb = self.model.encode(image=image_path)
        return query_emb.tolist()[0]

def visualize_results(query_image_path: str, retrieved_images: list, img_height: int = 300, img_width: int = 300, row_count: int = 3) -> np.ndarray:
    """
    将查询图像和检索结果可视化拼接成一张全景图
    布局：左侧显示查询图像（蓝色边框），右侧网格显示检索结果（带编号）
    Args:
        query_image_path: 查询图像路径
        retrieved_images: 检索到的图像路径列表
        img_height: 单个图像显示高度
        img_width: 单个图像显示宽度
        row_count: 每行显示的图像数量
    Returns:
        拼接后的全景图 (numpy array)
    """
    # 计算全景图尺寸
    panoramic_width = img_width * row_count
    panoramic_height = img_height * row_count
    # 初始化白色背景画布
    panoramic_image = np.full((panoramic_height, panoramic_width, 3), 255, dtype=np.uint8)
    query_display_area = np.full((panoramic_height, img_width, 3), 255, dtype=np.uint8)

    # ---------- 处理查询图像 ----------
    query_pil = Image.open(query_image_path).convert("RGB")
    query_cv = np.array(query_pil)[:, :, ::-1]  # RGB -> BGR (OpenCV 格式)
    resized_query = cv2.resize(query_cv, (img_width, img_height))
    # 添加蓝色边框以突出显示
    bordered_query = cv2.copyMakeBorder(resized_query, 10, 10, 10, 10, cv2.BORDER_CONSTANT, value=(255, 0, 0))
    query_display_area[img_height * (row_count - 1):, :] = cv2.resize(bordered_query, (img_width, img_height))
    cv2.putText(query_display_area, "Query", (10, panoramic_height - 20), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

    # ---------- 处理检索到的图像 ----------
    for i, img_path in enumerate(retrieved_images):
        # 计算当前图像在网格中的位置
        row, col = i // row_count, i % row_count
        start_row, start_col = row * img_height, col * img_width

        retrieved_pil = Image.open(img_path).convert("RGB")
        retrieved_cv = np.array(retrieved_pil)[:, :, ::-1]
        resized_retrieved = cv2.resize(retrieved_cv, (img_width - 4, img_height - 4))
        # 添加黑色边框作为图像间隔
        bordered_retrieved = cv2.copyMakeBorder(resized_retrieved, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=(0, 0, 0))
        panoramic_image[start_row:start_row + img_height, start_col:start_col + img_width] = bordered_retrieved

        # 在图像左上角添加排名编号（红色）
        cv2.putText(panoramic_image, str(i), (start_col + 10, start_row + 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    # 横向拼接查询区域和结果区域
    return np.hstack([query_display_area, panoramic_image])

# ==================== 3. 初始化客户端 ====================
print("--> 正在初始化编码器和Milvus客户端...")
encoder = Encoder(MODEL_NAME, MODEL_PATH)      # 初始化多模态编码器
milvus_client = MilvusClient(uri=MILVUS_URI)   # 连接 Milvus 服务器

# ==================== 4. 创建 Milvus Collection ====================
print(f"\n--> 正在创建 Collection '{COLLECTION_NAME}'")

# 如果已存在同名 Collection，先删除（避免冲突）
if milvus_client.has_collection(COLLECTION_NAME):
    milvus_client.drop_collection(COLLECTION_NAME)
    print(f"已删除已存在的 Collection: '{COLLECTION_NAME}'")

# 获取数据集路径并验证
image_list = glob(os.path.join(DATA_DIR, "dragon", "*.png"))
if not image_list:
    raise FileNotFoundError(f"在 {DATA_DIR}/dragon/ 中未找到任何 .png 图像。")

# 获取向量维度（通过编码第一张图像）
dim = len(encoder.encode_image(image_list[0]))

# 定义 Collection 的字段结构（类似数据库表结构）
fields = [
    # 主键：自增整数 ID
    FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=True),
    # 向量字段：存储图像嵌入向量
    FieldSchema(name="vector", dtype=DataType.FLOAT_VECTOR, dim=dim),
    # 元数据字段：存储图像路径（用于结果展示）
    FieldSchema(name="image_path", dtype=DataType.VARCHAR, max_length=512),
]

# 创建集合 Schema（定义数据结构）
schema = CollectionSchema(fields, description="多模态图文检索")
print("Schema 结构:")
print(schema)

# 创建 Collection
milvus_client.create_collection(collection_name=COLLECTION_NAME, schema=schema)
print(f"成功创建 Collection: '{COLLECTION_NAME}'")
print("Collection 结构:")
print(milvus_client.describe_collection(collection_name=COLLECTION_NAME))

# ==================== 5. 准备并插入数据 ====================
print(f"\n--> 正在向 '{COLLECTION_NAME}' 插入数据")

# 遍历所有图像，生成向量嵌入
data_to_insert = []
for image_path in tqdm(image_list, desc="生成图像嵌入"):
    vector = encoder.encode_image(image_path)  # 编码图像为向量
    data_to_insert.append({"vector": vector, "image_path": image_path})

# 批量插入数据到 Milvus
if data_to_insert:
    result = milvus_client.insert(collection_name=COLLECTION_NAME, data=data_to_insert)
    print(f"成功插入 {result['insert_count']} 条数据。")

# ==================== 6. 创建向量索引 ====================
print(f"\n--> 正在为 '{COLLECTION_NAME}' 创建索引")

# 准备索引参数
index_params = milvus_client.prepare_index_params()
# 为向量字段创建 HNSW 索引（高性能近似最近邻算法）
index_params.add_index(
    field_name="vector",              # 要索引的字段
    index_type="HNSW",                # 索引类型：Hierarchical Navigable Small World
    metric_type="COSINE",             # 距离度量：余弦相似度
    params={"M": 16, "efConstruction": 256}  # HNSW 参数：M=每个节点连接数, efConstruction=构建时搜索范围
)

milvus_client.create_index(collection_name=COLLECTION_NAME, index_params=index_params)
print("成功为向量字段创建 HNSW 索引。")
print("索引详情:")
print(milvus_client.describe_index(collection_name=COLLECTION_NAME, index_name="vector"))

# 加载 Collection 到内存（必须加载后才能执行搜索）
milvus_client.load_collection(collection_name=COLLECTION_NAME)
print("已加载 Collection 到内存中。")

# ==================== 7. 执行多模态检索 ====================
print(f"\n--> 正在 '{COLLECTION_NAME}' 中执行检索")

# 准备查询：图像 + 文本（图文联合检索）
query_image_path = os.path.join(DATA_DIR, "dragon", "query.png")
query_text = "一条龙"
query_vector = encoder.encode_query(image_path=query_image_path, text=query_text)

# 执行向量相似度搜索
search_results = milvus_client.search(
    collection_name=COLLECTION_NAME,
    anns_field="vector",
    data=[query_vector],                  # 查询向量列表
    output_fields=["image_path"],          # 返回的字段
    limit=5,                               # 返回 Top-K 结果
    search_params={"metric_type": "COSINE", "params": {"ef": 128}}  # 搜索参数
)[0]  # 取第一个查询的结果（我们只传了一个向量）

# 提取检索结果的图像路径
retrieved_images = []
print("检索结果:")
for i, hit in enumerate(search_results):
    print(f"  Top {i+1}: ID={hit['id']}, 距离={hit['distance']:.4f}, 路径='{hit['entity']['image_path']}'")
    retrieved_images.append(hit['entity']['image_path'])

# ==================== 8. 可视化与资源清理 ====================
print(f"\n--> 正在可视化结果并清理资源")

# 生成并保存结果可视化图
if not retrieved_images:
    print("没有检索到任何图像。")
else:
    # 创建全景图（查询图 + 检索结果）
    panoramic_image = visualize_results(query_image_path, retrieved_images)
    combined_image_path = os.path.join(DATA_DIR, "search_result.png")
    cv2.imwrite(combined_image_path, panoramic_image)
    print(f"结果图像已保存到: {combined_image_path}")
    Image.open(combined_image_path).show()

# 清理资源：释放内存并删除测试 Collection
milvus_client.release_collection(collection_name=COLLECTION_NAME)
print(f"已从内存中释放 Collection: '{COLLECTION_NAME}'")
# milvus_client.drop_collection(COLLECTION_NAME)
# print(f"已删除 Collection: '{COLLECTION_NAME}'")
