"""
Visualized-BGE 多模态编码器模型
支持图像和文本的联合编码，用于图文检索、图文匹配等任务
"""

import os
import logging
from dataclasses import dataclass
from typing import Optional, Tuple
import torch
import torch.distributed as dist
from torch import nn, Tensor
from transformers import AutoModel, AutoTokenizer, AutoConfig
from transformers.file_utils import ModelOutput

from .eva_clip import create_eva_vision_and_transforms
from PIL import Image

logger = logging.getLogger(__name__)


@dataclass
class EncoderOutput(ModelOutput):
    """编码器输出数据类"""
    q_reps: Optional[Tensor] = None  # 查询表示 (query representations)
    c_reps: Optional[Tensor] = None  # 候选表示 (candidate representations)
    loss: Optional[Tensor] = None    # 损失值
    scores: Optional[Tensor] = None  # 相似度分数


class Visualized_BGE(nn.Module):
    """
    Visualized-BGE 多模态编码器
    结合 BGE 文本编码器和 EVA-CLIP 视觉编码器，实现图像-文本联合表示学习
    """
    def __init__(self,
                 model_name_bge: str = None,
                 model_weight = None,         # 模型权重文件路径
                 normlized: bool = True,      # 是否对向量进行 L2 归一化
                 sentence_pooling_method: str = 'cls',  # 句子池化方法: 'cls' 或 'mean'
                 negatives_cross_device: bool = False,  # 是否跨设备收集负样本（分布式训练）
                 temperature: float = 0.02,   # 温度参数，用于缩放相似度
                 from_pretrained=None,        # 本地配置文件和模型路径
                 ):
        super().__init__()

        # 参数校验
        assert 'bge' in model_name_bge
        assert model_weight is not None

        self.model_name_bge = model_name_bge
        
        # ========== 模型配置：根据 BGE 版本选择对应的 EVA-CLIP 视觉编码器 ==========
        if 'bge-base-en-v1.5' in model_name_bge:
            model_name_eva = "EVA02-CLIP-B-16"  # 使用 B-16 视觉模型
            self.hidden_dim = 768   # 隐藏层维度
            self.depth = 12         # Transformer 层数
        elif 'bge-m3' in model_name_bge:
            model_name_eva = "EVA02-CLIP-L-14"  # 使用 L-14 视觉模型（更大）
            self.hidden_dim = 1024
            self.depth = 24
        else:
            raise Exception(f'Unavailable model_name {model_name_bge}')
        
        # ========== 加载 BGE 文本编码器 ==========
        if not from_pretrained:
            # 从 HuggingFace 加载配置并初始化空模型（不下载权重）
            bge_config = AutoConfig.from_pretrained(model_name_bge)
            bge = AutoModel.from_config(bge_config)
        else:
            print("Loading from local path.")
            bge_config = AutoConfig.from_pretrained(from_pretrained, local_files_only=True)
            bge = AutoModel.from_config(bge_config)

        # 提取 BGE 的各个组件
        self.bge_encoder = bge.encoder          # Transformer 编码器
        self.bge_embeddings = bge.embeddings    # 词嵌入层
        self.bge_pooler = bge.pooler            # 池化层

        # ========== 加载 EVA-CLIP 视觉编码器 ==========
        self.model_visual, self.preprocess_train, self.preprocess_val = create_eva_vision_and_transforms(
            model_name_eva,
            force_custom_clip=True)

        # 视觉特征投影层：将视觉特征投影到文本空间
        self.visual_proj = nn.Linear(self.hidden_dim, self.hidden_dim)


        # 损失函数
        self.cross_entropy = nn.CrossEntropyLoss(reduction='mean')

        # 保存配置参数
        self.normlized = normlized
        self.sentence_pooling_method = sentence_pooling_method
        self.temperature = temperature

        # 如果不使用归一化，则温度参数设为 1.0（使用内积计算相似度）
        if not normlized:
            self.temperature = 1.0
            logger.info("reset temperature = 1.0 due to using inner product to compute similarity")

        # ========== 分布式训练配置 ==========
        self.negatives_cross_device = negatives_cross_device
        if self.negatives_cross_device:
            if not dist.is_initialized():
                raise ValueError('Distributed training has not been initialized for representation all gather.')

            self.process_rank = dist.get_rank()      # 当前进程排名
            self.world_size = dist.get_world_size()  # 总进程数

        # 加载预训练权重
        self.load_model(model_weight)

        # ========== 加载分词器 ==========
        if not from_pretrained:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name_bge, use_fast=False)
        else:
            self.tokenizer = AutoTokenizer.from_pretrained(from_pretrained, use_fast=False)

        # ========== 设备配置 ==========
        if torch.cuda.is_available():
            self.device = torch.device('cuda')
            self.to(self.device)
        else:
            self.device = torch.device('cpu')
        self.dtype = next(bge.parameters()).dtype  # 获取模型数据类型

    def load_model(self, model_weight):
        """从文件加载模型权重"""
        self.load_state_dict(torch.load(model_weight, map_location='cpu'))

    def gradient_checkpointing_enable(self, **kwargs):
        """启用梯度检查点以节省显存（训练时使用）"""
        # self.bge_encoder.gradient_checkpointing_enable()
        self.model_visual.set_grad_checkpointing(True)
    
    
    def encode(self, image=None, text=None):
        """
        统一编码接口：支持图像、文本、图文联合编码
        用于推理阶段的便捷接口
        Args:
            image: 图像路径或 None
            text: 文本字符串或 None
        Returns:
            编码后的向量表示
        """
        if image is not None:
            # 加载并预处理图像
            image = self.preprocess_val(Image.open(image)).unsqueeze(0)

            if text is not None:
                # 图文联合编码
                text = self.tokenizer(text, return_tensors="pt", padding=True)
                return self.encode_mm(image.to(self.device), text.to(self.device))
            else:
                # 纯图像编码
                return self.encode_image(image.to(self.device))
        else:
            if text is not None:
                # 纯文本编码
                text = self.tokenizer(text, return_tensors="pt", padding=True)
                return self.encode_text(text.to(self.device))
            else:
                return None
        
    
    def get_extended_attention_mask(
        self, attention_mask: Tensor, input_shape: Tuple[int], device: torch.device = None, dtype: torch.float = torch.float16
    ) -> Tensor:
        """
        创建可广播的注意力掩码，使未来和被遮蔽的 token 被忽略
        将 2D 掩码扩展为 4D 以供多头注意力使用

        Arguments:
            attention_mask: 注意力掩码，1 表示需要关注的 token，0 表示忽略
            input_shape: 输入的形状
            device: 张量所在设备
            dtype: 数据类型

        Returns:
            扩展后的注意力掩码，形状为 [batch_size, num_heads, seq_length, seq_length]
        """
        # 如果是 3D 掩码 [batch_size, from_seq_length, to_seq_length]
        if attention_mask.dim() == 3:
            extended_attention_mask = attention_mask[:, None, :, :]
        elif attention_mask.dim() == 2:
            # 2D 填充掩码 [batch_size, seq_length]
            # 扩展为 [batch_size, 1, 1, seq_length] 以广播到所有注意力头
            extended_attention_mask = attention_mask[:, None, None, :]
        else:
            raise ValueError(
                f"Wrong shape for input_ids (shape {input_shape}) or attention_mask (shape {attention_mask.shape})"
            )

        # 将掩码转换为注意力分数的偏移量：
        # 1.0 -> 0.0 (保留)，0.0 -> -inf (屏蔽)
        extended_attention_mask = extended_attention_mask.to(dtype=dtype)  # fp16 兼容
        extended_attention_mask = (1.0 - extended_attention_mask) * torch.finfo(dtype).min

        return extended_attention_mask

    def sentence_embedding(self, hidden_state, mask):
        """
        对序列进行池化，获得句子级表示
        Args:
            hidden_state: [batch_size, seq_len, hidden_dim] Transformer 输出
            mask: [batch_size, seq_len] 注意力掩码
        Returns:
            [batch_size, hidden_dim] 句子表示
        """
        if self.sentence_pooling_method == 'mean':
            # 平均池化：对非 padding token 取平均
            s = torch.sum(hidden_state * mask.unsqueeze(-1).float(), dim=1)
            d = mask.sum(axis=1, keepdim=True).float()
            return s / d
        elif self.sentence_pooling_method == 'cls':
            # CLS 池化：直接使用 [CLS] token 的表示
            return hidden_state[:, 0]

    
    def encode_text(self, texts):
        """
        纯文本编码
        Args:
            texts: 分词后的文本输入，包含 input_ids 和 attention_mask
        Returns:
            文本向量表示 [batch_size, hidden_dim]
        """
        input_ids = texts['input_ids']
        attention_mask = texts['attention_mask']

        input_shape = input_ids.size()
        device = input_ids.device

        token_type_ids = torch.zeros(input_shape, dtype=torch.long, device=device)
        head_mask = [None] * self.depth
        extended_attention_mask: torch.Tensor = self.get_extended_attention_mask(attention_mask, input_shape).to(self.dtype)

        # 词嵌入
        embedding_output = self.bge_embeddings(
            input_ids=input_ids,
            position_ids=None,
            token_type_ids=token_type_ids,
            inputs_embeds=None,
            past_key_values_length=0,
        )
        # Transformer 编码
        encoder_outputs = self.bge_encoder(
            embedding_output,
            attention_mask=extended_attention_mask,
            head_mask=head_mask,
            encoder_hidden_states=None,
            encoder_attention_mask=None,
            past_key_values=None,
            use_cache=False,
            output_attentions=False,
            output_hidden_states=False,
            return_dict=True,
        )
        sequence_output = encoder_outputs[0]

        # 池化获得句子级表示
        t_reps = self.sentence_embedding(sequence_output, texts['attention_mask'])
        # L2 归一化
        if self.normlized:
            t_reps = torch.nn.functional.normalize(t_reps, dim=-1)
        return t_reps.contiguous()

    def encode_mm(self, images: torch.Tensor, texts):
        """
        多模态编码：图像 + 文本联合编码
        序列结构: [CLS] + 图像 tokens + 文本 tokens
        Args:
            images: 预处理后的图像张量
            texts: 分词后的文本输入
        Returns:
            图文联合向量表示 [batch_size, hidden_dim]
        """
        # ========== 提取图像特征 ==========
        img_token_emb = self.img_token_embedding(images)  # [B, Patch_num, C]
        img_token_emb = img_token_emb[:, 1:]              # 去除图像 CLS token
        img_token_emb = self.visual_proj(img_token_emb)   # 投影到文本空间
        device = img_token_emb.device

        img_token_len = img_token_emb.size()[1]

        # 为图像 tokens 添加位置嵌入
        # 位置规划: CLS(pos=0) + 图像 tokens(pos=1~n) + 文本 tokens
        img_token_position_ids = torch.arange(1, 1 + img_token_len).to(device=device)
        img_position_embeddings = self.bge_embeddings.position_embeddings(img_token_position_ids)
        img_token_emb = img_token_emb + img_position_embeddings
        img_token_emb = self.bge_embeddings.LayerNorm(img_token_emb)

        # ========== 处理文本 prompt ==========
        prompt_input_ids = texts['input_ids']
        prompt_attention_mask = texts['attention_mask']
        prom_input_shape = prompt_input_ids.size()

        batch_size = prom_input_shape[0]
        prompt_len = prom_input_shape[1]
        prompt_start = 1 + img_token_len  # 文本起始位置（跳过 CLS 和图像 tokens）

        # 构造文本位置 ID
        cls_id = torch.tensor([0]).to(device=device)  # CLS 位置为 0
        prompt_position_ids = torch.arange(prompt_start, prompt_start + prompt_len - 1).to(device=device)
        prompt_position_ids = torch.cat([cls_id, prompt_position_ids]).to(device=device)

        # 获取文本嵌入
        prompt_token_type_ids = torch.zeros(prom_input_shape, dtype=torch.long, device=device)
        prompt_embedding_output = self.bge_embeddings(
            input_ids=prompt_input_ids,
            position_ids=prompt_position_ids,
            token_type_ids=prompt_token_type_ids,
            inputs_embeds=None,
            past_key_values_length=0,
        )  # [B, T, C]

        # ========== 拼接多模态序列 ==========
        cls_token = prompt_embedding_output[:, 0:1, :]  # 提取 CLS token
        prompt_embedding_output = prompt_embedding_output[:, 1:]  # 剩余文本 tokens

        # 拼接顺序: [CLS] + 图像 tokens + 文本 tokens
        prompt_img_embedding = torch.cat([cls_token, img_token_emb, prompt_embedding_output], dim=1)

        # 构造对应的注意力掩码
        img_attention_mask = torch.ones(batch_size, img_token_len, device=device)
        prom_img_attention_mask = torch.cat([img_attention_mask, prompt_attention_mask], dim=1)
        prom_img_input_shape = prompt_img_embedding.size()

        head_mask = [None] * self.depth
        extended_attention_mask: torch.Tensor = self.get_extended_attention_mask(prom_img_attention_mask, prom_img_input_shape).to(self.dtype)

        # ========== Transformer 编码 ==========
        encoder_outputs = self.bge_encoder(
            prompt_img_embedding,
            attention_mask=extended_attention_mask,
            head_mask=head_mask,
            encoder_hidden_states=None,
            encoder_attention_mask=None,
            past_key_values=None,
            use_cache=False,
            output_attentions=False,
            output_hidden_states=False,
            return_dict=True,
        )
        sequence_output = encoder_outputs[0]

        # 池化和归一化
        prompt_img_reps = self.sentence_embedding(sequence_output, prom_img_attention_mask)
        if self.normlized:
            prompt_img_reps = torch.nn.functional.normalize(prompt_img_reps, dim=-1)
        return prompt_img_reps

    def compute_similarity(self, q_reps, p_reps):
        """
        计算查询和候选表示之间的相似度矩阵
        Args:
            q_reps: 查询表示 [batch_size, hidden_dim]
            p_reps: 候选表示 [batch_size, hidden_dim] 或 [num_candidates, hidden_dim]
        Returns:
            相似度矩阵 [batch_size, batch_size] 或 [batch_size, num_candidates]
        """
        if len(p_reps.size()) == 2:
            return torch.matmul(q_reps, p_reps.transpose(0, 1))
        return torch.matmul(q_reps, p_reps.transpose(-2, -1))

    def img_token_embedding(self, images):
        """
        使用 EVA-CLIP 编码图像，获取 patch 级别的特征
        Args:
            images: 图像张量
        Returns:
            图像 token 嵌入 [B, Patch_num, C]
        """
        if images is None:
            return None
        img_token_emb = self.model_visual.encode_image(images, normalize=False)  # [B, Patch_num, C]
        return img_token_emb.contiguous()

    def encode_image(self, images):
        """
        纯图像编码（使用空文本作为 prompt）
        Args:
            images: 图像张量
        Returns:
            图像向量表示
        """
        if images is None:
            return None

        batch_size = images.shape[0]
        prompts = [""] * batch_size  # 使用空字符串作为 prompt

        prompts = self.tokenizer(prompts, return_tensors="pt", padding=True)
        prompts = prompts.to(images.device)
        img_reps = self.encode_mm(images, prompts)
        return img_reps
    
    def forward(self, mm_it_query=None, image_candidate=None, text_candidate=None, text_query=None, mm_it_candidate=None, task_type=None):
        """
        前向传播：支持多种训练任务类型
        """
        # for stage-2 training
        if task_type == "edit_image":
            # 任务：图文查询 -> 图像候选
            mm_query_reps = self.encode_mm(mm_it_query[0], mm_it_query[1])
            image_candi_reps = self.encode_image(image_candidate)
            query_reps = mm_query_reps
            candi_reps = image_candi_reps

        elif task_type == "t2it":
            # 任务：文本查询 -> 多模态候选
            text_query_reps = self.encode_text(text_query)
            mmit_candi_reps = self.encode_mm(mm_it_candidate[0], mm_it_candidate[1])
            query_reps = text_query_reps
            candi_reps = mmit_candi_reps
            

        if self.training:
            # 跨设备收集负样本（分布式训练）
            if self.negatives_cross_device:
                query_reps = self._dist_gather_tensor(query_reps)
                candi_reps = self._dist_gather_tensor(candi_reps)

            # 计算相似度分数
            scores = self.compute_similarity(query_reps, candi_reps)
            scores = scores / self.temperature  # 温度缩放
            scores = scores.view(query_reps.size(0), -1)

            # 构造目标标签（对角线为正样本）
            target = torch.arange(scores.size(0), device=scores.device, dtype=torch.long)
            target = target * (candi_reps.size(0) // query_reps.size(0))

            loss_edit = self.compute_loss(scores, target)
            loss = loss_edit

            logging.info("task types: %s; loss: %s" % (task_type, str(loss_edit)))
        else:
            # 推理模式：只计算相似度
            scores = self.compute_similarity(query_reps, candi_reps)
            loss = None
        return EncoderOutput(
            loss=loss,
            scores=scores,
            q_reps=query_reps,
            c_reps=candi_reps,
        )

    def compute_loss(self, scores, target):
        """使用交叉熵损失计算对比学习损失"""
        return self.cross_entropy(scores, target)

    def _dist_gather_tensor(self, t: Optional[torch.Tensor]):
        """
        在分布式训练中收集所有 GPU 上的张量
        用于增加负样本数量
        """
        if t is None:
            return None
        t = t.contiguous()

        all_tensors = [torch.empty_like(t) for _ in range(self.world_size)]
        dist.all_gather(all_tensors, t)

        all_tensors[self.process_rank] = t
        all_tensors = torch.cat(all_tensors, dim=0)

        return all_tensors

    def save(self, output_dir: str):
        """保存模型权重到指定目录"""
        torch.save(self.state_dict(), os.path.join(output_dir, 'Visualized_BGE.pth'))
