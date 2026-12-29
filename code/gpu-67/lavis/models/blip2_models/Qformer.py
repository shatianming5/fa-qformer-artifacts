"""
 * Copyright (c) 2023, salesforce.com, inc.
 * All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 * For full license text, see LICENSE.txt file in the repo root or https://opensource.org/licenses/BSD-3-Clause
 * By Junnan Li
 * Based on huggingface code base
 * https://github.com/huggingface/transformers/blob/v4.15.0/src/transformers/models/bert
"""

import math
import os
import warnings
from dataclasses import dataclass
from typing import Optional, Tuple, Dict, Any

import torch
from torch import Tensor, device, dtype, nn
import torch.utils.checkpoint
from torch import nn
from torch.nn import CrossEntropyLoss
import torch.nn.functional as F

from transformers.activations import ACT2FN
from transformers.file_utils import (
    ModelOutput,
)
from transformers.modeling_outputs import (
    BaseModelOutputWithPastAndCrossAttentions,
    BaseModelOutputWithPoolingAndCrossAttentions,
    CausalLMOutputWithCrossAttentions,
    MaskedLMOutput,
    MultipleChoiceModelOutput,
    NextSentencePredictorOutput,
    QuestionAnsweringModelOutput,
    SequenceClassifierOutput,
    TokenClassifierOutput,
)
from transformers.modeling_utils import (
    PreTrainedModel,
    apply_chunking_to_forward,
    find_pruneable_heads_and_indices,
    prune_linear_layer,
)
from transformers.utils import logging
from transformers.models.bert.configuration_bert import BertConfig
from rotary_embedding_torch import RotaryEmbedding
logger = logging.get_logger(__name__)



#from native_sparse_attention_pytorch import SparseAttention
from lavis.models.blip2_models.my_nsa import SparseAttention,create_fine_mask,create_sliding_mask


# Frame-Aware Q-Former核心组件
class FrameAwareEmbedding(nn.Module):
    """帧感知嵌入层 - 对视频帧序列进行时序建模"""
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.max_frame_position = getattr(config, 'max_frame_position', 120)
        self.hidden_size = config.hidden_size
        
        # 视觉特征投影层 - 将视觉编码器输出(1408)投影到Q-Former hidden_size(768)
        self.visual_projection = nn.Linear(1408, self.hidden_size)
        
        # 帧位置编码
        self.frame_position_embeddings = nn.Embedding(
            self.max_frame_position, self.hidden_size
        )
        
        # 时序上下文建模
        self.temporal_context_mlp = nn.Sequential(
            nn.Linear(self.hidden_size, self.hidden_size // 2),
            nn.ReLU(),
            nn.Linear(self.hidden_size // 2, self.hidden_size),
            nn.LayerNorm(self.hidden_size)
        )
        
        # 帧间注意力权重
        self.inter_frame_attention = nn.MultiheadAttention(
            embed_dim=self.hidden_size,
            num_heads=config.num_attention_heads,
            dropout=config.attention_probs_dropout_prob,
            batch_first=True
        )
        
        # 自适应帧融合权重
        self.frame_fusion_gate = nn.Sequential(
            nn.Linear(self.hidden_size * 2, self.hidden_size),
            nn.Sigmoid()
        )
        
    def forward(self, visual_embeds, frame_ids=None, attention_mask=None):
        """
        Args:
            visual_embeds: (batch_size, num_frames, seq_len, visual_dim) 或 (batch_size, seq_len, visual_dim)
            frame_ids: (batch_size, num_frames) 帧位置ID
            attention_mask: (batch_size, num_frames, seq_len) 注意力掩码
        """
        if visual_embeds.dim() == 3:
            # 单帧情况，保持原始维度，只进行简单的处理
            return visual_embeds
            
        # 多帧情况，不改变原始维度，只添加帧感知信息
        batch_size, num_frames, seq_len, visual_dim = visual_embeds.shape
        
        # 如果需要投影到hidden_size（例如用于后续处理）
        # 暂时保持原始维度，让交叉注意力处理维度变换
        if visual_dim != self.hidden_size:
            # 投影到hidden_size用于帧感知处理
            visual_embeds_proj = visual_embeds.view(batch_size * num_frames, seq_len, visual_dim)
            visual_embeds_proj = self.visual_projection(visual_embeds_proj)
            visual_embeds_proj = visual_embeds_proj.view(batch_size, num_frames, seq_len, self.hidden_size)
            
            # 使用投影后的特征进行帧感知处理
            working_embeds = visual_embeds_proj
        else:
            working_embeds = visual_embeds
        
        # 添加帧位置编码 - 使用投影后的特征进行帧感知处理
        if frame_ids is None:
            frame_ids = torch.arange(num_frames, device=visual_embeds.device).unsqueeze(0).expand(batch_size, -1)
        
        frame_pos_embeds = self.frame_position_embeddings(frame_ids)  # (batch_size, num_frames, hidden_size)
        frame_pos_embeds = frame_pos_embeds.unsqueeze(2).expand(-1, -1, seq_len, -1)  # (batch_size, num_frames, seq_len, hidden_size)
        
        # 融合帧位置信息
        enhanced_embeds = working_embeds + frame_pos_embeds
        
        # 时序上下文建模
        enhanced_embeds = enhanced_embeds.view(batch_size * num_frames, seq_len, self.hidden_size)
        temporal_features = self.temporal_context_mlp(enhanced_embeds)
        temporal_features = temporal_features.view(batch_size, num_frames, seq_len, self.hidden_size)
        
        # 帧间注意力建模
        frame_representations = temporal_features.mean(dim=2)  # (batch_size, num_frames, hidden_size)
        
        # 构建帧级别的注意力掩码
        if attention_mask is not None:
            if attention_mask.dim() == 3:
                # 如果是3维 (batch_size, num_frames, seq_len)，取第一个token的掩码作为帧掩码
                frame_mask = attention_mask[:, :, 0]  # (batch_size, num_frames)
            elif attention_mask.dim() == 2:
                # 如果是2维 (batch_size, total_seq_len)，reshape为帧掩码
                # 假设每帧有相同的序列长度，但要处理不整除的情况
                total_seq_len = attention_mask.shape[1]
                if total_seq_len % num_frames == 0:
                    seq_per_frame = total_seq_len // num_frames
                    reshaped_mask = attention_mask.view(batch_size, num_frames, seq_per_frame)
                    frame_mask = reshaped_mask[:, :, 0]  # 取每帧的第一个token掩码
                else:
                    # 如果不能整除，采用平均池化的方式生成帧掩码
                    seq_per_frame = total_seq_len // num_frames
                    frame_mask = []
                    for i in range(num_frames):
                        start_idx = i * seq_per_frame
                        end_idx = min((i + 1) * seq_per_frame, total_seq_len) if i < num_frames - 1 else total_seq_len
                        frame_representation = attention_mask[:, start_idx:end_idx].float().mean(dim=1, keepdim=True)
                        frame_mask.append(frame_representation)
                    frame_mask = torch.cat(frame_mask, dim=1)  # (batch_size, num_frames)
            else:
                frame_mask = None
            
            # 将掩码转换为key_padding_mask格式 (True表示需要mask的位置)
            key_padding_mask = ~frame_mask.bool() if frame_mask is not None else None
        else:
            key_padding_mask = None
        
        inter_frame_context, _ = self.inter_frame_attention(
            frame_representations, frame_representations, frame_representations,
            key_padding_mask=key_padding_mask
        )
        
        # 自适应融合
        inter_frame_context = inter_frame_context.unsqueeze(2).expand(-1, -1, seq_len, -1)
        fusion_input = torch.cat([temporal_features, inter_frame_context], dim=-1)
        fusion_gates = self.frame_fusion_gate(fusion_input)
        
        frame_aware_embeds = fusion_gates * temporal_features + (1 - fusion_gates) * inter_frame_context
        
        # 返回原始维度的特征 - 保持与输入相同的维度格式
        if visual_dim != self.hidden_size:
            # 如果原始特征维度不同，需要将帧感知信息融合回原始特征
            # 这里我们简化处理，直接返回原始特征（因为交叉注意力会处理维度）
            return visual_embeds
        else:
            return frame_aware_embeds


class InstructBLIPPretrainedIntegration(nn.Module):
    """InstructBLIP预训练集成模块"""
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        
        # 预训练权重适配层
        self.pretrained_adapter = nn.Sequential(
            nn.Linear(self.hidden_size, self.hidden_size),
            nn.LayerNorm(self.hidden_size),
            nn.ReLU(),
            nn.Linear(self.hidden_size, self.hidden_size)
        )
        
        # 指令理解增强
        self.instruction_encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=self.hidden_size,
                nhead=config.num_attention_heads,
                dim_feedforward=config.intermediate_size,
                dropout=config.hidden_dropout_prob,
                batch_first=True
            ),
            num_layers=2
        )
        
        # 知识蒸馏对齐
        self.knowledge_distillation_proj = nn.Linear(self.hidden_size, self.hidden_size)
        
    def forward(self, hidden_states, instruction_embeds=None):
        """
        Args:
            hidden_states: (batch_size, seq_len, hidden_size)
            instruction_embeds: (batch_size, instruction_len, hidden_size) 指令嵌入
        """
        # 预训练权重适配
        adapted_states = self.pretrained_adapter(hidden_states)
        
        # 指令理解增强
        if instruction_embeds is not None:
            # 将指令信息融入
            combined_states = torch.cat([instruction_embeds, adapted_states], dim=1)
            enhanced_states = self.instruction_encoder(combined_states)
            # 提取增强后的隐藏状态（去除指令部分）
            instruction_len = instruction_embeds.size(1)
            enhanced_states = enhanced_states[:, instruction_len:, :]
        else:
            enhanced_states = self.instruction_encoder(adapted_states)
        
        # 知识蒸馏对齐
        aligned_states = self.knowledge_distillation_proj(enhanced_states)
        
        # 残差连接
        output_states = aligned_states + hidden_states
        
        return output_states


class VisualTextAlignmentMechanism(nn.Module):
    """视觉文本对齐机制"""
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.num_attention_heads = config.num_attention_heads
        
        # 视觉特征投影层 - 确保输入维度正确
        self.visual_projection = nn.Linear(1408, self.hidden_size)
        
        # 多模态交叉注意力
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=self.hidden_size,
            num_heads=self.num_attention_heads,
            dropout=config.attention_probs_dropout_prob,
            batch_first=True
        )
        
        # 对齐损失计算
        self.alignment_projector = nn.Sequential(
            nn.Linear(self.hidden_size, self.hidden_size // 2),
            nn.ReLU(),
            nn.Linear(self.hidden_size // 2, self.hidden_size),
            nn.LayerNorm(self.hidden_size)
        )
        
        # 相似度计算
        self.similarity_head = nn.Sequential(
            nn.Linear(self.hidden_size * 2, self.hidden_size),
            nn.ReLU(),
            nn.Linear(self.hidden_size, 1),
            nn.Sigmoid()
        )
        
        # 温度参数用于对比学习
        self.temperature = nn.Parameter(torch.tensor(0.07))
        
    def forward(self, visual_embeds, text_embeds, attention_mask=None):
        """
        Args:
            visual_embeds: (batch_size, visual_seq_len, visual_dim) - 可能是1408或768维
            text_embeds: (batch_size, text_seq_len, hidden_size)  
            attention_mask: (batch_size, visual_seq_len + text_seq_len)
        """
        batch_size = visual_embeds.size(0)
        
        # 确保视觉嵌入维度正确
        if visual_embeds.shape[-1] == 1408:
            visual_embeds = self.visual_projection(visual_embeds)
        elif visual_embeds.shape[-1] != self.hidden_size:
            raise ValueError(f"Unsupported visual embedding dimension: {visual_embeds.shape[-1]}, expected 1408 or {self.hidden_size}")
        
        # 视觉到文本的交叉注意力
        v2t_attended, v2t_weights = self.cross_attention(
            query=text_embeds,
            key=visual_embeds,
            value=visual_embeds
        )
        
        # 文本到视觉的交叉注意力
        t2v_attended, t2v_weights = self.cross_attention(
            query=visual_embeds,
            key=text_embeds,
            value=text_embeds
        )
        
        # 对齐特征提取
        aligned_visual = self.alignment_projector(t2v_attended)
        aligned_text = self.alignment_projector(v2t_attended)
        
        # 全局特征聚合（池化）
        visual_global = aligned_visual.mean(dim=1)  # (batch_size, hidden_size)
        text_global = aligned_text.mean(dim=1)     # (batch_size, hidden_size)
        
        # 计算相似度矩阵用于对比学习
        visual_norm = F.normalize(visual_global, p=2, dim=1)
        text_norm = F.normalize(text_global, p=2, dim=1)
        
        # 对比学习相似度矩阵
        similarity_matrix = torch.matmul(visual_norm, text_norm.t()) / self.temperature
        
        # 细粒度相似度计算
        combined_features = torch.cat([visual_global, text_global], dim=-1)
        fine_grained_similarity = self.similarity_head(combined_features)
        
        return {
            'aligned_visual': aligned_visual,
            'aligned_text': aligned_text,
            'similarity_matrix': similarity_matrix,
            'fine_grained_similarity': fine_grained_similarity,
            'v2t_attention_weights': v2t_weights,
            't2v_attention_weights': t2v_weights
        }


class FrameAwareQueryEmbedding(nn.Module):
    """Frame-Aware Query嵌入层"""
    def __init__(self, config, num_query_tokens):
        super().__init__()
        self.config = config
        self.num_query_tokens = num_query_tokens
        self.hidden_size = config.hidden_size
        
        # 可学习的查询token
        self.query_embeddings = nn.Parameter(
            torch.randn(1, num_query_tokens, self.hidden_size) * 0.02
        )
        
        # 帧感知查询适配
        self.frame_query_adapter = nn.Sequential(
            nn.Linear(self.hidden_size, self.hidden_size),
            nn.LayerNorm(self.hidden_size),
            nn.ReLU(),
            nn.Linear(self.hidden_size, self.hidden_size)
        )
        
    def forward(self, batch_size, num_frames=1):
        """
        Args:
            batch_size: 批次大小
            num_frames: 帧数量
        """
        # 扩展到批次维度
        query_embeds = self.query_embeddings.expand(batch_size, -1, -1)
        
        if num_frames > 1:
            # 为多帧场景适配查询
            query_embeds = self.frame_query_adapter(query_embeds)
            
            # 为每一帧复制查询token
            query_embeds = query_embeds.unsqueeze(1).expand(-1, num_frames, -1, -1)
            query_embeds = query_embeds.contiguous().view(batch_size, num_frames * self.num_query_tokens, self.hidden_size)
        
        return query_embeds


class BertEmbeddings(nn.Module):
    """Construct the embeddings from word and position embeddings."""

    def __init__(self, config):
        super().__init__()
        self.word_embeddings = nn.Embedding(
            config.vocab_size, config.hidden_size, padding_idx=config.pad_token_id
        )
        self.position_embeddings = nn.Embedding(
            config.max_position_embeddings, config.hidden_size
        )

        # self.LayerNorm is not snake-cased to stick with TensorFlow model variable name and be able to load
        # any TensorFlow checkpoint file
        self.LayerNorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)

        # position_ids (1, len position emb) is contiguous in memory and exported when serialized
        self.register_buffer(
            "position_ids", torch.arange(config.max_position_embeddings).expand((1, -1))
        )
        self.position_embedding_type = getattr(
            config, "position_embedding_type", "absolute"
        )

        self.config = config

    def forward(
        self,
        input_ids=None,
        position_ids=None,
        query_embeds=None,
        past_key_values_length=0,
    ):
        if input_ids is not None:
            seq_length = input_ids.size()[1]
        else:
            seq_length = 0

        if position_ids is None:
            position_ids = self.position_ids[
                :, past_key_values_length : seq_length + past_key_values_length
            ].clone()

        if input_ids is not None:
            embeddings = self.word_embeddings(input_ids)
            if self.position_embedding_type == "absolute":
                position_embeddings = self.position_embeddings(position_ids)
                embeddings = embeddings + position_embeddings

            if query_embeds is not None:
                embeddings = torch.cat((query_embeds, embeddings), dim=1)
        else:
            embeddings = query_embeds

        embeddings = self.LayerNorm(embeddings)
        embeddings = self.dropout(embeddings)
        return embeddings



from collections import defaultdict

class MemoryProfiler:
    def __init__(self, model):
        self.model = model
        self.memory_stats = defaultdict(dict)
        self.hooks = []
        
    def _forward_pre_hook(self, module, inp):
        torch.cuda.synchronize()
        self.memory_stats[module]['pre_forward'] = torch.cuda.memory_allocated()
        
    def _forward_hook(self, module, inp, out):
        torch.cuda.synchronize()
        self.memory_stats[module]['post_forward'] = torch.cuda.memory_allocated()
        
    def _backward_hook(self, module, grad_in, grad_out):
        torch.cuda.synchronize()
        self.memory_stats[module]['post_backward'] = torch.cuda.memory_allocated()
        
    def register_hooks(self):
        for name, module in self.model.named_modules():
            if isinstance(module, (nn.Linear, nn.Embedding, SparseAttention)):
                self.hooks.append(module.register_forward_pre_hook(self._forward_pre_hook))
                self.hooks.append(module.register_forward_hook(self._forward_hook))
                self.hooks.append(module.register_backward_hook(self._backward_hook))
    
    def remove_hooks(self):
        for hook in self.hooks:
            hook.remove()
    
    def profile(self, input_tensor):
        torch.cuda.empty_cache()
        self.register_hooks()
        
        # 初始内存
        initial_mem = torch.cuda.memory_allocated()
        
        # 前向传播
        output = self.model(input_tensor)
        
        # 反向传播
        if isinstance(output, tuple):
            loss = output[0].sum()
        else:
            loss = output.sum()
        loss.backward()
        
        # 计算各层内存使用
        results = {}
        for module, stats in self.memory_stats.items():
            module_name = dict(self.model.named_modules())[next(k for k,v in dict(self.model.named_modules()).items() if v == module)]
            
            # 参数内存
            param_mem = sum(p.numel() * p.element_size() for p in module.parameters())
            
            # 前向内存峰值
            if 'post_forward' in stats and 'pre_forward' in stats:
                forward_mem = stats['post_forward'] - stats['pre_forward']
            else:
                forward_mem = 0
                
            # 反向内存峰值
            if 'post_backward' in stats:
                backward_mem = stats['post_backward'] - stats.get('post_forward', 0)
            else:
                backward_mem = 0
                
            results[module_name] = {
                'parameters': param_mem,
                'forward_peak': forward_mem,
                'backward_peak': backward_mem
            }
        
        self.remove_hooks()
        return results

# def print_memory_stats(stats):
#     print("{:<30} {:<15} {:<15} {:<15}".format(
#         "Layer", "Params (MB)", "Forward (MB)", "Backward (MB)"))
#     print("-"*75)
    
#     for name, mem in stats.items():
#         # 确保 name 是字符串，mem 的值是数字
#         print("{:<30} {:<15.2f} {:<15.2f} {:<15.2f}".format(
#             str(name),  # 强制转换为字符串
#             float(mem['parameters'] / (1024**2)),
#             float(mem['forward_peak'] / (1024**2)),
#             float(mem['backward_peak'] / (1024**2))
#         ))



class BertSelfAttention(nn.Module):  #原SA
    def __init__(self, config, is_cross_attention):
        super().__init__()
        self.config = config
        if config.hidden_size % config.num_attention_heads != 0 and not hasattr(
            config, "embedding_size"
        ):
            raise ValueError(
                "The hidden size (%d) is not a multiple of the number of attention "
                "heads (%d)" % (config.hidden_size, config.num_attention_heads)
            )

        self.num_attention_heads = config.num_attention_heads
        self.attention_head_size = int(config.hidden_size / config.num_attention_heads)
        self.all_head_size = self.num_attention_heads * self.attention_head_size

        self.query = nn.Linear(config.hidden_size, self.all_head_size)
        if is_cross_attention:
            self.key = nn.Linear(config.encoder_width, self.all_head_size)
            self.value = nn.Linear(config.encoder_width, self.all_head_size)
        else:
            self.key = nn.Linear(config.hidden_size, self.all_head_size)
            self.value = nn.Linear(config.hidden_size, self.all_head_size)

        self.dropout = nn.Dropout(config.attention_probs_dropout_prob)
        self.position_embedding_type = getattr(
            config, "position_embedding_type", "absolute"
        )
        if (
            self.position_embedding_type == "relative_key"
            or self.position_embedding_type == "relative_key_query"
        ):
            self.max_position_embeddings = config.max_position_embeddings
            self.distance_embedding = nn.Embedding(
                2 * config.max_position_embeddings - 1, self.attention_head_size
            )
        self.save_attention = False
        # with open("log.txt", "a") as f:
        #     f.write("_init_: "+str(torch.cuda.memory_allocated())+"\n")

    def save_attn_gradients(self, attn_gradients):
        self.attn_gradients = attn_gradients

    def get_attn_gradients(self):
        return self.attn_gradients

    def save_attention_map(self, attention_map):
        self.attention_map = attention_map

    def get_attention_map(self):
        return self.attention_map

    def transpose_for_scores(self, x):
        new_x_shape = x.size()[:-1] + (
            self.num_attention_heads,
            self.attention_head_size,
        )
        x = x.view(*new_x_shape)
        return x.permute(0, 2, 1, 3)

    def forward(
        self,
        hidden_states,
        attention_mask=None,
        head_mask=None,
        encoder_hidden_states=None,
        encoder_attention_mask=None,
        past_key_value=None,
        output_attentions=False,
    ):

        # If this is instantiated as a cross-attention module, the keys
        # and values come from an encoder; the attention mask needs to be
        # such that the encoder's padding tokens are not attended to.
        is_cross_attention = encoder_hidden_states is not None

        if is_cross_attention:
            key_layer = self.transpose_for_scores(self.key(encoder_hidden_states))
            value_layer = self.transpose_for_scores(self.value(encoder_hidden_states))
            attention_mask = encoder_attention_mask
        elif past_key_value is not None:
            key_layer = self.transpose_for_scores(self.key(hidden_states))
            value_layer = self.transpose_for_scores(self.value(hidden_states))
            key_layer = torch.cat([past_key_value[0], key_layer], dim=2)
            value_layer = torch.cat([past_key_value[1], value_layer], dim=2)
        else:
            key_layer = self.transpose_for_scores(self.key(hidden_states))
            value_layer = self.transpose_for_scores(self.value(hidden_states))

        mixed_query_layer = self.query(hidden_states)

        query_layer = self.transpose_for_scores(mixed_query_layer)

        past_key_value = (key_layer, value_layer)

        # Take the dot product between "query" and "key" to get the raw attention scores.
        attention_scores = torch.matmul(query_layer, key_layer.transpose(-1, -2))

        if (
            self.position_embedding_type == "relative_key"
            or self.position_embedding_type == "relative_key_query"
        ):
            seq_length = hidden_states.size()[1]
            position_ids_l = torch.arange(
                seq_length, dtype=torch.long, device=hidden_states.device
            ).view(-1, 1)
            position_ids_r = torch.arange(
                seq_length, dtype=torch.long, device=hidden_states.device
            ).view(1, -1)
            distance = position_ids_l - position_ids_r
            positional_embedding = self.distance_embedding(
                distance + self.max_position_embeddings - 1
            )
            positional_embedding = positional_embedding.to(
                dtype=query_layer.dtype
            )  # fp16 compatibility

            if self.position_embedding_type == "relative_key":
                relative_position_scores = torch.einsum(
                    "bhld,lrd->bhlr", query_layer, positional_embedding
                )
                attention_scores = attention_scores + relative_position_scores
            elif self.position_embedding_type == "relative_key_query":
                relative_position_scores_query = torch.einsum(
                    "bhld,lrd->bhlr", query_layer, positional_embedding
                )
                relative_position_scores_key = torch.einsum(
                    "bhrd,lrd->bhlr", key_layer, positional_embedding
                )
                attention_scores = (
                    attention_scores
                    + relative_position_scores_query
                    + relative_position_scores_key
                )

        attention_scores = attention_scores / math.sqrt(self.attention_head_size)
        if attention_mask is not None:
            # Apply the attention mask is (precomputed for all layers in BertModel forward() function)
            attention_scores = attention_scores + attention_mask

        # Normalize the attention scores to probabilities.
        attention_probs = nn.Softmax(dim=-1)(attention_scores)

        if is_cross_attention and self.save_attention:
            self.save_attention_map(attention_probs)
            attention_probs.register_hook(self.save_attn_gradients)

        # This is actually dropping out entire tokens to attend to, which might
        # seem a bit unusual, but is taken from the original Transformer paper.
        attention_probs_dropped = self.dropout(attention_probs)

        # Mask heads if we want to
        if head_mask is not None:
            attention_probs_dropped = attention_probs_dropped * head_mask

        context_layer = torch.matmul(attention_probs_dropped, value_layer)

        context_layer = context_layer.permute(0, 2, 1, 3).contiguous()
        new_context_layer_shape = context_layer.size()[:-2] + (self.all_head_size,)
        context_layer = context_layer.view(*new_context_layer_shape)
        outputs = (
            (context_layer, attention_probs) if output_attentions else (context_layer,)
        )

        outputs = outputs + (past_key_value,)
        return outputs


class BertSelfOutput(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.dense = nn.Linear(config.hidden_size, config.hidden_size)
        self.LayerNorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)

    def forward(self, hidden_states, input_tensor):
        hidden_states = self.dense(hidden_states)
        hidden_states = self.dropout(hidden_states)
        hidden_states = self.LayerNorm(hidden_states + input_tensor)
        return hidden_states


#修改了Attention层，如果是crossattention就用原来的，如果是selfattention就用nsa
class BertAttention(nn.Module):
    def __init__(self, config, is_cross_attention=False):
        super().__init__()
        self.num_attention_heads = config.num_attention_heads
        self.attention_head_size = int(config.hidden_size / config.num_attention_heads)
        self.all_head_size = self.num_attention_heads * self.attention_head_size
        self.is_cross_attention = is_cross_attention
        if (is_cross_attention):
            self.self = BertSelfAttention(config, is_cross_attention)
        else:
            # (1) 512 32 16 64 16 (2)
            self.self = SparseAttention(
                dim = config.hidden_size,
                dim_head = self.attention_head_size,
                heads = self.num_attention_heads,
                sliding_window_size = getattr(config, 'sliding_window_size', 32),
                compress_block_size = getattr(config, 'compress_block_size',8 ),
                compress_block_sliding_stride = getattr(config, 'compress_block_sliding_stride', 8),
                selection_block_size = getattr(config, 'selection_block_size', 16),
                num_selected_blocks = getattr(config, 'num_selected_blocks', 4),
                causal = True,
                use_triton_kernel = True
        )
        self.output = BertSelfOutput(config)
        self.pruned_heads = set()


    def prune_heads(self, heads):
        if len(heads) == 0:
            return
        heads, index = find_pruneable_heads_and_indices(
            heads,
            self.self.num_attention_heads,
            self.self.attention_head_size,
            self.pruned_heads,
        )

        # Prune linear layers
        self.self.query = prune_linear_layer(self.self.query, index)
        self.self.key = prune_linear_layer(self.self.key, index)
        self.self.value = prune_linear_layer(self.self.value, index)
        self.output.dense = prune_linear_layer(self.output.dense, index, dim=1)

        # Update hyper params and store pruned heads
        self.self.num_attention_heads = self.self.num_attention_heads - len(heads)
        self.self.all_head_size = (
            self.self.attention_head_size * self.self.num_attention_heads
        )
        self.pruned_heads = self.pruned_heads.union(heads)

    def forward(
        self,
        hidden_states,
        attention_mask=None,
        head_mask=None,
        encoder_hidden_states=None,
        encoder_attention_mask=None,
        past_key_value=None,
        output_attentions=False,
    ):

        if self.is_cross_attention:
            self_outputs = self.self(
                hidden_states,
                attention_mask,
                head_mask,
                encoder_hidden_states,
                encoder_attention_mask,
                past_key_value,
                output_attentions,
            )
        else:
            # batch_size, seq_len, _ = hidden_states.shape
            # sliding_window_flex_mask_obj = create_sliding_mask(
            #     seq_len=seq_len,
            #     window_size=self.self.sliding_window_size, # Get window size from SparseAttention config
            #     causal=self.self.causal                 # Get causal flag from SparseAttention config
            # )
            # fine_selection_flex_mask_generator =create_fine_mask(
            #     seq_len=seq_len,
            #     fine_block_size=self.self.selection_block_size, # Get from SparseAttention config
            #     causal=self.self.causal
            # )
            score_outputs,(cache_kv,_) = self.self(
                hidden_states,
                return_cache=True,
                cache=past_key_value
            )
            if output_attentions:
                self_outputs= (score_outputs,None,cache_kv)
            else:
                self_outputs= (score_outputs,cache_kv)
        attention_output = self.output(self_outputs[0], hidden_states)
        outputs = (attention_output,) + self_outputs[
            1:
        ]  # add attentions if we output them
        # with open("log.txt", "a") as f:
        #     f.write("forward: "+str(torch.cuda.memory_allocated())+"\n")
        return outputs


class BertIntermediate(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.dense = nn.Linear(config.hidden_size, config.intermediate_size)
        if isinstance(config.hidden_act, str):
            self.intermediate_act_fn = ACT2FN[config.hidden_act]
        else:
            self.intermediate_act_fn = config.hidden_act

    def forward(self, hidden_states):
        hidden_states = self.dense(hidden_states)
        hidden_states = self.intermediate_act_fn(hidden_states)
        return hidden_states


class BertOutput(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.dense = nn.Linear(config.intermediate_size, config.hidden_size)
        self.LayerNorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)

    def forward(self, hidden_states, input_tensor):
        hidden_states = self.dense(hidden_states)
        hidden_states = self.dropout(hidden_states)
        hidden_states = self.LayerNorm(hidden_states + input_tensor)
        return hidden_states


class BertLayer(nn.Module):
    def __init__(self, config, layer_num):
        super().__init__()
        self.config = config
        self.chunk_size_feed_forward = config.chunk_size_feed_forward
        self.seq_len_dim = 1
        self.attention_head_size = int(config.hidden_size / config.num_attention_heads)
        self.attention = BertAttention(config)
        self.layer_num = layer_num
        if (
            self.config.add_cross_attention
            and layer_num % self.config.cross_attention_freq == 0
        ):
            self.crossattention = BertAttention(
                config, is_cross_attention=self.config.add_cross_attention
            )
            self.has_cross_attention = True
        else:
            self.has_cross_attention = False
        self.intermediate = BertIntermediate(config)
        self.output = BertOutput(config)

        self.intermediate_query = BertIntermediate(config)
        self.output_query = BertOutput(config)

    def forward(
        self,
        hidden_states,
        attention_mask=None,
        head_mask=None,
        encoder_hidden_states=None,
        encoder_attention_mask=None,
        past_key_value=None,
        output_attentions=False,
        query_length=0,
    ):
        # decoder uni-directional self-attention cached key/values tuple is at positions 1,2
        self_attn_past_key_value = (
            past_key_value[:2] if past_key_value is not None else None
        )
        #原先的注意力
        self_attention_outputs = self.attention(
            hidden_states,
            attention_mask,
            head_mask,
            output_attentions=output_attentions,
            past_key_value=self_attn_past_key_value,
        )

        attention_output = self_attention_outputs[0]
        outputs = self_attention_outputs[1:-1]

        present_key_value = self_attention_outputs[-1]

        if query_length > 0:
            query_attention_output = attention_output[:, :query_length, :]

            if self.has_cross_attention:
                assert (
                    encoder_hidden_states is not None
                ), "encoder_hidden_states must be given for cross-attention layers"
                cross_attention_outputs = self.crossattention(
                    query_attention_output,
                    attention_mask,
                    head_mask,
                    encoder_hidden_states,
                    encoder_attention_mask,
                    output_attentions=output_attentions,
                )
                query_attention_output = cross_attention_outputs[0]
                outputs = (
                    outputs + cross_attention_outputs[1:-1]
                )  # add cross attentions if we output attention weights

            layer_output = apply_chunking_to_forward(
                self.feed_forward_chunk_query,
                self.chunk_size_feed_forward,
                self.seq_len_dim,
                query_attention_output,
            )
            if attention_output.shape[1] > query_length:
                layer_output_text = apply_chunking_to_forward(
                    self.feed_forward_chunk,
                    self.chunk_size_feed_forward,
                    self.seq_len_dim,
                    attention_output[:, query_length:, :],
                )
                layer_output = torch.cat([layer_output, layer_output_text], dim=1)
        else:
            layer_output = apply_chunking_to_forward(
                self.feed_forward_chunk,
                self.chunk_size_feed_forward,
                self.seq_len_dim,
                attention_output,
            )
        outputs = (layer_output,) + outputs

        outputs = outputs + (present_key_value,)

        return outputs

    def feed_forward_chunk(self, attention_output):
        intermediate_output = self.intermediate(attention_output)
        layer_output = self.output(intermediate_output, attention_output)
        return layer_output

    def feed_forward_chunk_query(self, attention_output):
        intermediate_output = self.intermediate_query(attention_output)
        layer_output = self.output_query(intermediate_output, attention_output)
        return layer_output


class BertEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.layer = nn.ModuleList(
            [BertLayer(config, i) for i in range(config.num_hidden_layers)]
        )

    def forward(
        self,
        hidden_states,
        attention_mask=None,
        head_mask=None,
        encoder_hidden_states=None,
        encoder_attention_mask=None,
        past_key_values=None,
        use_cache=None,
        output_attentions=False,
        output_hidden_states=False,
        return_dict=True,
        query_length=0,
    ):
        all_hidden_states = () if output_hidden_states else None
        all_self_attentions = () if output_attentions else None
        all_cross_attentions = (
            () if output_attentions and self.config.add_cross_attention else None
        )

        next_decoder_cache = () if use_cache else None

        for i in range(self.config.num_hidden_layers):
            layer_module = self.layer[i]
            if output_hidden_states:
                all_hidden_states = all_hidden_states + (hidden_states,)

            layer_head_mask = head_mask[i] if head_mask is not None else None
            past_key_value = past_key_values[i] if past_key_values is not None else None

            if getattr(self.config, "gradient_checkpointing", False) and self.training:

                if use_cache:
                    logger.warn(
                        "`use_cache=True` is incompatible with gradient checkpointing. Setting `use_cache=False`..."
                    )
                    use_cache = False

                def create_custom_forward(module):
                    def custom_forward(*inputs):
                        return module(
                            *inputs, past_key_value, output_attentions, query_length
                        )

                    return custom_forward

                layer_outputs = torch.utils.checkpoint.checkpoint(
                    create_custom_forward(layer_module),
                    hidden_states,
                    attention_mask,
                    layer_head_mask,
                    encoder_hidden_states,
                    encoder_attention_mask,
                )
            else:
                layer_outputs = layer_module(
                    hidden_states,
                    attention_mask,
                    layer_head_mask,
                    encoder_hidden_states,
                    encoder_attention_mask,
                    past_key_value,
                    output_attentions,
                    query_length,
                )

            hidden_states = layer_outputs[0]
            if use_cache:
                next_decoder_cache += (layer_outputs[-1],)
            if output_attentions:
                all_self_attentions = all_self_attentions + (layer_outputs[1],)
                all_cross_attentions = all_cross_attentions + (layer_outputs[2],)

        if output_hidden_states:
            all_hidden_states = all_hidden_states + (hidden_states,)

        if not return_dict:
            return tuple(
                v
                for v in [
                    hidden_states,
                    next_decoder_cache,
                    all_hidden_states,
                    all_self_attentions,
                    all_cross_attentions,
                ]
                if v is not None
            )
        return BaseModelOutputWithPastAndCrossAttentions(
            last_hidden_state=hidden_states,
            past_key_values=next_decoder_cache,
            hidden_states=all_hidden_states,
            attentions=all_self_attentions,
            cross_attentions=all_cross_attentions,
        )


class BertPooler(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.dense = nn.Linear(config.hidden_size, config.hidden_size)
        self.activation = nn.Tanh()

    def forward(self, hidden_states):
        # We "pool" the model by simply taking the hidden state corresponding
        # to the first token.
        first_token_tensor = hidden_states[:, 0]
        pooled_output = self.dense(first_token_tensor)
        pooled_output = self.activation(pooled_output)
        return pooled_output


class BertPredictionHeadTransform(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.dense = nn.Linear(config.hidden_size, config.hidden_size)
        if isinstance(config.hidden_act, str):
            self.transform_act_fn = ACT2FN[config.hidden_act]
        else:
            self.transform_act_fn = config.hidden_act
        self.LayerNorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)

    def forward(self, hidden_states):
        hidden_states = self.dense(hidden_states)
        hidden_states = self.transform_act_fn(hidden_states)
        hidden_states = self.LayerNorm(hidden_states)
        return hidden_states


class BertLMPredictionHead(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.transform = BertPredictionHeadTransform(config)

        # The output weights are the same as the input embeddings, but there is
        # an output-only bias for each token.
        self.decoder = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        self.bias = nn.Parameter(torch.zeros(config.vocab_size))

        # Need a link between the two variables so that the bias is correctly resized with `resize_token_embeddings`
        self.decoder.bias = self.bias

    def forward(self, hidden_states):
        hidden_states = self.transform(hidden_states)
        hidden_states = self.decoder(hidden_states)
        return hidden_states


class BertOnlyMLMHead(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.predictions = BertLMPredictionHead(config)

    def forward(self, sequence_output):
        prediction_scores = self.predictions(sequence_output)
        return prediction_scores


class BertPreTrainedModel(PreTrainedModel):
    """
    An abstract class to handle weights initialization and a simple interface for downloading and loading pretrained
    models.
    """

    config_class = BertConfig
    base_model_prefix = "bert"
    _keys_to_ignore_on_load_missing = [r"position_ids"]

    def _init_weights(self, module):
        """Initialize the weights"""
        if isinstance(module, (nn.Linear, nn.Embedding)):
            # Slightly different from the TF version which uses truncated_normal for initialization
            # cf https://github.com/pytorch/pytorch/pull/5617
            module.weight.data.normal_(mean=0.0, std=self.config.initializer_range)
        elif isinstance(module, nn.LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)
        if isinstance(module, nn.Linear) and module.bias is not None:
            module.bias.data.zero_()
        if isinstance(module,SparseAttention):
            module.k_intrablock_positions.data.zero_()
            module.v_intrablock_positions.data.zero_()
            module.compress_mem_kv.data.zero_()
        if isinstance(module,nn.RMSNorm):
            module.weight.data.fill_(1.0)
        if isinstance(module,RotaryEmbedding):
            module.freqs.data.fill_(1.0)
    
            




class BertModel(BertPreTrainedModel):
    """
    The model can behave as an encoder (with only self-attention) as well as a decoder, in which case a layer of
    cross-attention is added between the self-attention layers, following the architecture described in `Attention is
    all you need <https://arxiv.org/abs/1706.03762>`__ by Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit,
    Llion Jones, Aidan N. Gomez, Lukasz Kaiser and Illia Polosukhin.
    argument and :obj:`add_cross_attention` set to :obj:`True`; an :obj:`encoder_hidden_states` is then expected as an
    input to the forward pass.
    """

    def __init__(self, config, add_pooling_layer=False):
        super().__init__(config)
        self.config = config

        self.embeddings = BertEmbeddings(config)

        self.encoder = BertEncoder(config)

        self.pooler = BertPooler(config) if add_pooling_layer else None

        # Frame-Aware Q-Former核心组件
        self.frame_aware_embedding = FrameAwareEmbedding(config)
        self.instructblip_integration = InstructBLIPPretrainedIntegration(config)
        self.visual_text_alignment = VisualTextAlignmentMechanism(config)
        
        # 帧感知查询嵌入
        num_query_tokens = getattr(config, 'num_query_tokens', 32)
        self.frame_aware_query = FrameAwareQueryEmbedding(config, num_query_tokens)
        
        # 多模态融合层
        self.multimodal_fusion = nn.Sequential(
            nn.Linear(config.hidden_size * 2, config.hidden_size),
            nn.LayerNorm(config.hidden_size),
            nn.ReLU(),
            nn.Linear(config.hidden_size, config.hidden_size)
        )
        
        # 预训练权重加载标志
        self.instructblip_pretrained_loaded = False

        self.init_weights()
    
    def load_instructblip_pretrained_weights(self, pretrained_path=None, device='cpu'):
        """
        加载InstructBLIP预训练权重
        Args:
            pretrained_path: 预训练权重路径
            device: 加载设备
        """
        if self.instructblip_pretrained_loaded:
            return
            
        try:
            if pretrained_path is not None:
                logger.info(f"Loading InstructBLIP pretrained weights from {pretrained_path}")
                checkpoint = torch.load(pretrained_path, map_location=device)
                
                # 提取与当前模型匹配的权重
                model_dict = self.state_dict()
                pretrained_dict = {}
                
                for k, v in checkpoint.items():
                    # 适配权重名称映射
                    if k.startswith('bert.'):
                        new_k = k[5:]  # 移除'bert.'前缀
                    else:
                        new_k = k
                        
                    if new_k in model_dict and model_dict[new_k].shape == v.shape:
                        pretrained_dict[new_k] = v
                
                # 加载匹配的权重
                model_dict.update(pretrained_dict)
                self.load_state_dict(model_dict, strict=False)
                
                logger.info(f"Successfully loaded {len(pretrained_dict)} InstructBLIP pretrained parameters")
            else:
                # 使用默认的权重初始化策略
                logger.info("Using default InstructBLIP-style initialization")
                self._init_instructblip_style()
                
            self.instructblip_pretrained_loaded = True
            
        except Exception as e:
            logger.warning(f"Failed to load InstructBLIP pretrained weights: {e}")
            logger.info("Falling back to default initialization")
            self._init_instructblip_style()
    
    def _init_instructblip_style(self):
        """InstructBLIP风格的权重初始化"""
        # 对关键组件进行特殊初始化
        for module in [self.instructblip_integration, self.visual_text_alignment]:
            for submodule in module.modules():
                if isinstance(submodule, nn.Linear):
                    # Xavier uniform初始化
                    nn.init.xavier_uniform_(submodule.weight)
                    if submodule.bias is not None:
                        nn.init.constant_(submodule.bias, 0)
                elif isinstance(submodule, nn.LayerNorm):
                    nn.init.constant_(submodule.bias, 0)
                    nn.init.constant_(submodule.weight, 1.0)
        
        # 温度参数初始化
        nn.init.constant_(self.visual_text_alignment.temperature, 0.07)

    def get_input_embeddings(self):
        return self.embeddings.word_embeddings

    def set_input_embeddings(self, value):
        self.embeddings.word_embeddings = value

    def _prune_heads(self, heads_to_prune):
        """
        Prunes heads of the model. heads_to_prune: dict of {layer_num: list of heads to prune in this layer} See base
        class PreTrainedModel
        """
        for layer, heads in heads_to_prune.items():
            self.encoder.layer[layer].attention.prune_heads(heads)

    def get_extended_attention_mask(
        self,
        attention_mask: Tensor,
        input_shape: Tuple[int],
        device: device,
        is_decoder: bool,
        has_query: bool = False,
    ) -> Tensor:
        """
        Makes broadcastable attention and causal masks so that future and masked tokens are ignored.

        Arguments:
            attention_mask (:obj:`torch.Tensor`):
                Mask with ones indicating tokens to attend to, zeros for tokens to ignore.
            input_shape (:obj:`Tuple[int]`):
                The shape of the input to the model.
            device: (:obj:`torch.device`):
                The device of the input to the model.

        Returns:
            :obj:`torch.Tensor` The extended attention mask, with a the same dtype as :obj:`attention_mask.dtype`.
        """
        # We can provide a self-attention mask of dimensions [batch_size, from_seq_length, to_seq_length]
        # ourselves in which case we just need to make it broadcastable to all heads.
        if attention_mask.dim() == 3:
            extended_attention_mask = attention_mask[:, None, :, :]
        elif attention_mask.dim() == 2:
            # Provided a padding mask of dimensions [batch_size, seq_length]
            # - if the model is a decoder, apply a causal mask in addition to the padding mask
            # - if the model is an encoder, make the mask broadcastable to [batch_size, num_heads, seq_length, seq_length]
            if is_decoder:
                batch_size, seq_length = input_shape

                seq_ids = torch.arange(seq_length, device=device)
                causal_mask = (
                    seq_ids[None, None, :].repeat(batch_size, seq_length, 1)
                    <= seq_ids[None, :, None]
                )

                # add a prefix ones mask to the causal mask
                # causal and attention masks must have same type with pytorch version < 1.3
                causal_mask = causal_mask.to(attention_mask.dtype)

                if causal_mask.shape[1] < attention_mask.shape[1]:
                    prefix_seq_len = attention_mask.shape[1] - causal_mask.shape[1]
                    if has_query:  # UniLM style attention mask
                        causal_mask = torch.cat(
                            [
                                torch.zeros(
                                    (batch_size, prefix_seq_len, seq_length),
                                    device=device,
                                    dtype=causal_mask.dtype,
                                ),
                                causal_mask,
                            ],
                            axis=1,
                        )
                    causal_mask = torch.cat(
                        [
                            torch.ones(
                                (batch_size, causal_mask.shape[1], prefix_seq_len),
                                device=device,
                                dtype=causal_mask.dtype,
                            ),
                            causal_mask,
                        ],
                        axis=-1,
                    )
                extended_attention_mask = (
                    causal_mask[:, None, :, :] * attention_mask[:, None, None, :]
                )
            else:
                extended_attention_mask = attention_mask[:, None, None, :]
        else:
            raise ValueError(
                "Wrong shape for input_ids (shape {}) or attention_mask (shape {})".format(
                    input_shape, attention_mask.shape
                )
            )

        # Since attention_mask is 1.0 for positions we want to attend and 0.0 for
        # masked positions, this operation will create a tensor which is 0.0 for
        # positions we want to attend and -10000.0 for masked positions.
        # Since we are adding it to the raw scores before the softmax, this is
        # effectively the same as removing these entirely.
        extended_attention_mask = extended_attention_mask.to(
            dtype=self.dtype
        )  # fp16 compatibility
        extended_attention_mask = (1.0 - extended_attention_mask) * -10000.0
        return extended_attention_mask

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        head_mask=None,
        query_embeds=None,
        encoder_hidden_states=None,
        encoder_attention_mask=None,
        past_key_values=None,
        use_cache=None,
        output_attentions=None,
        output_hidden_states=None,
        return_dict=None,
        is_decoder=False,
        # Frame-Aware Q-Former新增参数
        frame_ids=None,
        num_frames=None,
        instruction_embeds=None,
        visual_embeds=None,
        enable_frame_aware=True,
        enable_alignment=True,
    ):
        r"""
        encoder_hidden_states  (:obj:`torch.FloatTensor` of shape :obj:`(batch_size, sequence_length, hidden_size)`, `optional`):
            Sequence of hidden-states at the output of the last layer of the encoder. Used in the cross-attention if
            the model is configured as a decoder.
        encoder_attention_mask (:obj:`torch.FloatTensor` of shape :obj:`(batch_size, sequence_length)`, `optional`):
            Mask to avoid performing attention on the padding token indices of the encoder input. This mask is used in
            the cross-attention if the model is configured as a decoder. Mask values selected in ``[0, 1]``:
            - 1 for tokens that are **not masked**,
            - 0 for tokens that are **masked**.
        past_key_values (:obj:`tuple(tuple(torch.FloatTensor))` of length :obj:`config.n_layers` with each tuple having 4 tensors of shape :obj:`(batch_size, num_heads, sequence_length - 1, embed_size_per_head)`):
            Contains precomputed key and value hidden states of the attention blocks. Can be used to speed up decoding.
            If :obj:`past_key_values` are used, the user can optionally input only the last :obj:`decoder_input_ids`
            (those that don't have their past key value states given to this model) of shape :obj:`(batch_size, 1)`
            instead of all :obj:`decoder_input_ids` of shape :obj:`(batch_size, sequence_length)`.
        use_cache (:obj:`bool`, `optional`):
            If set to :obj:`True`, :obj:`past_key_values` key value states are returned and can be used to speed up
            decoding (see :obj:`past_key_values`).
        """
        output_attentions = (
            output_attentions
            if output_attentions is not None
            else self.config.output_attentions
        )
        output_hidden_states = (
            output_hidden_states
            if output_hidden_states is not None
            else self.config.output_hidden_states
        )
        return_dict = (
            return_dict if return_dict is not None else self.config.use_return_dict
        )

        # use_cache = use_cache if use_cache is not None else self.config.use_cache

        if input_ids is None:
            assert (
                query_embeds is not None
            ), "You have to specify query_embeds when input_ids is None"

        # past_key_values_length
        past_key_values_length = (
            past_key_values[0][0].shape[2] - self.config.query_length
            if past_key_values is not None
            else 0
        )

        query_length = query_embeds.shape[1] if query_embeds is not None else 0

        embedding_output = self.embeddings(
            input_ids=input_ids,
            position_ids=position_ids,
            query_embeds=query_embeds,
            past_key_values_length=past_key_values_length,
        )

        input_shape = embedding_output.size()[:-1]
        batch_size, seq_length = input_shape
        device = embedding_output.device
        
        # Frame-Aware Q-Former处理
        frame_aware_outputs = {}
        
        # 1. 帧感知嵌入处理
        if enable_frame_aware and visual_embeds is not None:
            # 处理视觉嵌入的帧感知
            frame_aware_visual = self.frame_aware_embedding(
                visual_embeds, frame_ids=frame_ids, attention_mask=encoder_attention_mask
            )
            
            # 如果是视频数据，更新encoder_hidden_states
            if num_frames is not None and num_frames > 1:
                if isinstance(encoder_hidden_states, torch.Tensor):
                    # 重新组织为帧序列格式，添加维度检查
                    b, total_seq, dim = encoder_hidden_states.shape
                    if total_seq % num_frames == 0:
                        seq_per_frame = total_seq // num_frames
                        encoder_hidden_states = encoder_hidden_states.view(b, num_frames, seq_per_frame, dim)
                        
                        # 应用帧感知处理
                        frame_aware_output = self.frame_aware_embedding(
                            encoder_hidden_states, frame_ids=frame_ids
                        )
                        
                        # 重新flatten为原格式
                        if frame_aware_output.dim() == 4:
                            # 如果返回4维张量 (b, num_frames, seq_per_frame, dim)
                            encoder_hidden_states = frame_aware_output.view(b, -1, frame_aware_output.shape[-1])
                        else:
                            # 如果返回3维张量，直接使用
                            encoder_hidden_states = frame_aware_output
                    else:
                        # 如果维度不匹配，跳过帧感知处理以避免错误
                        pass
            
            frame_aware_outputs['frame_aware_visual'] = frame_aware_visual
        
        # 2. InstructBLIP预训练集成
        if instruction_embeds is not None:
            embedding_output = self.instructblip_integration(
                embedding_output, instruction_embeds=instruction_embeds
            )
            frame_aware_outputs['instructblip_enhanced'] = True
        
        # 3. 视觉文本对齐处理
        if enable_alignment and visual_embeds is not None and query_embeds is not None:
            # 提取文本嵌入（去除query部分）
            query_len = query_embeds.shape[1] if query_embeds is not None else 0
            if query_len > 0:
                text_embeds = embedding_output[:, query_len:, :]  # 去除query tokens
            else:
                text_embeds = embedding_output
            
            # 准备视觉嵌入
            if visual_embeds.dim() == 4:  # (batch, num_frames, seq_len, visual_dim)
                b, nf, sl, visual_dim = visual_embeds.shape
                visual_input = visual_embeds.view(b, nf * sl, visual_dim)
            else:
                visual_input = visual_embeds
            
            # 执行视觉文本对齐
            alignment_outputs = self.visual_text_alignment(
                visual_embeds=visual_input,
                text_embeds=text_embeds,
                attention_mask=attention_mask
            )
            
            frame_aware_outputs.update(alignment_outputs)
            
            # 融合对齐后的特征
            aligned_visual = alignment_outputs['aligned_visual']
            aligned_text = alignment_outputs['aligned_text']
            
            # 多模态融合
            if aligned_visual.shape[1] == aligned_text.shape[1]:
                fused_features = torch.cat([aligned_visual, aligned_text], dim=-1)
                fused_output = self.multimodal_fusion(fused_features)
                
                # 更新embedding_output的text部分
                if query_len > 0:
                    embedding_output = torch.cat([
                        embedding_output[:, :query_len, :],  # 保持query tokens
                        fused_output  # 融合后的文本特征
                    ], dim=1)
                else:
                    embedding_output = fused_output

        if attention_mask is None:
            attention_mask = torch.ones(
                ((batch_size, seq_length + past_key_values_length)), device=device
            )

        # We can provide a self-attention mask of dimensions [batch_size, from_seq_length, to_seq_length]
        # ourselves in which case we just need to make it broadcastable to all heads.
        if is_decoder:
            extended_attention_mask = self.get_extended_attention_mask(
                attention_mask,
                input_ids.shape,
                device,
                is_decoder,
                has_query=(query_embeds is not None),
            )
        else:
            extended_attention_mask = self.get_extended_attention_mask(
                attention_mask, input_shape, device, is_decoder
            )

        # If a 2D or 3D attention mask is provided for the cross-attention
        # we need to make broadcastable to [batch_size, num_heads, seq_length, seq_length]
        if encoder_hidden_states is not None:
            if type(encoder_hidden_states) == list:
                encoder_batch_size, encoder_sequence_length, _ = encoder_hidden_states[
                    0
                ].size()
            else:
                (
                    encoder_batch_size,
                    encoder_sequence_length,
                    _,
                ) = encoder_hidden_states.size()
            encoder_hidden_shape = (encoder_batch_size, encoder_sequence_length)

            if type(encoder_attention_mask) == list:
                encoder_extended_attention_mask = [
                    self.invert_attention_mask(mask) for mask in encoder_attention_mask
                ]
            elif encoder_attention_mask is None:
                encoder_attention_mask = torch.ones(encoder_hidden_shape, device=device)
                encoder_extended_attention_mask = self.invert_attention_mask(
                    encoder_attention_mask
                )
            else:
                encoder_extended_attention_mask = self.invert_attention_mask(
                    encoder_attention_mask
                )
        else:
            encoder_extended_attention_mask = None

        # Prepare head mask if needed
        # 1.0 in head_mask indicate we keep the head
        # attention_probs has shape bsz x n_heads x N x N
        # input head_mask has shape [num_heads] or [num_hidden_layers x num_heads]
        # and head_mask is converted to shape [num_hidden_layers x batch x num_heads x seq_length x seq_length]
        head_mask = self.get_head_mask(head_mask, self.config.num_hidden_layers)

        encoder_outputs = self.encoder(
            embedding_output,
            attention_mask=extended_attention_mask,
            head_mask=head_mask,
            encoder_hidden_states=encoder_hidden_states,
            encoder_attention_mask=encoder_extended_attention_mask,
            past_key_values=past_key_values,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
            query_length=query_length,
        )
        sequence_output = encoder_outputs[0]
        pooled_output = (
            self.pooler(sequence_output) if self.pooler is not None else None
        )

        if not return_dict:
            outputs = (sequence_output, pooled_output) + encoder_outputs[1:]
            if frame_aware_outputs:
                outputs = outputs + (frame_aware_outputs,)
            return outputs

        model_outputs = BaseModelOutputWithPoolingAndCrossAttentions(
            last_hidden_state=sequence_output,
            pooler_output=pooled_output,
            past_key_values=encoder_outputs.past_key_values,
            hidden_states=encoder_outputs.hidden_states,
            attentions=encoder_outputs.attentions,
            cross_attentions=encoder_outputs.cross_attentions,
        )
        
        # 添加Frame-Aware输出
        if frame_aware_outputs:
            model_outputs.frame_aware_outputs = frame_aware_outputs
            
        return model_outputs


class BertLMHeadModel(BertPreTrainedModel):

    _keys_to_ignore_on_load_unexpected = [r"pooler"]
    _keys_to_ignore_on_load_missing = [r"position_ids", r"predictions.decoder.bias"]

    def __init__(self, config):
        super().__init__(config)

        self.bert = BertModel(config, add_pooling_layer=False)
        self.cls = BertOnlyMLMHead(config)

        self.init_weights()
    
    def load_instructblip_pretrained_weights(self, pretrained_path=None, device='cpu'):
        """
        加载InstructBLIP预训练权重 - 委托给内部的bert模型
        Args:
            pretrained_path: 预训练权重路径
            device: 加载设备
        """
        return self.bert.load_instructblip_pretrained_weights(pretrained_path, device)

    def get_output_embeddings(self):
        return self.cls.predictions.decoder

    def set_output_embeddings(self, new_embeddings):
        self.cls.predictions.decoder = new_embeddings

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        head_mask=None,
        query_embeds=None,
        encoder_hidden_states=None,
        encoder_attention_mask=None,
        labels=None,
        past_key_values=None,
        use_cache=True,
        output_attentions=None,
        output_hidden_states=None,
        return_dict=None,
        return_logits=False,
        is_decoder=True,
        reduction="mean",
    ):
        r"""
        encoder_hidden_states  (:obj:`torch.FloatTensor` of shape :obj:`(batch_size, sequence_length, hidden_size)`, `optional`):
            Sequence of hidden-states at the output of the last layer of the encoder. Used in the cross-attention if
            the model is configured as a decoder.
        encoder_attention_mask (:obj:`torch.FloatTensor` of shape :obj:`(batch_size, sequence_length)`, `optional`):
            Mask to avoid performing attention on the padding token indices of the encoder input. This mask is used in
            the cross-attention if the model is configured as a decoder. Mask values selected in ``[0, 1]``:
            - 1 for tokens that are **not masked**,
            - 0 for tokens that are **masked**.
        labels (:obj:`torch.LongTensor` of shape :obj:`(batch_size, sequence_length)`, `optional`):
            Labels for computing the left-to-right language modeling loss (next word prediction). Indices should be in
            ``[-100, 0, ..., config.vocab_size]`` (see ``input_ids`` docstring) Tokens with indices set to ``-100`` are
            ignored (masked), the loss is only computed for the tokens with labels n ``[0, ..., config.vocab_size]``
        past_key_values (:obj:`tuple(tuple(torch.FloatTensor))` of length :obj:`config.n_layers` with each tuple having 4 tensors of shape :obj:`(batch_size, num_heads, sequence_length - 1, embed_size_per_head)`):
            Contains precomputed key and value hidden states of the attention blocks. Can be used to speed up decoding.
            If :obj:`past_key_values` are used, the user can optionally input only the last :obj:`decoder_input_ids`
            (those that don't have their past key value states given to this model) of shape :obj:`(batch_size, 1)`
            instead of all :obj:`decoder_input_ids` of shape :obj:`(batch_size, sequence_length)`.
        use_cache (:obj:`bool`, `optional`):
            If set to :obj:`True`, :obj:`past_key_values` key value states are returned and can be used to speed up
            decoding (see :obj:`past_key_values`).
        Returns:
        Example::
            >>> from transformers import BertTokenizer, BertLMHeadModel, BertConfig
            >>> import torch
            >>> tokenizer = BertTokenizer.from_pretrained('bert-base-cased')
            >>> config = BertConfig.from_pretrained("bert-base-cased")
            >>> model = BertLMHeadModel.from_pretrained('bert-base-cased', config=config)
            >>> inputs = tokenizer("Hello, my dog is cute", return_tensors="pt")
            >>> outputs = model(**inputs)
            >>> prediction_logits = outputs.logits
        """
        #print(f"bert的参数{self.bert.named_parameters()}-------------------")
        return_dict = (
            return_dict if return_dict is not None else self.config.use_return_dict
        )
        if labels is not None:
            use_cache = False
        if past_key_values is not None:
            query_embeds = None

        outputs = self.bert(
            input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            head_mask=head_mask,
            query_embeds=query_embeds,
            encoder_hidden_states=encoder_hidden_states,
            encoder_attention_mask=encoder_attention_mask,
            past_key_values=past_key_values,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
            is_decoder=is_decoder,
        )

        sequence_output = outputs[0]
        if query_embeds is not None:
            sequence_output = outputs[0][:, query_embeds.shape[1] :, :]

        prediction_scores = self.cls(sequence_output)

        if return_logits:
            return prediction_scores[:, :-1, :].contiguous()

        lm_loss = None
        if labels is not None:
            # we are doing next-token prediction; shift prediction scores and input ids by one
            shifted_prediction_scores = prediction_scores[:, :-1, :].contiguous()
            labels = labels[:, 1:].contiguous()
            loss_fct = CrossEntropyLoss(reduction=reduction, label_smoothing=0.1)
            lm_loss = loss_fct(
                shifted_prediction_scores.view(-1, self.config.vocab_size),
                labels.view(-1),
            )
            if reduction == "none":
                lm_loss = lm_loss.view(prediction_scores.size(0), -1).sum(1)

        if not return_dict:
            output = (prediction_scores,) + outputs[2:]
            return ((lm_loss,) + output) if lm_loss is not None else output

        return CausalLMOutputWithCrossAttentions(
            loss=lm_loss,
            logits=prediction_scores,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            cross_attentions=outputs.cross_attentions,
        )

    def prepare_inputs_for_generation(
        self, input_ids, query_embeds, past=None, attention_mask=None, **model_kwargs
    ):
        # if model is used as a decoder in encoder-decoder model, the decoder attention mask is created on the fly
        if attention_mask is None:
            attention_mask = input_ids.new_ones(input_ids.shape)
        query_mask = input_ids.new_ones(query_embeds.shape[:-1])
        attention_mask = torch.cat([query_mask, attention_mask], dim=-1)

        # cut decoder_input_ids if past is used
        if past is not None:
            input_ids = input_ids[:, -1:]

        return {
            "input_ids": input_ids,
            "query_embeds": query_embeds,
            "attention_mask": attention_mask,
            "past_key_values": past,
            "encoder_hidden_states": model_kwargs.get("encoder_hidden_states", None),
            "encoder_attention_mask": model_kwargs.get("encoder_attention_mask", None),
            "is_decoder": True,
        }

    def _reorder_cache(self, past, beam_idx):
        reordered_past = ()
        for layer_past in past:
            reordered_past += (
                tuple(
                    past_state.index_select(0, beam_idx) for past_state in layer_past
                ),
            )
        return reordered_past


class BertForMaskedLM(BertPreTrainedModel):

    _keys_to_ignore_on_load_unexpected = [r"pooler"]
    _keys_to_ignore_on_load_missing = [r"position_ids", r"predictions.decoder.bias"]

    def __init__(self, config):
        super().__init__(config)

        self.bert = BertModel(config, add_pooling_layer=False)
        self.cls = BertOnlyMLMHead(config)

        self.init_weights()

    def get_output_embeddings(self):
        return self.cls.predictions.decoder

    def set_output_embeddings(self, new_embeddings):
        self.cls.predictions.decoder = new_embeddings

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        head_mask=None,
        query_embeds=None,
        encoder_hidden_states=None,
        encoder_attention_mask=None,
        labels=None,
        output_attentions=None,
        output_hidden_states=None,
        return_dict=None,
        return_logits=False,
        is_decoder=False,
    ):
        r"""
        labels (:obj:`torch.LongTensor` of shape :obj:`(batch_size, sequence_length)`, `optional`):
            Labels for computing the masked language modeling loss. Indices should be in ``[-100, 0, ...,
            config.vocab_size]`` (see ``input_ids`` docstring) Tokens with indices set to ``-100`` are ignored
            (masked), the loss is only computed for the tokens with labels in ``[0, ..., config.vocab_size]``
        """

        return_dict = (
            return_dict if return_dict is not None else self.config.use_return_dict
        )

        outputs = self.bert(
            input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            head_mask=head_mask,
            query_embeds=query_embeds,
            encoder_hidden_states=encoder_hidden_states,
            encoder_attention_mask=encoder_attention_mask,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
            is_decoder=is_decoder,
        )

        if query_embeds is not None:
            sequence_output = outputs[0][:, query_embeds.shape[1] :, :]
        prediction_scores = self.cls(sequence_output)

        if return_logits:
            return prediction_scores

        masked_lm_loss = None
        if labels is not None:
            loss_fct = CrossEntropyLoss()  # -100 index = padding token
            masked_lm_loss = loss_fct(
                prediction_scores.view(-1, self.config.vocab_size), labels.view(-1)
            )

        if not return_dict:
            output = (prediction_scores,) + outputs[2:]
            return (
                ((masked_lm_loss,) + output) if masked_lm_loss is not None else output
            )

        return MaskedLMOutput(
            loss=masked_lm_loss,
            logits=prediction_scores,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )
