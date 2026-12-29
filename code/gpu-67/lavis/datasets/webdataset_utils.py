"""
WebDataset utilities for LAVIS.
"""
import logging
import os
import random
from typing import Dict, List, Optional, Tuple, Union

import torch
import webdataset as wds
from PIL import Image
from torch.utils.data import DataLoader, DistributedSampler

logger = logging.getLogger(__name__)


def identity(x):
    """Identity function used as default processor"""
    return x


def split_webdataset_by_worker(urls, num_shards=None):
    """Split WebDataset by worker to avoid duplicate processing."""
    if isinstance(urls, str):
        urls = urls.split("::")
    
    if num_shards is None:
        # 尝试获取worker_info
        worker_info = torch.utils.data.get_worker_info()
        if worker_info:
            # 按worker分配数据分片
            num_workers = worker_info.num_workers
            worker_id = worker_info.id
            if num_workers > 1:
                urls_per_worker = len(urls) // num_workers
                start_idx = worker_id * urls_per_worker
                end_idx = start_idx + urls_per_worker if worker_id < num_workers - 1 else len(urls)
                return urls[start_idx:end_idx]
    
    return urls


def create_webdataset(
    urls: Union[str, List[str]],
    vis_processor=None,
    text_processor=None,
    handler=None,
    meta_processor=None,
    image_key="jpg",
    caption_key="txt",
    cache_path=None,
    shardshuffle=True,
    shuffle_buffer=1000,
    batch_size=32,
    num_prepro_workers=4,
    seed=42,
    num_shards=None,
):
    """
    创建和配置WebDataset数据集。
    
    Args:
        urls: WebDataset URLs（.tar文件路径或其列表）
        vis_processor: 图像处理函数
        text_processor: 文本处理函数
        handler: 错误处理函数
        meta_processor: 元数据处理函数
        image_key: 图像文件扩展名/键
        caption_key: 文本文件扩展名/键
        cache_path: 缓存路径
        shardshuffle: 是否对分片进行洗牌
        shuffle_buffer: 洗牌缓冲区大小
        batch_size: 批次大小
        num_prepro_workers: 预处理工作线程数
        seed: 随机种子
        num_shards: 分片数量
    
    Returns:
        webdataset.DataPipeline: 配置好的WebDataset数据管道
    """
    if vis_processor is None:
        vis_processor = identity
    if text_processor is None:
        text_processor = identity
    if meta_processor is None:
        meta_processor = identity
    
    if cache_path is not None:
        os.makedirs(cache_path, exist_ok=True)
        
    if handler is None:
        # 默认跳过错误样本
        handler = wds.handlers.warn_and_continue
        
    # 分配数据分片给工作线程
    if num_shards:
        urls = split_webdataset_by_worker(urls, num_shards)

    # 创建WebDataset数据管道
    dataset = wds.WebDataset(
        urls,
        handler=handler,
        cache_dir=cache_path,
        shardshuffle=shardshuffle,
        nodesplitter=None,  # 不在节点级别分割，而是在worker级别
    )
    
    # 设置随机种子
    if seed is not None:
        dataset = dataset.with_epoch(1000000000)  # 大epoch数确保不会提前停止
        random.seed(seed)
        
    if shardshuffle:
        # 对分片进行洗牌
        dataset = dataset.shuffle(shuffle_buffer)

    # 解码和预处理样本
    def preprocess_sample(sample):
        """解码和处理单个样本"""
        try:
            # 处理图像
            if image_key in sample:
                image_data = sample[image_key]
                if isinstance(image_data, bytes):
                    image = Image.open(io.BytesIO(image_data)).convert("RGB")
                    image = vis_processor(image)
                    sample[image_key] = image
                else:
                    # 如果已经处理过，无需再处理
                    sample[image_key] = image_data
                    
            # 处理文本
            if caption_key in sample:
                if isinstance(sample[caption_key], bytes):
                    text = sample[caption_key].decode("utf-8")
                    text = text_processor(text)
                    sample[caption_key] = text
                    
            # 处理元数据
            if "__key__" in sample:
                sample = meta_processor(sample)
                
            return sample
        except Exception as e:
            logger.warning(f"Error processing sample: {e}")
            return None
            
    # 应用预处理
    dataset = dataset.map(preprocess_sample, handler=handler)
    
    # 过滤掉None (失败的样本)
    dataset = dataset.select(lambda x: x is not None)

    # 添加批处理支持
    dataset = dataset.batched(batch_size, partial=False)
    
    # 使用PyTorch预处理工作线程
    dataset = dataset.with_epoch(1000000000)  # 大epoch数确保不会提前停止
    
    return dataset


def convert_base_dataset_to_webdataset(
    base_dataset,
    handler=None,
    output_dir=None,
    shard_size=1000,
    prefix="lavis_dataset",
):
    """
    将基础数据集转换为WebDataset格式（.tar文件）
    
    Args:
        base_dataset: 要转换的基础数据集
        handler: 错误处理函数
        output_dir: 输出目录
        shard_size: 每个分片的样本数
        prefix: 输出文件前缀
        
    Returns:
        str: 生成的WebDataset URL
    """
    from webdataset.writer import ShardWriter
    import io
    
    if output_dir is None:
        raise ValueError("output_dir must be specified")
        
    os.makedirs(output_dir, exist_ok=True)
    
    # 确定输出路径模板
    pattern = os.path.join(output_dir, f"{prefix}-%06d.tar")
    
    # 创建ShardWriter
    with ShardWriter(pattern, maxcount=shard_size) as writer:
        for idx, sample in enumerate(base_dataset):
            # 提取样本
            try:
                # 假设样本有image和text/caption键
                image = sample.get("image")
                text = sample.get("text") or sample.get("caption")
                
                # 将图像转换为字节
                if image is not None:
                    if isinstance(image, Image.Image):
                        buffer = io.BytesIO()
                        image.save(buffer, format="JPEG")
                        image_bytes = buffer.getvalue()
                    elif isinstance(image, torch.Tensor):
                        # 转换张量为PIL图像，然后转换为字节
                        image_pil = Image.fromarray(image.numpy().astype('uint8').transpose(1, 2, 0))
                        buffer = io.BytesIO()
                        image_pil.save(buffer, format="JPEG")
                        image_bytes = buffer.getvalue()
                    else:
                        # 假设已经是字节格式
                        image_bytes = image
                else:
                    continue  # 跳过无图像的样本
                    
                # 准备文本
                if text is not None:
                    if not isinstance(text, bytes):
                        text_bytes = text.encode("utf-8")
                    else:
                        text_bytes = text
                else:
                    text_bytes = b""
                    
                # 准备元数据
                metadata = {k: v for k, v in sample.items() 
                           if k not in ["image", "text", "caption"]}
                
                # 生成样本键
                sample_key = f"{idx:08d}"
                
                # 写入样本
                writer.write({
                    "__key__": sample_key,
                    "jpg": image_bytes,
                    "txt": text_bytes,
                    "json": metadata if metadata else None,
                })
            except Exception as e:
                if handler:
                    handler(e)
                else:
                    logger.warning(f"Error processing sample {idx}: {e}")
    
    # 返回WebDataset URL
    return pattern.replace("%06d", "{000000..999999}") 