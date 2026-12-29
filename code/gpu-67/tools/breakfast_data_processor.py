import os
import traceback

def extract_video_id(sample):
    """从样本中提取video_id"""
    if 'image_id' in sample:
        return sample['image_id'][0] if isinstance(sample['image_id'], list) else sample['image_id']
    elif 'instance_id' in sample:
        return sample['instance_id'][0] if isinstance(sample['instance_id'], list) else sample['instance_id']
    elif 'video_id' in sample:
        return sample['video_id'][0] if isinstance(sample['video_id'], list) else sample['video_id']
    else:
        return None

def process_sample_to_lvu_format(sample):
    """将样本转换为lvu格式"""
    import torch
    
    video_id = extract_video_id(sample)
    if video_id is None:
        return None, None
    
    # 提取视频数据
    video_data = None
    num_frames = 0
    
    if 'image' in sample:
        video_data = sample['image']
        if isinstance(video_data, torch.Tensor):
            video_data = video_data.cpu()
            if len(video_data.shape) == 5:  # [batch, C, T, H, W]
                video_data = video_data.squeeze(0)  # 移除batch维度: [C, T, H, W]
            elif len(video_data.shape) == 4:  # [batch, C, H, W]
                video_data = video_data.squeeze(0)  # 移除batch维度
                if len(video_data.shape) == 3:  # [C, H, W] -> [C, 1, H, W]
                    video_data = video_data.unsqueeze(1)
            num_frames = video_data.shape[1] if len(video_data.shape) == 4 else 1
    
    # 构建lvu格式的数据
    lvu_data = {
        'video': video_data,
        'num_frames': num_frames,
        'video_id': video_id
    }
    
    return video_id, lvu_data

def save_processed_sample(video_id, data, output_dir):
    """保存处理后的样本"""
    import torch
    
    save_path = os.path.join(output_dir, f"{video_id}.pt")
    if os.path.exists(save_path):
        return False  # 已存在，跳过
    
    torch.save(data, save_path)
    return True

def process_dataloader(loader, output_dir, rank):
    """处理数据加载器中的所有数据"""
    from tqdm import tqdm
    
    progress_bar = tqdm(loader, desc=f"Processing (Rank {rank})") if rank == 0 else loader
    processed_count = 0
    error_count = 0
    
    for i, sample in enumerate(progress_bar):
        try:
            video_id, lvu_data = process_sample_to_lvu_format(sample)
            if video_id is None or lvu_data is None:
                print(f"[Rank {rank}] 无法提取video_id，跳过样本 {i}")
                error_count += 1
                continue
            
            if save_processed_sample(video_id, lvu_data, output_dir):
                processed_count += 1
                
        except Exception as e:
            print(f"[Rank {rank}] 处理样本 {i} 时出错: {e}")
            traceback.print_exc()
            error_count += 1
    
    return processed_count, error_count 