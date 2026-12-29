from breakfast_config import setup_project_path, load_config, modify_config_for_split
from breakfast_dataset_builder import build_task_and_dataset, create_dataloader
from breakfast_data_processor import process_dataloader
import traceback

def preprocess_worker(rank, world_size, cfg_path, output_dir, splits):
    """
    预处理工作进程，按照lvu格式处理所有分割的数据
    """
    try:
        # 设置项目路径
        setup_project_path()
        
        # 加载配置
        cfg = load_config(cfg_path)
        
        total_processed = 0
        total_errors = 0
        
        # 处理所有指定的分割
        for split in splits:
            print(f"[Rank {rank}] 开始处理分割: {split}")
            
            # 修改配置
            split_cfg = modify_config_for_split(cfg, split)
            
            # 构建数据集
            dataset = build_task_and_dataset(split_cfg, split)
            
            # 创建数据加载器
            loader = create_dataloader(dataset, rank, world_size)
            
            # 处理数据
            processed, errors = process_dataloader(loader, output_dir, rank)
            total_processed += processed
            total_errors += errors
            
            print(f"[Rank {rank}] 完成分割 {split}: 处理 {processed} 个，错误 {errors} 个")
        
        print(f"[Rank {rank}] 总计: 处理 {total_processed} 个，错误 {total_errors} 个")
        
    except Exception as e:
        print(f"[Rank {rank}] 工作进程致命错误: {e}")
        traceback.print_exc() 