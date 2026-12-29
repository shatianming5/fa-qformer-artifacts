def build_task_and_dataset(cfg, split):
    """构建任务和数据集"""
    from lavis.common.registry import registry
    # 从注册表中获取任务类
    task_cls = registry.get_task_class(cfg.config.run.task)
    
    # 实例化任务对象
    task = task_cls(
        num_beams=cfg.config.run.num_beams,
        max_len=cfg.config.run.max_len,
        min_len=cfg.config.run.min_len,
        evaluate=cfg.config.run.evaluate,
    )
    
    # 构建数据集
    datasets = task.build_datasets(cfg)
    dataset = datasets['breakfast_cls'][split]
    
    return dataset

def create_dataloader(dataset, rank, world_size):
    """创建数据加载器"""
    import torch
    from torch.utils.data import DataLoader
    
    sampler = torch.utils.data.distributed.DistributedSampler(
        dataset,
        num_replicas=world_size,
        rank=rank,
        shuffle=False
    )
    
    loader = DataLoader(
        dataset,
        batch_size=1,
        sampler=sampler,
        num_workers=0,
        pin_memory=False
    )
    
    return loader 