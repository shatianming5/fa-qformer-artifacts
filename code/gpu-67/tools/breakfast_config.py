import os
import sys

def setup_project_path():
    """将项目根目录添加到Python路径"""
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

def load_config(cfg_path):
    """加载配置文件"""
    from argparse import Namespace
    from lavis.common.config import Config
    mock_args = Namespace(cfg_path=cfg_path, options=[])
    return Config(mock_args)

def modify_config_for_split(cfg, split):
    """修改配置以处理特定的数据集分割"""
    cfg.config.run.train_splits = [split] if split == "train" else []
    cfg.config.run.valid_splits = [split] if split == "val" else []
    cfg.config.run.test_splits = [split] if split == "test" else []
    return cfg 