#!/usr/bin/env python3
"""
Breakfast数据集预处理运行脚本
按照LVU格式预处理breakfast数据集，生成统一的.pt文件
"""

import os
import sys
import subprocess
import argparse

def main():
    parser = argparse.ArgumentParser(description="运行Breakfast数据集预处理")
    parser.add_argument("--cfg-path", default="lavis/projects/malmm/cls_breakfast.yaml", 
                        help="配置文件路径")
    parser.add_argument("--output-dir", default="data/breakfast/preprocessed", 
                        help="输出目录")
    parser.add_argument("--num-processes", type=int, default=4, 
                        help="并行进程数")
    parser.add_argument("--splits", type=str, default="train,val,test", 
                        help="要处理的数据分割")
    parser.add_argument("--check-only", action="store_true", 
                        help="仅检查预处理状态，不运行预处理")
    args = parser.parse_args()

    # 检查配置文件是否存在
    if not os.path.exists(args.cfg_path):
        print(f"错误: 配置文件不存在: {args.cfg_path}")
        return False

    # 检查预处理状态
    if os.path.exists(args.output_dir):
        pt_files = [f for f in os.listdir(args.output_dir) if f.endswith('.pt')]
        if pt_files:
            print(f"找到已预处理的数据: {len(pt_files)} 个文件")
            if args.check_only:
                print("预处理状态: 完成")
                return True
            else:
                response = input("数据已存在，是否重新预处理? (y/N): ")
                if response.lower() != 'y':
                    print("跳过预处理")
                    return True
    else:
        if args.check_only:
            print("预处理状态: 未完成")
            return False

    # 运行预处理
    print(f"开始预处理breakfast数据集...")
    print(f"配置文件: {args.cfg_path}")
    print(f"输出目录: {args.output_dir}")
    print(f"进程数: {args.num_processes}")
    print(f"数据分割: {args.splits}")

    cmd = [
        "python", "tools/preprocess_breakfast_lvu_style.py",
        "--cfg-path", args.cfg_path,
        "--output-dir", args.output_dir,
        "--num-processes", str(args.num_processes),
        "--splits", args.splits
    ]

    try:
        result = subprocess.run(cmd, check=True)
        print("预处理完成!")
        
        # 验证输出
        if os.path.exists(args.output_dir):
            pt_files = [f for f in os.listdir(args.output_dir) if f.endswith('.pt')]
            print(f"生成了 {len(pt_files)} 个预处理文件")
            return True
        else:
            print("错误: 预处理完成但未找到输出文件")
            return False
            
    except subprocess.CalledProcessError as e:
        print(f"预处理失败: {e}")
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1) 