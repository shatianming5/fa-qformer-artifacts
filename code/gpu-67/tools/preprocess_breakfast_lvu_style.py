import os
import sys
import argparse
import multiprocessing as mp

# 将项目根目录添加到Python路径
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from breakfast_worker import preprocess_worker

def main():
    parser = argparse.ArgumentParser(description="按照LVU格式预处理Breakfast数据集")
    parser.add_argument("--cfg-path", required=True, help="配置文件路径")
    parser.add_argument("--output-dir", default="data/breakfast/preprocessed", help="输出目录")
    parser.add_argument("--num-processes", type=int, default=4, help="并行进程数")
    parser.add_argument("--splits", type=str, default="train,val,test", help="要处理的数据分割")
    args = parser.parse_args()

    splits_to_process = [s.strip() for s in args.splits.split(',')]

    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)
    
    print(f"==================================================")
    print(f"按照LVU格式预处理Breakfast数据集")
    print(f"处理分割: {splits_to_process}")
    print(f"输出目录: {args.output_dir}")
    print(f"并行进程数: {args.num_processes}")
    print(f"==================================================")

    world_size = args.num_processes
    if world_size > 1:
        print(f"启动 {world_size} 个并行进程...")
        processes = []
        context = mp.get_context("spawn")
        for rank in range(world_size):
            p = context.Process(
                target=preprocess_worker, 
                args=(rank, world_size, args.cfg_path, args.output_dir, splits_to_process)
            )
            p.start()
            processes.append(p)
        
        for p in processes:
            p.join()
    else:
        print("使用单进程处理...")
        preprocess_worker(0, 1, args.cfg_path, args.output_dir, splits_to_process)

    print("\n所有数据处理完成！")

if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main() 