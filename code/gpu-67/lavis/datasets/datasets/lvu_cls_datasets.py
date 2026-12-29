"""
 Copyright (c) 2022, salesforce.com, inc.
 All rights reserved.
 SPDX-License-Identifier: BSD-3-Clause
 For full license text, see the LICENSE file in the repo root or https://opensource.org/licenses/BSD-3-Clause
"""

import os
import json
import re
from PIL import Image

import pandas as pd
import numpy as np
import torch
from torchvision.transforms.functional import pil_to_tensor

from lavis.datasets.datasets.video_vqa_datasets import VideoQADataset
from lavis.datasets.data_utils import load_from_cache, save_to_cache, get_cache_path

class LVUCLSDataset(VideoQADataset):
    def __init__(self, vis_processor, text_processor, vis_root, ann_paths, 
                 history, num_frames, task, stride=10, split='train', cache_dir=None):
        """
        vis_root (string): Root directory of videos (e.g. LVU/videos/)
        ann_root (string): directory to store the gt_dict file
        cache_dir (string): directory to cache preprocessed frames
        """
        self.vis_root = vis_root
        self.cache_dir = cache_dir
        
        task_list = ['director', 'genre', 'relationship', 'scene', 'way_speaking', 'writer', 'year']
        assert task in task_list, f'Invalid task {task}, must be one of {task_list}'
        self.task = task

        self.gt_dict = {}
        for ann_path in ann_paths:
            self.gt_dict.update(json.load(open(ann_path)))

        self.fps = 10
        self.annotation = {}
        self.stride = stride
        for video_id in self.gt_dict:
            if task in self.gt_dict[video_id]:
                duration = self.gt_dict[video_id]['duration']
                video_length = self.gt_dict[video_id]['num_frames']
                label = self.gt_dict[video_id][task]
                label_after_process = text_processor(label)
                assert label == label_after_process, "{} not equal to {}".format(label, label_after_process)
                self.annotation[f'{video_id}_0'] = {'video_id': video_id, 'start': 0, 'label': label_after_process, 'duration': duration, 'video_length': video_length, 'answer': self.gt_dict[video_id][f'{task}_answer']}
                for start in range(self.stride, duration - history + 1, self.stride):
                    video_start_id = f'{video_id}_{start}'
                    self.annotation[video_start_id] = {'video_id': video_id, 'start': start, 'label': label_after_process, 'duration': duration, 'video_length': video_length, 'answer': self.gt_dict[video_id][f'{task}_answer']}
            video_path = os.path.join('.', 'data', 'lvu', 'videos', f'{video_id}.mp4')
            if not os.path.isfile(video_path):
                continue
        
        self.data_list = list(self.annotation.keys())
        self.data_list.sort()

        self.history = history
        self.num_frames = num_frames
        self.vis_processor = vis_processor
        self.text_processor = text_processor
        
        # 预计算并缓存所有文本输入
        self.text_cache = {}
        for video_start_id in self.data_list:
            self.text_cache[video_start_id] = {
                "text_input": self.text_processor(f'what is the {self.task} of the movie?'),
                "caption": self.text_processor(self.annotation[video_start_id]['label'])
            }

    def _get_video_frames(self, video_id, selected_frame_index):
        """获取视频帧，支持缓存"""
        if self.cache_dir is not None:
            # 计算帧列表的缓存键
            cache_key = f"{video_id}_frames_{'-'.join(map(str, selected_frame_index))}"
            cache_path = get_cache_path(cache_key, self.cache_dir, "lvu_frames")
            
            # 尝试从缓存加载
            cached_frames = load_from_cache(cache_path)
            if cached_frames is not None:
                return cached_frames
        
        # 如果没有缓存或缓存不可用，加载帧
        frame_list = []
        for frame_index in selected_frame_index:
            frame_path = os.path.join(self.vis_root, video_id, f"frame{frame_index + 1:06d}.jpg")
            frame = Image.open(frame_path).convert("RGB")
            frame = pil_to_tensor(frame).to(torch.float32)
            frame_list.append(frame)
        
        video = torch.stack(frame_list, dim=1)
        
        # 保存到缓存
        if self.cache_dir is not None:
            save_to_cache(video, cache_path)
        
        return video

    def __getitem__(self, index):
        video_start_id = self.data_list[index]
        anno = self.annotation[video_start_id]
        video_id = anno['video_id']

        start_time = anno['start']
        end_time = min(start_time + self.history - 1, anno['duration'])

        start_frame_index = int(start_time * self.fps)
        end_frame_index = min(int(end_time * self.fps), anno['video_length'] - 1)
        selected_frame_index = np.rint(np.linspace(start_frame_index, end_frame_index, self.num_frames)).astype(int).tolist()
        
        # 加载视频帧（带缓存）
        video = self._get_video_frames(video_id, selected_frame_index)
        
        # 应用视觉处理器（这一步通常比较快且不占用太多CPU，可以不缓存）
        video = self.vis_processor(video)

        # 使用预计算的文本输入
        text_input = self.text_cache[video_start_id]["text_input"]
        caption = self.text_cache[video_start_id]["caption"]
        
        return {
            "image": video,
            "text_input": text_input,
            "text_output": caption,
            "image_id": video_start_id,
            "question_id": video_start_id,
        }

    def __len__(self):
        return len(self.data_list)

class LVUCLSEvalDataset(LVUCLSDataset):
    def __init__(self, vis_processor, text_processor, vis_root, ann_paths, 
                 history, num_frames, task, stride=10, split='val', cache_dir=None):
        
        super().__init__(vis_processor, text_processor, vis_root, ann_paths, 
                 history, num_frames, task, stride=stride, split=split, cache_dir=cache_dir)

    def __getitem__(self, index):
        video_start_id = self.data_list[index]
        anno = self.annotation[video_start_id]
        video_id = anno['video_id']

        start_time = anno['start']
        end_time = min(start_time + self.history - 1, anno['duration'])

        start_frame_index = int(start_time * self.fps)
        end_frame_index = min(int(end_time * self.fps), anno['video_length'] - 1)
        selected_frame_index = np.rint(np.linspace(start_frame_index, end_frame_index, self.num_frames)).astype(int).tolist()
        
        # 加载视频帧（带缓存）
        video = self._get_video_frames(video_id, selected_frame_index)
        
        # 应用视觉处理器
        video = self.vis_processor(video)

        # 使用预计算的文本输入
        text_input = self.text_cache[video_start_id]["text_input"]
        caption = self.text_cache[video_start_id]["caption"]
        
        return {
            "image": video,
            "text_input": text_input,
            "prompt": text_input,
            "text_output": caption,
            "image_id": video_start_id,
            "question_id": video_start_id,
        }

