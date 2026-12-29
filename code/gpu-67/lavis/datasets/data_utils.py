"""
 Copyright (c) 2022, salesforce.com, inc.
 All rights reserved.
 SPDX-License-Identifier: BSD-3-Clause
 For full license text, see the LICENSE file in the repo root or https://opensource.org/licenses/BSD-3-Clause
"""

import gzip
import logging
import os
import random as rnd
import tarfile
import zipfile
import io
import pickle
import hashlib

import decord
import webdataset as wds
import numpy as np
import torch
from torch.utils.data.dataset import IterableDataset, ChainDataset
from decord import VideoReader
from lavis.common.registry import registry
from lavis.datasets.datasets.base_dataset import ConcatDataset
from tqdm import tqdm
from PIL import Image, ImageFile
from functools import lru_cache

decord.bridge.set_bridge("torch")
MAX_INT = registry.get("MAX_INT")

ImageFile.LOAD_TRUNCATED_IMAGES = True


def load_video(video_path, n_frms=MAX_INT, height=-1, width=-1, sampling="uniform"):
    vr = VideoReader(uri=video_path, height=height, width=width)

    vlen = len(vr)
    start, end = 0, vlen

    n_frms = min(n_frms, vlen)

    if sampling == "uniform":
        indices = np.arange(start, end, vlen / n_frms).astype(int)
    elif sampling == "headtail":
        indices_h = sorted(rnd.sample(range(vlen // 2), n_frms // 2))
        indices_t = sorted(rnd.sample(range(vlen // 2, vlen), n_frms // 2))
        indices = indices_h + indices_t
    else:
        raise NotImplementedError

    # get_batch -> T, H, W, C
    frms = vr.get_batch(indices).permute(3, 0, 1, 2).float()  # (C, T, H, W)

    return frms


def apply_to_sample(f, sample):
    if len(sample) == 0:
        return {}

    def _apply(x):
        if torch.is_tensor(x):
            return f(x)
        elif isinstance(x, dict):
            return {key: _apply(value) for key, value in x.items()}
        elif isinstance(x, list):
            return [_apply(x) for x in x]
        else:
            return x

    return _apply(sample)


def move_to_cuda(sample):
    def _move_to_cuda(tensor):
        return tensor.cuda()

    return apply_to_sample(_move_to_cuda, sample)


def prepare_sample(samples, cuda_enabled=True):
    if cuda_enabled:
        samples = move_to_cuda(samples)

    # TODO fp16 support

    return samples


def reorg_datasets_by_split(datasets):
    """
    Organizes datasets by split.

    Args:
        datasets: dict of torch.utils.data.Dataset objects by name.

    Returns:
        Dict of datasets by split {split_name: List[Datasets]}.
    """
    # if len(datasets) == 1:
    #     return datasets[list(datasets.keys())[0]]
    # else:
    reorg_datasets = dict()

    # reorganize by split
    for _, dataset in datasets.items():
        for split_name, dataset_split in dataset.items():
            if split_name not in reorg_datasets:
                reorg_datasets[split_name] = [dataset_split]
            else:
                reorg_datasets[split_name].append(dataset_split)

    return reorg_datasets


def concat_datasets(datasets):
    """
    Concatenates multiple datasets into a single dataset.

    It supports may-style datasets and DataPipeline from WebDataset. Currently, does not support
    generic IterableDataset because it requires creating separate samplers.

    Now only supports conctenating training datasets and assuming validation and testing
    have only a single dataset. This is because metrics should not be computed on the concatenated
    datasets.

    Args:
        datasets: dict of torch.utils.data.Dataset objects by split.

    Returns:
        Dict of concatenated datasets by split, "train" is the concatenation of multiple datasets,
        "val" and "test" remain the same.

        If the input training datasets contain both map-style and DataPipeline datasets, returns
        a tuple, where the first element is a concatenated map-style dataset and the second
        element is a chained DataPipeline dataset.

    """
    # concatenate datasets in the same split
    for split_name in datasets:
        if split_name != "train":
            assert (
                len(datasets[split_name]) == 1
            ), "Do not support multiple {} datasets.".format(split_name)
            datasets[split_name] = datasets[split_name][0]
        else:
            iterable_datasets, map_datasets = [], []
            for dataset in datasets[split_name]:
                if isinstance(dataset, wds.DataPipeline):
                    logging.info(
                        "Dataset {} is IterableDataset, can't be concatenated.".format(
                            dataset
                        )
                    )
                    iterable_datasets.append(dataset)
                elif isinstance(dataset, IterableDataset):
                    raise NotImplementedError(
                        "Do not support concatenation of generic IterableDataset."
                    )
                else:
                    map_datasets.append(dataset)

            # if len(iterable_datasets) > 0:
            # concatenate map-style datasets and iterable-style datasets separately
            chained_datasets = (
                ChainDataset(iterable_datasets) if len(iterable_datasets) > 0 else None
            )
            concat_datasets = (
                ConcatDataset(map_datasets) if len(map_datasets) > 0 else None
            )

            train_datasets = concat_datasets, chained_datasets
            train_datasets = tuple([x for x in train_datasets if x is not None])
            train_datasets = (
                train_datasets[0] if len(train_datasets) == 1 else train_datasets
            )

            datasets[split_name] = train_datasets

    return datasets


def extract_archive(from_path, to_path=None, overwrite=False):
    """Extract archive.

    Args:
        from_path: the path of the archive.
        to_path: the root path of the extracted files (directory of from_path)
        overwrite: overwrite existing files (False)

    Returns:
        List of paths to extracted files even if not overwritten.

    Examples:
        >>> url = 'http://www.quest.dcs.shef.ac.uk/wmt16_files_mmt/validation.tar.gz'
        >>> from_path = './validation.tar.gz'
        >>> to_path = './'
        >>> torchtext.utils.download_from_url(url, from_path)
        >>> torchtext.utils.extract_archive(from_path, to_path)
        >>> ['.data/val.de', '.data/val.en']
        >>> torchtext.utils.download_from_url(url, from_path)
        >>> torchtext.utils.extract_archive(from_path, to_path)
        >>> ['.data/val.de', '.data/val.en']

    """

    if to_path is None:
        to_path = os.path.dirname(from_path)

    if from_path.endswith((".tar.gz", ".tgz")):
        logging.info("Opening tar file {} to {}.".format(from_path, to_path))
        with tarfile.open(from_path, "r") as tar:
            files = []
            for file_ in tqdm(tar):
                file_path = os.path.join(to_path, file_.name)
                if file_.isfile():
                    files.append(file_path)
                    if os.path.exists(file_path):
                        logging.info("{} already extracted.".format(file_path))
                        if not overwrite:
                            continue
                tar.extract(file_, to_path)
            logging.info("Finished extracting tar file {}.".format(from_path))
            return files

    elif from_path.endswith(".zip"):
        assert zipfile.is_zipfile(from_path), from_path
        logging.info("Opening zip file {} to {}.".format(from_path, to_path))
        with zipfile.ZipFile(from_path, "r") as zfile:
            files = []
            for file_ in tqdm(zfile.namelist()):
                file_path = os.path.join(to_path, file_)
                files.append(file_path)
                if os.path.exists(file_path):
                    logging.info("{} already extracted.".format(file_path))
                    if not overwrite:
                        continue
                zfile.extract(file_, to_path)
        files = [f for f in files if os.path.isfile(f)]
        logging.info("Finished extracting zip file {}.".format(from_path))
        return files

    elif from_path.endswith(".gz"):
        logging.info("Opening gz file {} to {}.".format(from_path, to_path))
        default_block_size = 65536
        filename = from_path[:-3]
        files = [filename]
        with gzip.open(from_path, "rb") as gzfile, open(filename, "wb") as d_file:
            while True:
                block = gzfile.read(default_block_size)
                if not block:
                    break
                else:
                    d_file.write(block)
            d_file.write(block)
        logging.info("Finished extracting gz file {}.".format(from_path))
        return files

    else:
        raise NotImplementedError(
            "We currently only support tar.gz, .tgz, .gz and zip achives."
        )


def save_frames_grid(img_array, out_path):
    import torch
    from torchvision.utils import make_grid

    if len(img_array.shape) == 3:
        img_array = img_array.unsqueeze(0)
    elif len(img_array.shape) == 5:
        b, t, c, h, w = img_array.shape
        img_array = img_array.view(-1, c, h, w)
    elif len(img_array.shape) == 4:
        pass
    else:
        raise NotImplementedError(
            "Supports only (b,t,c,h,w)-shaped inputs. First two dimensions can be ignored."
        )

    assert img_array.shape[1] == 3, "Exepcting input shape of (H, W, 3), i.e. RGB-only."

    grid = make_grid(img_array)
    ndarr = grid.permute(1, 2, 0).to("cpu", torch.uint8).numpy()

    from PIL import Image
    img = Image.fromarray(ndarr)

    img.save(out_path)


def load_image(image_path, image_size=None):
    if image_path.startswith("http"):
        # 略，处理网络图片
        pass
    else:
        with open(image_path, "rb") as f:
            img = Image.open(f).convert("RGB")

    if image_size is not None:
        img = img.resize((image_size, image_size))
    
    return img


def get_cache_path(path, cache_dir, processor_name="default"):
    """获取缓存文件路径"""
    if cache_dir is None:
        return None
    
    # 计算原文件的哈希值作为缓存文件名
    file_hash = hashlib.md5(path.encode('utf-8')).hexdigest()
    cache_path = os.path.join(cache_dir, processor_name, file_hash[:2], f"{file_hash}.pkl")
    return cache_path


def save_to_cache(data, cache_path):
    """保存处理后的数据到缓存"""
    if cache_path is None:
        return
    
    try:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        with open(cache_path, "wb") as f:
            pickle.dump(data, f)
    except Exception as e:
        logging.warning(f"无法保存缓存: {e}")


def load_from_cache(cache_path):
    """从缓存加载数据"""
    if cache_path is None or not os.path.exists(cache_path):
        return None
    
    try:
        with open(cache_path, "rb") as f:
            return pickle.load(f)
    except Exception as e:
        logging.warning(f"无法加载缓存: {e}")
        # 如果加载缓存失败，删除可能损坏的缓存文件
        try:
            os.remove(cache_path)
        except:
            pass
        return None


def load_and_transform_image(image_path, transform_func, cache_dir=None, processor_name="default"):
    """加载图像并应用变换，支持缓存"""
    # 检查缓存
    cache_path = get_cache_path(image_path, cache_dir, processor_name)
    cached_data = load_from_cache(cache_path)
    if cached_data is not None:
        return cached_data
    
    # 加载并处理图像
    img = load_image(image_path)
    transformed_img = transform_func(img)
    
    # 保存到缓存
    save_to_cache(transformed_img, cache_path)
    
    return transformed_img


def load_and_transform_video(video_path, transform_func, n_frms=8, cache_dir=None, processor_name="default"):
    """加载视频并应用变换，支持缓存"""
    # 为视频生成特定的缓存路径，包含帧数
    if cache_dir is not None:
        file_hash = hashlib.md5(f"{video_path}_{n_frms}".encode('utf-8')).hexdigest()
        cache_path = os.path.join(cache_dir, processor_name, file_hash[:2], f"{file_hash}.pkl")
        cached_data = load_from_cache(cache_path)
        if cached_data is not None:
            return cached_data
    else:
        cache_path = None
    
    # 加载并处理视频
    video = load_video(video_path, n_frms=n_frms)
    transformed_video = transform_func(video)
    
    # 保存到缓存
    save_to_cache(transformed_video, cache_path)
    
    return transformed_video


def preprocess_for_gpu(sample, device, dtype=torch.float32):
    """将样本预处理到GPU上，减少CPU-GPU数据传输时间"""
    if isinstance(sample, torch.Tensor):
        return sample.to(device, dtype=dtype, non_blocking=True)
    elif isinstance(sample, dict):
        return {k: preprocess_for_gpu(v, device, dtype) for k, v in sample.items()}
    elif isinstance(sample, list):
        return [preprocess_for_gpu(x, device, dtype) for x in sample]
    elif isinstance(sample, np.ndarray):
        return torch.from_numpy(sample).to(device, dtype=dtype, non_blocking=True)
    else:
        return sample


def prepare_sample(samples, cuda_enabled=False, preprocess_on_gpu=False):
    """
    将样本移动到GPU设备上
    
    Args:
        samples: 输入样本
        cuda_enabled: 是否启用CUDA
        preprocess_on_gpu: 是否将预处理放在GPU上执行
    """
    if cuda_enabled:
        device = torch.device("cuda")
        
        if preprocess_on_gpu:
            samples = preprocess_for_gpu(samples, device)
        else:
            if isinstance(samples, torch.Tensor):
                samples = samples.to(device, non_blocking=True)
            elif isinstance(samples, dict):
                for key in samples:
                    if isinstance(samples[key], torch.Tensor):
                        samples[key] = samples[key].to(device, non_blocking=True)
    
    return samples
