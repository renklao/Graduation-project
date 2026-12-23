"""CIFAR-100 数据划分、归一化与可复用的 PyTorch DataLoader。"""
from copy import copy
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from torchvision.datasets import CIFAR100

ROOT = Path(__file__).resolve().parent / 'data'
SPLIT = ROOT / 'split.json'
SEED = 42
VAL_PER_CLASS = 50


def stratified_split(targets):
    """返回官方训练集中的 0 起始编号；每类独立打乱，最后按原始编号排序。"""
    rng = np.random.default_rng(SEED)
    labels = np.asarray(targets)
    val_mask = np.zeros(len(labels), dtype=bool)
    for cls in range(100):
        indices = np.flatnonzero(labels == cls)
        if len(indices) != 500:
            raise ValueError(f'类别 {cls} 的训练样本数量异常')
        val_mask[rng.permutation(indices)[:VAL_PER_CLASS]] = True
    return np.flatnonzero(~val_mask).tolist(), np.flatnonzero(val_mask).tolist()


def channel_stats(images, indices):
    """仅统计未增强的拟合图像。分块计算 RGB 像素总体均值和标准差。"""
    total = np.zeros(3, dtype=np.float64)
    squares = np.zeros_like(total)
    for start in range(0, len(indices), 512):
        pixels = images[indices[start:start + 512]].astype(np.float64) / 255
        total += pixels.sum(axis=(0, 1, 2))
        squares += np.square(pixels).sum(axis=(0, 1, 2))
    count = len(indices) * 32 * 32
    mean = total / count
    return mean.tolist(), np.sqrt(squares / count - mean**2).tolist()


def prepare():
    """优先复用已校验的本地文件，缺失时由 torchvision 下载并解压。"""
    train = CIFAR100(ROOT, train=True, download=True)
    fit, val = stratified_split(train.targets)
    mean, std = channel_stats(train.data, fit)
    info = dict(seed=SEED, val_per_class=VAL_PER_CLASS, mean=mean, std=std,
                classes=train.classes, fit=fit, val=val)
    if SPLIT.exists() and json.loads(SPLIT.read_text(encoding='utf-8')) != info:
        raise ValueError('已有 split.json 与本次划分或统计量不一致，请先核对并备份。')
    SPLIT.write_text(json.dumps(info), encoding='utf-8')
    return info


def load_info():
    if not SPLIT.exists():
        raise FileNotFoundError('请先运行 python prepare_data.py')
    return json.loads(SPLIT.read_text(encoding='utf-8'))


def to_rgb(images, info=None):
    """CHW 或 NCHW 标准化张量还原为 [0, 1] RGB，便于展示及配对。"""
    info = info or load_info()
    mean = images.new_tensor(info['mean']).view(3, 1, 1)
    std = images.new_tensor(info['std']).view(3, 1, 1)
    return (images * std + mean).clamp(0, 1)


def make_loaders(batch_size=128, num_workers=0, seed=SEED, include_test=False):
    """train 用于分类训练；fit 用于无增强的特征提取；测试集需显式开启。"""
    info = load_info()
    train = CIFAR100(ROOT, train=True)
    fit, val = info['fit'], info['val']
    if (fit, val) != stratified_split(train.targets) or train.classes != info['classes']:
        raise ValueError('记录的样本编号或类别与数据集不一致')

    norm = [transforms.ToTensor(), transforms.Normalize(info['mean'], info['std'])]
    train.transform = transforms.Compose(norm)
    augmented = copy(train)  # 共享底层图像数组，不修改评估视图的 transform
    augmented.transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip(), *norm
    ])
    sets = {'train': Subset(augmented, fit), 'fit': Subset(train, fit),
            'val': Subset(train, val)}
    if include_test:
        sets['test'] = CIFAR100(ROOT, train=False, transform=train.transform)

    # Windows 默认单进程；单进程下随机增强使用主进程 torch RNG。
    return {
        name: DataLoader(dataset, batch_size=batch_size, shuffle=(name == 'train'),
                         num_workers=num_workers, pin_memory=torch.cuda.is_available(),
                         generator=torch.Generator().manual_seed(seed), drop_last=False)
        for name, dataset in sets.items()
    }
