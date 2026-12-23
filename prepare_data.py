"""准备数据并验收前两阶段。不训练分类器、不使用测试集调参。"""
import json
from pathlib import Path
import sys

import numpy as np
import PIL
from PIL import Image, ImageDraw
import torch
import torchvision

from cifar_data import SEED, make_loaders, prepare, to_rgb

OUT = Path(__file__).resolve().parent / 'artifacts'


def preview(dataset, classes):
    canvas = Image.new('RGB', (4 * 144, 4 * 137), 'white')
    draw = ImageDraw.Draw(canvas)
    for i in range(16):
        idx = dataset.indices[i]
        img = Image.fromarray(dataset.dataset.data[idx])
        label = dataset.dataset.targets[idx]
        x, y = i % 4 * 144, i // 4 * 137
        canvas.paste(img.resize((112, 112), Image.Resampling.NEAREST), (x + 16, y))
        draw.text((x + 72, y + 121), classes[label], fill='#152235', anchor='mm', font_size=14)
    canvas.save(OUT / 'fit_samples.png')


def main():
    torch.manual_seed(SEED)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA 不可用，请确认使用 conda 的 bishe 环境及 NVIDIA 驱动。')
    versions = dict(python=sys.version.split()[0], torch=torch.__version__,
                    torchvision=torchvision.__version__, numpy=np.__version__,
                    pillow=PIL.__version__, cuda=torch.version.cuda,
                    gpu=torch.cuda.get_device_name(0))
    print(versions, flush=True)
    info = prepare()
    loaders = make_loaders(include_test=True)
    fit = loaders['fit'].dataset
    val = loaders['val'].dataset
    test = loaders['test'].dataset
    assert set(fit.indices).isdisjoint(val.indices)
    assert sorted(fit.indices + val.indices) == list(range(50000))
    assert test.classes == info['classes'] and len(test.classes) == 100
    assert fit.dataset.data.shape == (50000, 32, 32, 3)
    assert test.data.shape == (10000, 32, 32, 3)
    targets = np.asarray(fit.dataset.targets)
    for labels, expected in [(targets[fit.indices], 450), (targets[val.indices], 50),
                             (test.targets, 100)]:
        assert np.array_equal(np.bincount(labels), np.full(100, expected))

    sizes = {}
    for name, loader in loaders.items():
        images, labels = next(iter(loader))
        sizes[name] = len(loader.dataset)
        assert images.shape == (128, 3, 32, 32) and images.dtype == torch.float32
        assert labels.shape == (128,) and labels.dtype == torch.long
        assert torch.isfinite(images).all() and 0 <= labels.min() <= labels.max() < 100
        if name == 'fit':
            rgb = to_rgb(images, info).mul(255).round().byte().permute(0, 2, 3, 1)
            assert np.array_equal(rgb.numpy(), fit.dataset.data[fit.indices[:128]])
            assert np.array_equal(labels.numpy(), targets[fit.indices[:128]])
        if name == 'train':
            # 只验证卷积前向和反向传播，不进行参数更新。
            conv = torch.nn.Conv2d(3, 8, 3, padding=1).cuda()
            loss = conv(images.cuda()).square().mean()
            loss.backward()
            assert torch.isfinite(loss) and torch.isfinite(conv.weight.grad).all()
            assert conv.weight.grad.abs().sum() > 0
        print(name, sizes[name], tuple(images.shape), tuple(labels.shape), flush=True)

    OUT.mkdir(exist_ok=True)

    # 预览使用拟合集原始像素，不使用测试集。
    preview(fit, info['classes'])
    report = dict(environment=versions, split_seed=SEED, sizes=sizes,
                  mean=info['mean'], std=info['std'], batch_shape=[128, 3, 32, 32],
                  gpu_forward_backward='passed', split_and_rgb_checks='passed')
    (OUT / 'check.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print('OK:', OUT / 'check.json')


if __name__ == '__main__':
    main()
