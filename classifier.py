"""CIFAR-100 专用 ResNet-18，保留适于32×32输入的空间分辨率。"""
import hashlib
from pathlib import Path

import torch
from torch import nn
from torchvision.models import resnet18

from cifar_data import SPLIT

ARCH = 'cifar_resnet18_3x3_no_maxpool_v1'
RUN = Path(__file__).resolve().parent / 'artifacts' / 'resnet18_cifar'


def split_digest():
    return hashlib.sha256(SPLIT.read_bytes()).hexdigest()


def build_classifier():
    model = resnet18(weights=None, num_classes=100, zero_init_residual=True)
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    nn.init.kaiming_normal_(model.conv1.weight, mode='fan_out', nonlinearity='relu')
    model.maxpool = nn.Identity()
    return model


def load_classifier(path=RUN / 'best.pt', device='cpu'):
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    if checkpoint['config'].get('arch') != ARCH:
        raise ValueError('该权重不是当前 CIFAR 专用 ResNet-18 架构')
    if checkpoint['config']['split_sha256'] != split_digest():
        raise ValueError('权重所用的样本划分与当前 split.json 不一致')
    model = build_classifier()
    model.load_state_dict(checkpoint['model'])
    return model.to(device).eval()


@torch.no_grad()
def check_shapes(model, images):
    """只检查完整分类器的接口，暂不切分模型。"""
    shapes = []
    hook = model.layer2.register_forward_hook(lambda m, a, y: shapes.append(tuple(y.shape)))
    try:
        logits = model.eval()(images)
    finally:
        hook.remove()
    if shapes != [(len(images), 128, 16, 16)] or logits.shape != (len(images), 100):
        raise ValueError(f'Unexpected shapes: {shapes}, {logits.shape}')
    if not torch.isfinite(logits).all():
        raise ValueError('分类输出存在非有限数值')






