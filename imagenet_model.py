"""官方 ImageNet-1K 预训练 ResNet-18，以及 layer2 边云切分。"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

WEIGHTS = ResNet18_Weights.IMAGENET1K_V1
ARCH = "torchvision-resnet18-imagenet1k-v1"
SPLIT_LAYER = "layer2"
EXPECTED_FEATURE_SHAPE = (128, 28, 28)  # 标准224×224预处理下


class EdgeResNet18(nn.Module):
    """边缘端：ResNet-18 stem、layer1、layer2。"""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.conv1, self.bn1, self.relu, self.maxpool = (
            model.conv1, model.bn1, model.relu, model.maxpool
        )
        self.layer1, self.layer2 = model.layer1, model.layer2

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        x = self.maxpool(self.relu(self.bn1(self.conv1(images))))
        return self.layer2(self.layer1(x))


class CloudResNet18(nn.Module):
    """云端：从layer2输出之后继续完成分类。"""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.layer3, self.layer4 = model.layer3, model.layer4
        self.avgpool, self.fc = model.avgpool, model.fc

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        x = self.layer4(self.layer3(features))
        return self.fc(torch.flatten(self.avgpool(x), 1))


@dataclass
class SplitClassifier:
    full: nn.Module
    edge: EdgeResNet18
    cloud: CloudResNet18
    weights: Any = WEIGHTS

    @property
    def preprocess(self):
        return self.weights.transforms()

    @property
    def categories(self) -> list[str]:
        return list(self.weights.meta["categories"])

    def to(self, device: torch.device | str) -> "SplitClassifier":
        self.full.to(device).eval()
        self.edge.to(device).eval()
        self.cloud.to(device).eval()
        return self


def load_split_classifier(device: torch.device | str = "cpu") -> SplitClassifier:
    """加载 torchvision 官方权重；首次使用时需要联网下载约45 MB权重。"""
    full = resnet18(weights=WEIGHTS).eval()
    split = SplitClassifier(
        full=full,
        edge=EdgeResNet18(full).eval(),
        cloud=CloudResNet18(full).eval(),
    )
    return split.to(device)


@torch.inference_mode()
def check_split_equivalence(split: SplitClassifier, images: torch.Tensor) -> dict[str, Any]:
    """检查完整网络与边端+云端的logits一致，并核验layer2张量形状。"""
    split.full.eval()
    split.edge.eval()
    split.cloud.eval()
    expected = split.full(images)
    features = split.edge(images)
    actual = split.cloud(features)
    shape = tuple(features.shape[1:])
    if shape != EXPECTED_FEATURE_SHAPE:
        raise RuntimeError(
            f"layer2特征尺寸应为{EXPECTED_FEATURE_SHAPE}，实际为{shape}；"
            "请确认使用官方ImageNet ResNet-18和224×224预处理。"
        )
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)
    return {
        "feature_shape": list(features.shape),
        "max_abs_logit_error": float((actual - expected).abs().max().item()),
        "classes": int(expected.shape[1]),
    }
