"""官方 ImageNet-1K 预训练 ResNet-18，以及 layer2 边云切分。

支持两种云端：
- frozen：官方 1000 类冻结云端（主实验原始设定）。
- finetuned：方案二 clean 微调云端（fc=200，输出散射回 1000 类编号空间）。
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

WEIGHTS = ResNet18_Weights.IMAGENET1K_V1
ARCH = "torchvision-resnet18-imagenet1k-v1"
SPLIT_LAYER = "layer2"
EXPECTED_FEATURE_SHAPE = (128, 28, 28)  # 标准224×224预处理下
FINETUNED_CLOUD_CHECKPOINT = (Path(__file__).resolve().parent / "artifacts" / "imagenet"
                             / "cloud_finetune_pilot" / "cloud_pilot.pt")
CLOUD_MASK_VALUE = -1e4  # 非候选列的屏蔽值，远低于正常 logits
CLOUD_MODES = ("frozen", "finetuned")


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


class FineTunedCloud(nn.Module):
    """方案二微调云端：fc 为 Tiny 200 类，输出散射回 ImageNet-1K 的 1000 维编号空间。

    其余 800 列填 CLOUD_MASK_VALUE，因此 argmax 必落在 200 个候选列内。
    这样现有 1000 类标签口径、类别名索引、候选列筛选逻辑无需改动即可复用。
    """

    def __init__(self, core: CloudResNet18, candidate_ids: list[int]):
        super().__init__()
        self.core = core
        self.register_buffer("candidate_ids", torch.tensor(candidate_ids, dtype=torch.long),
                             persistent=False)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        logits = self.core(features)
        if logits.shape[1] != 200:
            raise RuntimeError(f"微调云端应有200类输出，实际 {logits.shape[1]}")
        out = logits.new_full((logits.shape[0], 1000), CLOUD_MASK_VALUE)
        out[:, self.candidate_ids] = logits
        return out


def load_finetuned_cloud(full: nn.Module, checkpoint: Path = FINETUNED_CLOUD_CHECKPOINT,
                         device: torch.device | str = "cpu") -> tuple[FineTunedCloud, list[int]]:
    """从 cloud_pilot.pt 载入微调云端，返回 (模块, 升序候选编号)。"""
    if not checkpoint.is_file():
        raise FileNotFoundError(f"缺少微调云端权重：{checkpoint}；请先运行 pilot_finetune_cloud.py")
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    ids = [int(i) for i in payload["candidate_ids"]]
    if (len(ids) != 200 or sorted(ids) != ids or len(set(ids)) != 200
            or any(not 0 <= i < 1000 for i in ids)):
        raise ValueError("权重中的候选编号必须是200个升序且互不相同的ImageNet-1K编号")
    core = copy.deepcopy(CloudResNet18(full))
    core.fc = nn.Linear(core.fc.in_features, 200)
    core.load_state_dict(payload["cloud_state_dict"])
    cloud = FineTunedCloud(core, ids).to(device).eval()
    return cloud, ids


@dataclass
class SplitClassifier:
    full: nn.Module
    edge: EdgeResNet18
    cloud: nn.Module
    weights: Any = WEIGHTS
    cloud_mode: str = "frozen"
    cloud_checkpoint: str | None = None
    candidate_ids: list[int] | None = None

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


def load_split_classifier(device: torch.device | str = "cpu",
                          cloud_mode: str = "frozen") -> SplitClassifier:
    """加载 torchvision 官方权重；首次使用时需要联网下载约45 MB权重。

    cloud_mode='finetuned' 时把云端替换为方案二 clean 微调权重，边端完全不变。
    """
    if cloud_mode not in CLOUD_MODES:
        raise ValueError(f"未知云端模式 {cloud_mode!r}; 可选: {CLOUD_MODES}")
    full = resnet18(weights=WEIGHTS).eval()
    if cloud_mode == "frozen":
        cloud: nn.Module = CloudResNet18(full).eval()
        ids = None
    else:
        cloud, ids = load_finetuned_cloud(full, device=device)
    split = SplitClassifier(
        full=full,
        edge=EdgeResNet18(full).eval(),
        cloud=cloud,
        cloud_mode=cloud_mode,
        cloud_checkpoint=str(FINETUNED_CLOUD_CHECKPOINT) if ids is not None else None,
        candidate_ids=ids,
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
    finetuned = split.cloud_mode == "finetuned"
    if finetuned:
        # 微调云端不再与完整冻结模型等价；只核验输出维度与类别口径一致。
        if tuple(actual.shape) != tuple(expected.shape):
            raise RuntimeError(f"微调云端输出维度 {tuple(actual.shape)} 与完整模型 {tuple(expected.shape)} 不符")
        max_error = None
    else:
        torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)
        max_error = float((actual - expected).abs().max().item())
    return {
        "feature_shape": list(features.shape),
        "max_abs_logit_error": max_error,
        "classes": int(expected.shape[1]),
        "cloud_mode": split.cloud_mode,
        "logits_equivalence_checked": not finetuned,
    }
