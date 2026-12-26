"""中间特征加噪：逐元素高斯、逐元素拉普拉斯、通道共享高斯。"""
from __future__ import annotations

import torch

NOISE_TYPES = ("gaussian", "laplace", "channel_gaussian")


def add_feature_noise(
    features: torch.Tensor,
    noise_type: str,
    alpha: float,
    feature_std: float,
    *,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """按sigma=alpha*feature_std加噪；三类扰动的逐元素边际标准差相同。

    channel_gaussian为每个样本、每个通道独立抽一个值，在该通道空间位置共享。
    """
    if alpha < 0:
        raise ValueError("alpha不能为负数")
    if feature_std <= 0:
        raise ValueError("feature_std必须为正数")
    if noise_type not in NOISE_TYPES:
        raise ValueError(f"未知噪声类型 {noise_type!r}; 可选: {NOISE_TYPES}")
    if alpha == 0:
        return features

    sigma = alpha * feature_std
    shape = features.shape
    if noise_type == "channel_gaussian":
        if features.ndim != 4:
            raise ValueError("通道级噪声要求[N,C,H,W]特征")
        noise_shape = (shape[0], shape[1], 1, 1)
    else:
        noise_shape = shape

    if noise_type in ("gaussian", "channel_gaussian"):
        noise = torch.randn(noise_shape, device=features.device,
                            dtype=features.dtype, generator=generator) * sigma
    else:
        # Laplace(0,b)的标准差为sqrt(2)*b，因此b=sigma/sqrt(2)。
        u = torch.rand(noise_shape, device=features.device,
                       dtype=features.dtype, generator=generator) - 0.5
        eps = torch.finfo(features.dtype).eps
        u = u.clamp(min=-0.5 + eps, max=0.5 - eps)
        scale = sigma / (2.0 ** 0.5)
        noise = -scale * torch.sign(u) * torch.log1p(-2.0 * u.abs())
    return features + noise


def make_generator(device: torch.device | str, seed: int) -> torch.Generator:
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    return generator


def estimate_feature_std(edge: torch.nn.Module, loader, device: torch.device | str) -> dict:
    """在独立定标集上估计中间特征的全局标准差，即 sigma = alpha * s 中的 s。

    所有元素作为一个总体计算，不逐通道也不逐样本；用 sum 与 sum_sq 累加，
    避免把整个定标集的特征张量常驻内存。供第五阶段校准与分类效用实验共用，
    保证两者的尺度口径完全一致。
    """
    total, sum_x, sum_x2 = 0, 0.0, 0.0
    with torch.inference_mode():
        for images, _ in loader:
            features = edge(images.to(device, non_blocking=True))
            total += features.numel()
            sum_x += features.double().sum().item()
            sum_x2 += features.double().square().sum().item()
    if total == 0:
        raise ValueError("定标集为空，无法估计特征尺度")
    mean = sum_x / total
    std = max((sum_x2 / total - mean ** 2) ** 0.5, 1e-12)
    return {"feature_std": std, "feature_mean": mean, "feature_elements": total}
