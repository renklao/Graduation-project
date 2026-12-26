"""训练/评价基于layer2特征的图像重构器（不训练分类器）。"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from tiny_imagenet_data import make_tiny_dataset
from imagenet_model import load_split_classifier
from imagenet_noise import NOISE_TYPES, add_feature_noise, make_generator

ROOT = Path(__file__).resolve().parent
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


class FeatureDecoder(nn.Module):
    """轻量卷积解码器：layer2的[N,128,28,28]映射回[N,3,224,224]。"""

    def __init__(self):
        super().__init__()
        self.block28 = nn.Sequential(nn.Conv2d(128, 96, 3, padding=1), nn.ReLU(inplace=True),
                                     nn.Conv2d(96, 96, 3, padding=1), nn.ReLU(inplace=True))
        self.block56 = nn.Sequential(nn.Conv2d(96, 64, 3, padding=1), nn.ReLU(inplace=True))
        self.block112 = nn.Sequential(nn.Conv2d(64, 32, 3, padding=1), nn.ReLU(inplace=True))
        self.block224 = nn.Sequential(nn.Conv2d(32, 16, 3, padding=1), nn.ReLU(inplace=True),
                                      nn.Conv2d(16, 3, 3, padding=1), nn.Sigmoid())

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        x = self.block28(features)
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        x = self.block56(x)
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        x = self.block112(x)
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        return self.block224(x)


def to_rgb(normalized: torch.Tensor) -> torch.Tensor:
    mean = normalized.new_tensor(MEAN)[None, :, None, None]
    std = normalized.new_tensor(STD)[None, :, None, None]
    return (normalized * std + mean).clamp(0, 1)


def batch_ssim(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """固定11×11窗口的逐样本SSIM，输入范围[0,1]。"""
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    mu_x = F.avg_pool2d(x, 11, stride=1, padding=5)
    mu_y = F.avg_pool2d(y, 11, stride=1, padding=5)
    var_x = F.avg_pool2d(x * x, 11, 1, 5) - mu_x.square()
    var_y = F.avg_pool2d(y * y, 11, 1, 5) - mu_y.square()
    cov = F.avg_pool2d(x * y, 11, 1, 5) - mu_x * mu_y
    score = ((2 * mu_x * mu_y + c1) * (2 * cov + c2)) / (
        (mu_x.square() + mu_y.square() + c1) * (var_x + var_y + c2)
    ).clamp_min(1e-12)
    return score.flatten(1).mean(1)


def make_loader(path: Path, transform, categories: list[str], limit: int, seed: int,
                batch_size: int, workers: int, shuffle: bool):
    dataset = make_tiny_dataset(path, transform, categories, limit, seed)
    loader_generator = torch.Generator().manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=workers,
                      pin_memory=torch.cuda.is_available(), drop_last=False,
                      generator=loader_generator)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("train", "evaluate"))
    parser.add_argument("--data", type=Path, required=True, help="train或val的ImageFolder目录")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--noise", choices=("clean", *NOISE_TYPES), default="clean")
    parser.add_argument("--alpha", type=float, default=0.0)
    parser.add_argument("--feature-std", type=float, required=True,
                        help="仅从独立拟合集估计的layer2全局标准差")
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--limit", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--out", type=Path, default=ROOT / "artifacts" / "imagenet" / "reconstruction")
    args = parser.parse_args()
    if args.feature_std <= 0 or args.alpha < 0 or args.limit <= 0 or args.batch_size <= 0:
        raise ValueError("feature-std和样本/批量数量必须为正；alpha不能为负")
    if args.noise == "clean" and args.alpha != 0:
        raise ValueError("clean条件下alpha必须为0")
    if args.noise != "clean" and args.alpha == 0:
        raise ValueError("有噪条件下alpha必须大于0")

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    split = load_split_classifier(device)
    loader = make_loader(args.data, split.preprocess, split.categories, args.limit, args.seed,
                         args.batch_size, args.workers, args.mode == "train")
    decoder = FeatureDecoder().to(device)
    checkpoint_meta = {
        "noise": args.noise, "alpha": args.alpha, "feature_std": args.feature_std,
        "seed": args.seed, "decoder": "FeatureDecoder-v1", "split": "layer2",
        "weights": "IMAGENET1K_V1", "preprocess": "official weights.transforms()",
    }

    if args.mode == "train":
        optimizer = torch.optim.Adam(decoder.parameters(), lr=args.lr)
        generator = make_generator(device, args.seed)
        decoder.train()
        for epoch in range(args.epochs):
            total_loss, count = 0.0, 0
            for images, _ in loader:
                images = images.to(device, non_blocking=True)
                target = to_rgb(images)
                # 训练时解码器需要梯度，边端特征只能用 no_grad 而非 inference_mode。
                with torch.no_grad():
                    features = split.edge(images)
                if args.noise != "clean":
                    features = add_feature_noise(features, args.noise, args.alpha,
                                                 args.feature_std, generator=generator)
                prediction = decoder(features)
                loss = F.l1_loss(prediction, target)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                total_loss += float(loss.detach()) * len(images)
                count += len(images)
            print(f"epoch {epoch + 1}/{args.epochs}  L1={total_loss / count:.6f}")
        args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"model": decoder.cpu().state_dict(), "config": checkpoint_meta}, args.checkpoint)
        print(f"已保存重构器：{args.checkpoint}")
        return

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if checkpoint.get("config", {}).get("decoder") != "FeatureDecoder-v1":
        raise ValueError("重构器权重格式或版本不匹配")
    decoder.load_state_dict(checkpoint["model"])
    decoder.eval()
    generator = make_generator(device, args.seed + 100000)
    total_ssim, total_psnr, count = 0.0, 0.0, 0
    sample_rows = []
    with torch.inference_mode():
        for images, _ in loader:
            images = images.to(device, non_blocking=True)
            target = to_rgb(images)
            features = split.edge(images)
            if args.noise != "clean":
                features = add_feature_noise(features, args.noise, args.alpha,
                                             args.feature_std, generator=generator)
            reconstruction = decoder(features)
            ssim = batch_ssim(target, reconstruction)
            mse = (target - reconstruction).square().flatten(1).mean(1).clamp_min(1e-12)
            psnr = -10 * torch.log10(mse)
            total_ssim += float(ssim.sum())
            total_psnr += float(psnr.sum())
            count += len(images)
            for i in range(min(len(images), 4 - len(sample_rows))):
                sample_rows.append((target[i].cpu(), reconstruction[i].cpu()))
    args.out.mkdir(parents=True, exist_ok=True)
    metrics = {**checkpoint["config"], "evaluation_noise": args.noise,
               "evaluation_alpha": args.alpha, "evaluation_seed": args.seed + 100000,
               "samples": count, "mean_ssim": total_ssim / count,
               "mean_psnr_db": total_psnr / count}
    tag = f"{args.noise}_a{args.alpha:.3f}_s{args.seed}"
    metric_path = args.out / f"{args.checkpoint.stem}_eval_{tag}.json"
    metric_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    for i, (target, reconstruction) in enumerate(sample_rows):
        pair = torch.cat((target, reconstruction), dim=2).permute(1, 2, 0).numpy()
        Image.fromarray((pair * 255).round().clip(0, 255).astype("uint8")).save(
            args.out / f"{args.checkpoint.stem}_eval_{tag}_sample_{i + 1}.png")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()



