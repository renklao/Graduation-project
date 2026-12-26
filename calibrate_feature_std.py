"""第五阶段：提取Tiny训练子集layer2特征并计算全局标准差，固定噪声尺度与配置。

sigma = alpha * s 中的 s 只由独立训练子集估计，验证集不参与定标。
产物同时列出各 alpha 档位对应的 sigma，供分类效用实验、重构实验与交互页面共用。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torchvision
from torch.utils.data import DataLoader

from imagenet_model import ARCH, WEIGHTS, check_split_equivalence, load_split_classifier
from imagenet_noise import NOISE_TYPES, estimate_feature_std
from tiny_imagenet_data import make_tiny_dataset

ROOT = Path(__file__).resolve().parent
ALPHAS = (0.0, 0.05, 0.10, 0.20, 0.40, 0.80)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration", type=Path,
                        default=ROOT / "data" / "imagenet" / "tiny-imagenet-200" / "train",
                        help="Tiny ImageNet train目录，只用它估计layer2特征尺度")
    parser.add_argument("--calibration-limit", type=int, default=5000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--sample-seed", type=int, default=42)
    parser.add_argument("--out", type=Path,
                        default=ROOT / "artifacts" / "imagenet" / "feature_std.json")
    args = parser.parse_args()
    if args.calibration_limit <= 0 or args.batch_size <= 0:
        raise ValueError("样本数和batch-size必须是正整数")

    calibration_root = args.calibration.resolve()
    if calibration_root.name.lower() != "train":
        raise ValueError("第五阶段只能用 train 目录定标，验证集不参与定标")
    if (calibration_root / "val_annotations.txt").is_file():
        raise ValueError("检测到验证集标注文件，拒绝用验证集定标")
    dataset_root = calibration_root.parent
    if not (dataset_root / "wnids.txt").is_file() or not (dataset_root / "words.txt").is_file():
        raise FileNotFoundError(f"缺少Tiny ImageNet元数据：{dataset_root}/wnids.txt 与 words.txt")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    split = load_split_classifier(device)
    calibration = make_tiny_dataset(calibration_root, split.preprocess, split.categories,
                                    args.calibration_limit, args.sample_seed)
    loader = DataLoader(calibration, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.workers, pin_memory=device.type == "cuda")
    stats = estimate_feature_std(split.edge, loader, device)
    s = stats["feature_std"]

    first_images, _ = next(iter(loader))
    split_check = check_split_equivalence(split, first_images.to(device))
    base = calibration.dataset if hasattr(calibration, "dataset") else calibration

    metadata = {
        "stage": 5,
        "description": "提取训练子集layer2特征并计算全局标准差，固定噪声尺度与配置",
        "architecture": ARCH,
        "weights": "IMAGENET1K_V1",
        "weights_url": WEIGHTS.url,
        "dataset": "Tiny ImageNet-200",
        "torch_version": torch.__version__,
        "torchvision_version": torchvision.__version__,
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "calibration_split": "train",
        "calibration_samples": len(calibration),
        "sample_seed": args.sample_seed,
        "sampling": "make_tiny_dataset 按ImageNet-1K类别编号均衡抽样",
        "num_dataset_classes": 200,
        "classifier_output_classes": 1000,
        "wnid_to_imagenet1k": {w: i for w, i in zip(base.wnids, base.class_ids)},
        "preprocessing": "torchvision ResNet18_Weights.IMAGENET1K_V1.transforms()",
        "split_layer": "layer2",
        "feature_shape_per_image": list(split_check["feature_shape"][1:]),
        "split_check": split_check,
        "feature_elements": stats["feature_elements"],
        "feature_mean": stats["feature_mean"],
        "feature_std_from_calibration": s,
        "sigma_rule": "sigma = alpha * s; 拉普拉斯尺度 = sigma / sqrt(2)",
        "noise_types": list(NOISE_TYPES),
        "alphas": list(ALPHAS),
        "sigma_at_alpha": {f"{a:.2f}": a * s for a in ALPHAS},
        "test_split_used_for_selection": False,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"训练子集样本 {len(calibration)}，特征元素 {stats['feature_elements']:,}")
    print(f"全局标准差 s = {s:.6f}，均值 = {stats['feature_mean']:.6f}")
    for a in ALPHAS:
        print(f"  alpha={a:.2f} -> sigma={a * s:.6f}")
    print(f"已写入 {args.out}")


if __name__ == "__main__":
    main()
