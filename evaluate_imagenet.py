"""用官方预训练ResNet-18评估ImageNet子集的基线与特征加噪分类效用。

数据目录按torchvision ImageFolder组织：
  data/imagenet/train/<wnid>/*.JPEG
  data/imagenet/val/<wnid>/*.JPEG
类别目录名按官方WordNet ID排序，需覆盖相同的1000类。
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import ImageFolder

from imagenet_model import ARCH, WEIGHTS, check_split_equivalence, load_split_classifier
from imagenet_noise import NOISE_TYPES, add_feature_noise, make_generator

ROOT = Path(__file__).resolve().parent


def imagefolder(path: Path, transform, limit: int | None, seed: int):
    dataset = ImageFolder(path, transform=transform)
    if len(dataset.classes) != 1000:
        raise ValueError(f"{path}: 需要1000个ImageNet synset类别目录，发现{len(dataset.classes)}类")
    if limit is not None and limit < len(dataset):
        # 固定随机、按类别均衡抽样，避免“前N张”几乎都来自少数几个类别。
        by_class: dict[int, list[int]] = {}
        for index, target in enumerate(dataset.targets):
            by_class.setdefault(target, []).append(index)
        rng = random.Random(seed)
        selected: list[int] = []
        base, extra = divmod(limit, len(dataset.classes))
        for class_id in range(len(dataset.classes)):
            candidates = by_class.get(class_id, [])
            quota = min(len(candidates), base + int(class_id < extra))
            selected.extend(rng.sample(candidates, quota))
        if len(selected) < limit:
            selected_set = set(selected)
            remaining = [i for i in range(len(dataset)) if i not in selected_set]
            selected.extend(rng.sample(remaining, min(limit - len(selected), len(remaining))))
        dataset = Subset(dataset, sorted(selected))
    return dataset


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration", type=Path, required=True,
                        help="用于估计layer2特征全局标准差的独立拟合集目录")
    parser.add_argument("--evaluation", type=Path, required=True,
                        help="用于最终分类评价的ImageFolder目录")
    parser.add_argument("--calibration-limit", type=int, default=5000)
    parser.add_argument("--evaluation-limit", type=int, default=10000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--sample-seed", type=int, default=42)
    parser.add_argument("--alphas", type=float, nargs="+", default=[0.05, 0.1, 0.2, 0.4, 0.8])
    parser.add_argument("--seeds", type=int, nargs="+", default=[11, 22, 33])
    parser.add_argument("--out", type=Path, default=ROOT / "artifacts" / "imagenet" / "classification.csv")
    args = parser.parse_args()
    if args.calibration_limit <= 0 or args.evaluation_limit <= 0 or args.batch_size <= 0:
        raise ValueError("样本数和batch-size必须是正整数")

    calibration_root = args.calibration.resolve()
    evaluation_root = args.evaluation.resolve()
    if (calibration_root == evaluation_root
            or calibration_root in evaluation_root.parents
            or evaluation_root in calibration_root.parents):
        raise ValueError("calibration与evaluation必须使用互不重叠的独立数据目录")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    split = load_split_classifier(device)
    preprocess = split.preprocess
    calibration = imagefolder(args.calibration, preprocess, args.calibration_limit, args.sample_seed)
    evaluation = imagefolder(args.evaluation, preprocess, args.evaluation_limit, args.sample_seed + 1)
    cal_classes = calibration.dataset.classes if isinstance(calibration, Subset) else calibration.classes
    eval_classes = evaluation.dataset.classes if isinstance(evaluation, Subset) else evaluation.classes
    if cal_classes != eval_classes:
        raise ValueError("拟合集与评价集的ImageNet synset类别映射不一致")
    calib_loader = DataLoader(calibration, batch_size=args.batch_size, shuffle=False,
                              num_workers=args.workers, pin_memory=device.type == "cuda")
    eval_loader = DataLoader(evaluation, batch_size=args.batch_size, shuffle=False,
                             num_workers=args.workers, pin_memory=device.type == "cuda")

    # 只用独立拟合集估计噪声尺度，避免用最终评价集定标。
    total, sum_x, sum_x2 = 0, 0.0, 0.0
    with torch.inference_mode():
        for images, _ in calib_loader:
            features = split.edge(images.to(device, non_blocking=True))
            total += features.numel()
            sum_x += features.double().sum().item()
            sum_x2 += features.double().square().sum().item()
    feature_std = max((sum_x2 / total - (sum_x / total) ** 2) ** 0.5, 1e-12)

    first_images, _ = next(iter(eval_loader))
    split_check = check_split_equivalence(split, first_images.to(device))
    rows: list[dict] = []
    conditions = [("clean", 0.0, None)]
    conditions.extend((kind, alpha, seed) for kind in NOISE_TYPES
                      for alpha in args.alphas for seed in args.seeds)
    for noise_type, alpha, seed in conditions:
        correct, count = 0, 0
        generator = make_generator(device, seed) if seed is not None else None
        with torch.inference_mode():
            for images, labels in eval_loader:
                images = images.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                features = split.edge(images)
                if seed is not None:
                    features = add_feature_noise(features, noise_type, alpha,
                                                 feature_std, generator=generator)
                logits = split.cloud(features)
                correct += int((logits.argmax(1) == labels).sum().item())
                count += int(labels.numel())
        row = {
            "architecture": ARCH,
            "weights": "IMAGENET1K_V1",
            "noise_type": noise_type,
            "alpha": alpha,
            "seed": seed if seed is not None else "",
            "feature_std": feature_std,
            "accuracy": correct / count,
            "correct": correct,
            "count": count,
            "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        }
        rows.append(row)
        print(f"{noise_type:16s} alpha={alpha:.3f} seed={seed} accuracy={row['accuracy']:.4%}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    metadata = {
        "architecture": ARCH,
        "weights": "IMAGENET1K_V1",
        "weights_url": WEIGHTS.url,
        "preprocessing": "torchvision ResNet18_Weights.IMAGENET1K_V1.transforms()",
        "split_layer": "layer2",
        "feature_shape_per_image": list(split_check["feature_shape"][1:]),
        "split_check": split_check,
        "feature_std_from_calibration": feature_std,
        "calibration_samples": len(calibration),
        "evaluation_samples": len(evaluation),
        "num_classes": 1000,
        "sample_seed": args.sample_seed,
        "test_split_used_for_selection": False,
    }
    metadata_path = args.out.with_suffix(".json")
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"已写入 {args.out}\n实验元数据 {metadata_path}")


if __name__ == "__main__":
    main()
