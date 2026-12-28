"""用官方预训练ResNet-18评估Tiny ImageNet-200及中间特征加噪效用。"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from imagenet_model import ARCH, CLOUD_MODES, WEIGHTS, check_split_equivalence, load_split_classifier
from imagenet_noise import NOISE_TYPES, add_feature_noise, estimate_feature_std, make_generator
from tiny_imagenet_data import make_tiny_dataset

ROOT = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration", type=Path, required=True,
                        help="Tiny ImageNet train目录，用于估计layer2特征尺度")
    parser.add_argument("--evaluation", type=Path, required=True,
                        help="Tiny ImageNet val目录，用于独立分类评价")
    parser.add_argument("--calibration-limit", type=int, default=5000)
    parser.add_argument("--evaluation-limit", type=int, default=10000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--sample-seed", type=int, default=42)
    parser.add_argument("--alphas", type=float, nargs="+", default=[0.05, 0.1, 0.2, 0.4, 0.8])
    parser.add_argument("--seeds", type=int, nargs="+", default=[11, 22, 33])
    parser.add_argument("--out", type=Path, default=None,
                        help="输出 CSV；不指定时按云端模式选择默认路径")
    parser.add_argument("--cloud", choices=CLOUD_MODES, default="finetuned",
                        help="云端模式：finetuned=方案二微调云端，frozen=官方冻结云端（复跑主实验）")
    args = parser.parse_args()
    if args.calibration_limit <= 0 or args.evaluation_limit <= 0 or args.batch_size <= 0:
        raise ValueError("样本数和batch-size必须是正整数")
    if args.out is None:
        args.out = (ROOT / "artifacts" / "imagenet" /
                    ("cloud_finetune_pilot/classification_finetuned.csv" if args.cloud == "finetuned"
                     else "classification.csv"))
    calibration_root, evaluation_root = args.calibration.resolve(), args.evaluation.resolve()
    if calibration_root == evaluation_root or calibration_root in evaluation_root.parents or evaluation_root in calibration_root.parents:
        raise ValueError("calibration与evaluation必须使用不重叠的Tiny ImageNet train/val目录")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    split = load_split_classifier(device, cloud_mode=args.cloud)
    calibration = make_tiny_dataset(args.calibration, split.preprocess, split.categories,
                                    args.calibration_limit, args.sample_seed)
    evaluation = make_tiny_dataset(args.evaluation, split.preprocess, split.categories,
                                   args.evaluation_limit, args.sample_seed + 1)
    cal_base = calibration.dataset if hasattr(calibration, "dataset") else calibration
    eval_base = evaluation.dataset if hasattr(evaluation, "dataset") else evaluation
    if cal_base.class_ids != eval_base.class_ids:
        raise ValueError("拟合集与评价集的Tiny ImageNet类别及ImageNet-1K标签映射不一致")
    calib_loader = DataLoader(calibration, batch_size=args.batch_size, shuffle=False,
                              num_workers=args.workers, pin_memory=device.type == "cuda")
    eval_loader = DataLoader(evaluation, batch_size=args.batch_size, shuffle=False,
                             num_workers=args.workers, pin_memory=device.type == "cuda")

    feature_std = estimate_feature_std(split.edge, calib_loader, device)["feature_std"]

    first_images, _ = next(iter(eval_loader))
    split_check = check_split_equivalence(split, first_images.to(device))
    conditions = [("clean", 0.0, None)]
    conditions.extend((kind, alpha, seed) for kind in NOISE_TYPES
                      for alpha in args.alphas for seed in args.seeds)
    rows: list[dict] = []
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
            "cloud_mode": split.cloud_mode,
            "dataset": "Tiny ImageNet-200",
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
        "dataset": "Tiny ImageNet-200",
        "num_dataset_classes": 200,
        "classifier_output_classes": 1000,
        "cloud_mode": split.cloud_mode,
        "cloud_checkpoint": split.cloud_checkpoint,
        "cloud_output_scope": ("Tiny 200 候选列有效，其余 800 列为屏蔽值" if split.cloud_mode == "finetuned"
                               else "官方 1000 类冻结云端"),
        "wnid_to_imagenet1k": {wnid: index for wnid, index in zip(cal_base.wnids, cal_base.class_ids)},
        "preprocessing": "torchvision ResNet18_Weights.IMAGENET1K_V1.transforms()",
        "split_layer": "layer2",
        "feature_shape_per_image": list(split_check["feature_shape"][1:]),
        "split_check": split_check,
        "feature_std_from_calibration": feature_std,
        "calibration_samples": len(calibration),
        "evaluation_samples": len(evaluation),
        "sample_seed": args.sample_seed,
        "test_split_used_for_selection": False,
    }
    metadata_path = args.out.with_suffix(".json")
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"已写入 {args.out}\n实验元数据 {metadata_path}")


if __name__ == "__main__":
    main()
