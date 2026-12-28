"""方案二小规模验证：冻结边端，仅用无噪特征微调云端（layer3/layer4/fc->200类）。

用途：在投入完整重测前，先确认云端微调的分类收益，并观察微调后噪声效用曲线形状。
不改动主实验任何代码或产物；输出独立放在 artifacts/imagenet/cloud_finetune_pilot/。

关键约束：
- 边端权重与 BN 统计量前后必须完全一致（脚本用 state_dict 哈希实测核验）。
- 云端 BN running stats 默认冻结，只训练 affine gamma/beta；可用 --bn-mode 切换。
- 训练标签为 Tiny 本地 0-199 编号，需从 ImageNet-1K 编号重映射。
- 噪声尺度 s 直接复用第五阶段 feature_std.json（边端不变，分布不变）。
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from imagenet_model import ARCH, WEIGHTS, load_split_classifier
from imagenet_noise import add_feature_noise, make_generator
from tiny_imagenet_data import make_tiny_dataset, tiny_candidate_ids

ROOT = Path(__file__).resolve().parent
DEFAULT_OUT = ROOT / "artifacts" / "imagenet" / "cloud_finetune_pilot"
FEATURE_STD_JSON = ROOT / "artifacts" / "imagenet" / "feature_std.json"


class LocalTargets(Dataset):
    """把 ImageNet-1K 编号标签重映射为 Tiny 本地 0-199 编号。"""

    def __init__(self, dataset: Dataset, id_to_local: dict[int, int]):
        self.dataset = dataset
        self.id_to_local = id_to_local

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int):
        image, target = self.dataset[index]
        return image, self.id_to_local[int(target)]


def state_hash(module: nn.Module) -> str:
    """对 state_dict（含 BN running_mean/var/num_batches_tracked）做字节级哈希。"""
    digest = hashlib.sha256()
    for name, tensor in sorted(module.state_dict().items()):
        digest.update(name.encode("utf-8"))
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def base_dataset(dataset: Dataset):
    return dataset.dataset if hasattr(dataset, "dataset") else dataset


def build_cloud(split, candidate_ids: list[int], device: torch.device) -> nn.Module:
    """复制云端结构，把 fc 换成 200 类，并用官方 fc 的对应 200 列做初始化。"""
    cloud = copy.deepcopy(split.cloud)
    old_fc = split.cloud.fc
    cloud.fc = nn.Linear(old_fc.in_features, len(candidate_ids))
    index = torch.tensor(candidate_ids, dtype=torch.long)
    with torch.no_grad():
        cloud.fc.weight.copy_(old_fc.weight[index])
        cloud.fc.bias.copy_(old_fc.bias[index])
    return cloud.to(device)


def set_bn_mode(cloud: nn.Module, mode: str) -> None:
    if mode == "frozen_stats":
        for module in cloud.modules():
            if isinstance(module, nn.modules.batchnorm._BatchNorm):
                module.eval()


def feature_std_from_calibration() -> float:
    data = json.loads(FEATURE_STD_JSON.read_text(encoding="utf-8"))
    std = float(data["feature_std_from_calibration"])
    if std <= 0:
        raise ValueError("第五阶段定标尺度无效")
    return std


def train_one_epoch(split, cloud, optimizer, loader, device, bn_mode: str) -> dict:
    cloud.train()
    set_bn_mode(cloud, bn_mode)
    loss_sum, correct, count = 0.0, 0, 0
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        # 不能用 inference_mode：其输出张量无法参与后续需要梯度的计算图。
        with torch.no_grad():
            features = split.edge(images)
        logits = cloud(features)
        loss = F.cross_entropy(logits, labels)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        loss_sum += float(loss.item()) * labels.numel()
        correct += int((logits.argmax(1) == labels).sum().item())
        count += int(labels.numel())
    return {"loss": loss_sum / count, "accuracy": correct / count, "count": count}


@torch.no_grad()
def evaluate(split, cloud, loader, device, candidate_tensor, feature_std: float,
            noise_type: str | None = None, alpha: float = 0.0, seed: int = 11) -> dict:
    cloud.eval()
    generator = make_generator(device, seed) if noise_type is not None else None
    correct, count = 0, 0
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        features = split.edge(images)
        if noise_type is not None:
            features = add_feature_noise(features, noise_type, alpha, feature_std,
                                        generator=generator)
        logits = cloud(features)
        if logits.shape[1] == 1000:  # 冻结云端：只看 Tiny 200 个候选列
            logits = logits[:, candidate_tensor]
        correct += int((logits.argmax(1) == labels).sum().item())
        count += int(labels.numel())
    return {"accuracy": correct / count, "correct": correct, "count": count}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=ROOT / "data/imagenet/tiny-imagenet-200/train")
    parser.add_argument("--evaluation", type=Path, default=ROOT / "data/imagenet/tiny-imagenet-200/val")
    parser.add_argument("--train-limit", type=int, default=10000, help="微调训练集（按200类均衡抽样）")
    parser.add_argument("--eval-limit", type=int, default=2000, help="评价集（按200类均衡抽样）")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--lr-backbone", type=float, default=1e-4)
    parser.add_argument("--lr-fc", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bn-mode", choices=("frozen_stats", "update_stats"), default="frozen_stats")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    if min(args.train_limit, args.eval_limit, args.epochs, args.batch_size) <= 0:
        raise ValueError("样本数、epoch、batch-size 必须为正整数")

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    split = load_split_classifier(device)
    split.edge.eval().requires_grad_(False)
    edge_hash_before = state_hash(split.edge)
    feature_std = feature_std_from_calibration()

    train_root, eval_root = args.train.resolve(), args.evaluation.resolve()
    if train_root == eval_root or train_root in eval_root.parents or eval_root in train_root.parents:
        raise ValueError("微调训练集与评价集必须使用不重叠的 train/val 目录")

    train_raw = make_tiny_dataset(train_root, split.preprocess, split.categories,
                                  args.train_limit, args.seed)
    eval_raw = make_tiny_dataset(eval_root, split.preprocess, split.categories,
                                 args.eval_limit, args.seed + 1)
    train_base, eval_base = base_dataset(train_raw), base_dataset(eval_raw)
    if train_base.class_ids != eval_base.class_ids:
        raise ValueError("训练集与评价集的类别及 ImageNet-1K 映射不一致")
    mapping = train_base.wnid_to_imagenet1k
    candidate_ids = tiny_candidate_ids(mapping)
    if sorted(candidate_ids) != candidate_ids:
        raise ValueError("候选集必须升序，否则本地标签编号与列序不一致")
    id_to_local = {imagenet_id: local for local, imagenet_id in enumerate(candidate_ids)}
    candidate_tensor = torch.tensor(candidate_ids, dtype=torch.long, device=device)

    train_set = LocalTargets(train_raw, id_to_local)
    eval_set = LocalTargets(eval_raw, id_to_local)
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.workers, pin_memory=device.type == "cuda")
    eval_loader = DataLoader(eval_set, batch_size=args.batch_size, shuffle=False,
                             num_workers=args.workers, pin_memory=device.type == "cuda")

    cloud_ft = build_cloud(split, candidate_ids, device)
    backbone = [p for name, p in cloud_ft.named_parameters() if not name.startswith("fc.")]
    optimizer = torch.optim.Adam([
        {"params": backbone, "lr": args.lr_backbone},
        {"params": cloud_ft.fc.parameters(), "lr": args.lr_fc},
    ])

    # 微调前：冻结云端在 200 类限定口径下的基线
    conditions = [("clean", None, 0.0, 11)]
    for noise in ("gaussian", "laplace", "channel_gaussian"):
        for alpha in (0.4, 0.8):
            conditions.append((f"{noise}_a{alpha:.2f}", noise, alpha, 11))
    rows: list[dict] = []

    def record(model_tag: str, tag: str, noise_type: str | None, alpha: float, seed: int, result: dict):
        rows.append({
            "model": model_tag, "condition": tag,
            "noise_type": noise_type or "clean", "alpha": alpha, "seed": seed,
            "feature_std": feature_std, "accuracy": result["accuracy"],
            "correct": result["correct"], "count": result["count"],
        })
        print(f"{model_tag:10s} {tag:28s} acc={result['accuracy']:.4%}", flush=True)

    print("=== 微调前（冻结云端，200类限定口径） ===", flush=True)
    for tag, noise, alpha, seed in conditions:
        r = evaluate(split, split.cloud, eval_loader, device, candidate_tensor, feature_std,
                     noise, alpha, seed)
        record("frozen", tag, noise, alpha, seed, r)

    print("=== 开始 clean 微调 ===", flush=True)
    started = time.perf_counter()
    curve = []
    for epoch in range(1, args.epochs + 1):
        stats = train_one_epoch(split, cloud_ft, optimizer, train_loader, device, args.bn_mode)
        val = evaluate(split, cloud_ft, eval_loader, device, candidate_tensor, feature_std)
        curve.append({"epoch": epoch, **stats, "val_accuracy": val["accuracy"]})
        print(f"epoch {epoch}/{args.epochs} train_loss={stats['loss']:.4f} "
              f"train_acc={stats['accuracy']:.4%} val_acc={val['accuracy']:.4%}", flush=True)
    train_seconds = time.perf_counter() - started

    print("=== 微调后（云端 200 类） ===", flush=True)
    for tag, noise, alpha, seed in conditions:
        r = evaluate(split, cloud_ft, eval_loader, device, candidate_tensor, feature_std,
                     noise, alpha, seed)
        record("finetuned", tag, noise, alpha, seed, r)

    edge_hash_after = state_hash(split.edge)
    if edge_hash_after != edge_hash_before:
        raise RuntimeError("边端权重或 BN 统计量发生变化，方案二前提被破坏")

    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "pilot_results.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    torch.save({
        "cloud_state_dict": cloud_ft.state_dict(),
        "candidate_ids": candidate_ids,
        "bn_mode": args.bn_mode,
        "architecture": ARCH,
    }, args.out / "cloud_pilot.pt")
    metadata = {
        "stage": "方案二小规模验证（clean 微调）",
        "architecture": ARCH, "weights": "IMAGENET1K_V1", "weights_url": WEIGHTS.url,
        "torch_version": torch.__version__, "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "split_layer": "layer2", "edge": "冻结（eval + requires_grad_(False) + no_grad 提取）",
        "edge_state_hash_before": edge_hash_before, "edge_state_hash_after": edge_hash_after,
        "edge_unchanged": True,
        "cloud_bn_mode": args.bn_mode,
        "cloud_fc_init": "官方 fc 权重/偏置的 200 个候选列",
        "classifier_output_classes_after_finetune": 200,
        "label_mapping": "tiny_candidate_ids 升序编号 -> 本地 0-199",
        "candidate_ids": candidate_ids,
        "feature_std_from_calibration": feature_std,
        "noise_scale_source": str(FEATURE_STD_JSON.relative_to(ROOT)),
        "train_split": str(train_root), "train_samples": len(train_set),
        "eval_split": str(eval_root), "eval_samples": len(eval_set),
        "sample_seed": args.seed, "torch_seed": args.seed,
        "epochs": args.epochs, "batch_size": args.batch_size,
        "lr_backbone": args.lr_backbone, "lr_fc": args.lr_fc,
        "noise_seed_for_evaluation": 11,
        "training_curve": curve, "train_seconds": train_seconds,
        "test_split_used_for_training": False,
        "note": "验证集仅用于评价；微调只用 train 的干净特征；本结果不可与主实验 1000 类口径直接比较",
    }
    (args.out / "pilot_results.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")

    def acc(model, condition):
        return next(r["accuracy"] for r in rows if r["model"] == model and r["condition"] == condition)

    print(f"=== 汇总（同一 {len(eval_set)} 张 val 子集，200 类限定口径） ===", flush=True)
    print(f"clean: frozen {acc('frozen','clean'):.4%} -> finetuned {acc('finetuned','clean'):.4%} "
          f"({(acc('finetuned','clean')-acc('frozen','clean'))*100:+.2f}pp)", flush=True)
    for noise in ("gaussian", "laplace", "channel_gaussian"):
        for alpha in (0.4, 0.8):
            tag = f"{noise}_a{alpha:.2f}"
            f0, f1 = acc("frozen", tag), acc("finetuned", tag)
            print(f"{tag:28s} frozen {f0:.4%} -> finetuned {f1:.4%} ({(f1-f0)*100:+.2f}pp)", flush=True)
    print(f"边端 state_dict 哈希前后一致: {edge_hash_before[:16]}...", flush=True)
    print(f"训练耗时 {train_seconds:.1f}s；产物 {args.out}", flush=True)


if __name__ == "__main__":
    main()
