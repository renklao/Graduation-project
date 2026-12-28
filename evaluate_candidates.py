"""补充实验：同一份 logits 在原 1000 类与固定 Tiny 200 类上分别取 Top-1。"""
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from statistics import mean, stdev

import torch
from torch.utils.data import DataLoader

from evaluate_tradeoff import BASE, ROOT, conditions, perturb
from imagenet_model import ARCH, check_split_equivalence, load_split_classifier
from imagenet_noise import make_generator
from tiny_imagenet_data import make_tiny_dataset, tiny_candidate_ids

OUT = BASE / "candidates"
V2 = BASE / "v2/tradeoff"
LIMIT_PP = 2


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(name, rows):
    with (OUT / name).open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def top1_pair(logits, ids):
    """限制最后一维的候选列，再将局部索引还原为官方编号。"""
    return logits.argmax(1), ids[logits.index_select(1, ids).argmax(1)]


@torch.inference_mode()
def evaluate(split, device, mapping, subset):
    # 分别复现第八阶段和第十一阶段 V2 的批量、样本顺序、尺度精度和随机流。
    if subset:
        meta = json.loads((V2 / "metadata.json").read_text(encoding="utf-8"))
        count, batch, scale = meta["samples"], meta["batch_size"], meta["scale"]
        sample_seed, offset = meta["sample_seed"], meta["noise_offset"]
        reference = {r["run_id"]: r for r in read_csv(V2 / "runs.csv") if r["condition"] != "matched"}
        tag = "fixed"
    else:
        meta = json.loads((BASE / "classification.json").read_text(encoding="utf-8"))
        count, batch = meta["evaluation_samples"], meta["split_check"]["feature_shape"][0]
        scale, sample_seed, offset = meta["feature_std_from_calibration"], meta["sample_seed"] + 1, 0
        reference = {(r["noise_type"], float(r["alpha"]), r["seed"]): r
                     for r in read_csv(BASE / "classification.csv")}
        tag = "full"
    dataset = make_tiny_dataset(ROOT / "data/imagenet/tiny-imagenet-200/val", split.preprocess,
                                split.categories, count, sample_seed)
    base = getattr(dataset, "dataset", dataset)
    if base.wnid_to_imagenet1k != mapping or len(dataset) != count or count != (1000 if subset else 10000):
        raise ValueError("评价集或 WNID 映射不一致")
    manifest = [dict(image=base.samples[i][0].name, imagenet1k=str(base.targets[i]))
                for i in getattr(dataset, "indices", range(count))]
    if (len({r["image"] for r in manifest}) != count or
            sorted(Counter(r["imagenet1k"] for r in manifest).values()) != [count // 200] * 200):
        raise ValueError("样本清单有重复或不均衡")
    if subset and manifest != read_csv(V2 / "samples.csv"):
        raise ValueError("固定子集与 V2 评价顺序不一致")
    ids = torch.tensor(tiny_candidate_ids(mapping), device=device)
    configs = dict(conditions())
    streams = {k: make_generator(device, seed + offset) for k, (_, _, seed) in configs.items()
               if seed is not None}
    totals = defaultdict(list)
    loader = DataLoader(dataset, batch_size=batch, shuffle=False)
    for index, (images, labels) in enumerate(loader):
        images, labels = images.to(device), labels.to(device)
        if index == 0:
            check = check_split_equivalence(split, images)
        features = split.edge(images)
        for key, (kind, alpha, _) in configs.items():
            obs = perturb(features, kind, alpha, scale, streams.get(key))
            pred_all, pred_tiny = top1_pair(split.cloud(obs), ids)
            energy = (obs - features).square().flatten(1).mean(1)
            # 限制候选集后，只有原预测在集合外时才可能改变，平分时两边均取最小编号。
            totals[key].append(torch.stack((pred_all == labels, pred_tiny == labels,
                                            pred_all != pred_tiny, energy), dim=1))
        if (index + 1) % 100 == 0:
            print(f"{tag} {index + 1}/{len(loader)} 批")
    rows = []
    for key, (kind, alpha, seed) in configs.items():
        scores = torch.cat(totals[key]).double().cpu()
        correct, restricted, outside = map(int, scores[:, :3].sum(0))
        mse = scores[:, 3].mean().item()
        ref = reference[key if subset else (kind, alpha, str(seed or ""))]
        if (correct != int(ref["correct"]) or count != int(ref["samples" if subset else "count"])
                or scale != float(ref["feature_std"]) or not correct <= restricted <= correct + outside
                or not math.isclose(mse, (alpha * scale) ** 2, rel_tol=.05)):
            raise ValueError(f"{tag} {key} 核验失败，原始口径本次 {correct}，参考 {ref['correct']}")
        if subset and (float(ref["noise_mse"]) != mse or
                       (seed is not None and int(ref["generator_seed"]) != seed + offset)):
            raise ValueError(f"{key} 与 V2 扰动不一致")
        rows.append(dict(dataset=tag, run_id=key, noise_type=kind, alpha=alpha, seed=seed,
                         generator_seed=seed + offset if seed is not None else None, samples=count,
                         batch_size=batch, feature_std=scale, noise_mse=mse, outside_200=outside,
                         correct_1000=correct, correct_200=restricted, top1_1000_pct=100 * correct / count,
                         top1_200_pct=100 * restricted / count))
    write_csv(f"{tag}_samples.csv", manifest)
    return rows, dict(samples=count, batch_size=batch, sample_seed=sample_seed, seed_offset=offset,
                      feature_std=scale, split_check=check,
                      reference="../v2/tradeoff/runs.csv" if subset else "../classification.csv")


def summarize(runs):
    groups = defaultdict(list)
    for r in runs:
        groups[r["dataset"], r["noise_type"], r["alpha"]].append(r)
    rows = []
    for (tag, kind, alpha), group in groups.items():
        clean = groups[tag, "clean", 0.0][0]
        row = dict(dataset=tag, noise_type=kind, alpha=alpha, samples=clean["samples"],
                   repeats=len(group), run_ids="|".join(r["run_id"] for r in group))
        for size in (1000, 200):
            k = f"top1_{size}_pct"
            values = [r[k] for r in group]
            row[k] = mean(values)
            row[f"sd_{size}_pp"] = stdev(values) if len(group) > 1 else None
            row[f"loss_{size}_pp"] = clean[k] - row[k]
            threshold = clean[k] - LIMIT_PP
            row[f"eligible_{size}"] = row[k] >= threshold - 1e-10
            row[f"passes_{size}"] = sum(v >= threshold - 1e-10 for v in values)
        row["gap_pp"] = row["top1_200_pct"] - row["top1_1000_pct"]
        rows.append(row)
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(2)
    split = load_split_classifier(device)
    split.full.requires_grad_(False)
    mapping = json.loads((BASE / "feature_std.json").read_text(encoding="utf-8"))["wnid_to_imagenet1k"]
    full, full_meta = evaluate(split, device, mapping, False)
    fixed, fixed_meta = evaluate(split, device, mapping, True)
    write_csv("runs.csv", full + fixed)
    summary = summarize(full + fixed)
    write_csv("summary.csv", summary)
    # 仅固定子集具备同样本、同观测的重构对照。沿用 V2 指标，不用全量准确率拼接。
    metrics = {(r["noise_type"], r["alpha"]): r for r in summary if r["dataset"] == "fixed"}
    paired = []
    for ref in read_csv(V2 / "summary.csv"):
        row = metrics[ref["noise_type"], float(ref["alpha"])]
        if ref["run_ids"] != row["run_ids"] or not math.isclose(float(ref["top1_pct"]), row["top1_1000_pct"]):
            raise ValueError("无法配对 V2 的评价记录")
        paired.append(dict(row, **{k: ref[k] for k in (
            "condition", "ssim", "ssim_sd", "delta_ssim", "psnr_db", "noise_ms", "local_ms")}))
    write_csv("fixed_tradeoff.csv", paired)
    metadata = dict(architecture=ARCH, device=torch.cuda.get_device_name() if device.type == "cuda" else "cpu",
                    torch=torch.__version__, candidate_ids=tiny_candidate_ids(mapping), limit_pp=LIMIT_PP,
                    full=full_meta, fixed=fixed_meta, original_counts_verified=True,
                    reference_sha256={str(path.relative_to(BASE)): hashlib.sha256(path.read_bytes()).hexdigest()
                                      for path in [BASE / "classification.csv", V2 / "runs.csv", V2 / "summary.csv"]})
    (OUT / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"已写入 {OUT}")


if __name__ == "__main__":
    main()
