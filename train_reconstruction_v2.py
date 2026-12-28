"""在 Tiny train 内分层留出选模集，等预算从头训练 10 个重构器。"""
import csv
import hashlib
import io
import json
import math
import random
import time
from collections import defaultdict
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset

from imagenet_model import load_split_classifier
from imagenet_noise import NOISE_TYPES, add_feature_noise, make_generator
from imagenet_reconstruction import FeatureDecoder, batch_ssim, to_rgb
from tiny_imagenet_data import make_tiny_dataset

ROOT = Path(__file__).resolve().parent
BASE = ROOT / "artifacts/imagenet"
OUT = BASE / "v2/reconstruction"
INIT, SAMPLE, SHUFFLE, NOISE, DEV = 11, 20261228, 41, 711, 817
FIT, HOLDOUT, BATCH, EPOCHS = 5000, 400, 16, 10
LR = 8e-4
CONDITIONS = [("clean", 0.)] + [(k, a) for k in NOISE_TYPES for a in (.2, .4, .8)]


def checkpoint_path(kind, alpha):
    name = "clean" if kind == "clean" else f"match_{kind}_a{alpha:.3f}"
    return OUT / f"decoder_{name}.pt"


def make_split(split):
    # 旧版 1000 张训练图不得进入本次选模集，便于在同一留出集上比较。
    old = make_tiny_dataset(ROOT / "data/imagenet/tiny-imagenet-200/train",
                            split.preprocess, split.categories, 1000, 11)
    seen = set(old.indices)
    ds = old.dataset
    by_class = defaultdict(list)
    for i, label in enumerate(ds.targets):
        by_class[label].append(i)
    rng = random.Random(SAMPLE)
    fit, dev = [], []
    for label in sorted(by_class):
        group = by_class[label]
        held = rng.sample([i for i in group if i not in seen], HOLDOUT // 200)
        dev.extend(held)
        fit.extend(rng.sample([i for i in group if i not in held], FIT // 200))
    if len(set(fit)) != FIT or len(set(dev)) != HOLDOUT or set(dev) & (seen | set(fit)):
        raise RuntimeError("训练子集或留出集不符合要求")
    manifest = io.StringIO(newline="")
    rows = csv.writer(manifest)
    rows.writerow(["partition", "image", "imagenet1k"])
    for part, indices in (("fit", fit), ("holdout", dev)):
        for i in indices:
            path, label = ds.samples[i]
            rows.writerow([part, path.relative_to(ds.root).as_posix(), label])
    return Subset(ds, fit + dev), manifest.getvalue().encode("utf-8-sig")


@torch.no_grad()
def cache(split, dataset, device):
    # 单次缓存约 1.77 GiB，仅驻留显存。目标图为官方预处理的 8 位 RGB 视图。
    x = torch.empty((len(dataset), 128, 28, 28), device=device, dtype=torch.float16)
    y = torch.empty((len(dataset), 3, 224, 224), device=device, dtype=torch.uint8)
    for i, (images, _) in enumerate(DataLoader(dataset, batch_size=32)):
        images = images.to(device)
        part = slice(i * 32, i * 32 + len(images))
        x[part] = split.edge(images)
        y[part] = (to_rgb(images) * 255).round()
    return x, y


def observe(x, kind, alpha, scale, generator):
    if kind == "clean":
        return x
    return add_feature_noise(x, kind, alpha, scale, generator=generator)


@torch.no_grad()
def assess(model, x, y, kind, alpha, scale):
    model.eval()
    scores = []
    rng = make_generator(x.device, DEV)
    for features, target in zip(x[FIT:].split(BATCH), y[FIT:].split(BATCH)):
        target = target.float() / 255
        observed = observe(features.float(), kind, alpha, scale, rng)
        prediction = model(observed.contiguous(memory_format=torch.channels_last))
        error = (prediction - target).flatten(1)
        scores.append(torch.stack([error.abs().mean(1), batch_ssim(target, prediction),
                                   -10 * error.square().mean(1).clamp_min(1e-12).log10()], 1))
    return torch.cat(scores).mean(0).tolist()


def train_one(x, y, plan, kind, alpha):
    path = checkpoint_path(kind, alpha)
    name = path.stem
    config = dict(plan, noise=kind, alpha=alpha)
    if path.exists():
        previous = torch.load(path, map_location="cpu", weights_only=True)
        if any(previous["config"].get(k) != v for k, v in config.items()):
            raise ValueError(f"已有不同配置的权重，拒绝覆盖 {path}")
        print("已完成", name)
        return
    torch.manual_seed(INIT)
    model = FeatureDecoder().to(device=x.device, memory_format=torch.channels_last)
    scale = plan["feature_std"]
    old_path = BASE / "reconstruction" / path.name
    if old_path.exists():
        reference = FeatureDecoder().to(device=x.device, memory_format=torch.channels_last)
        reference.load_state_dict(torch.load(old_path, map_location="cpu", weights_only=True)["model"])
        config["previous_holdout"] = assess(reference, x, y, kind, alpha, scale)
        print(name, "旧版留出集 L1/SSIM/PSNR", config["previous_holdout"])
        del reference
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, fused=True)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=4e-5)
    order = make_generator(x.device, SHUFFLE)
    rng = make_generator(x.device, NOISE)
    best = -math.inf
    history = []
    for epoch in range(1, EPOCHS + 1):
        started = time.perf_counter()
        model.train()
        total = x.new_zeros((), dtype=torch.float32)
        for idx in torch.randperm(FIT, device=x.device, generator=order).split(BATCH):
            observed = observe(x.index_select(0, idx).float(), kind, alpha, scale, rng)
            target = y.index_select(0, idx).float() / 255
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                prediction = model(observed.contiguous(memory_format=torch.channels_last))
                loss = F.l1_loss(prediction, target)
            loss.backward()
            optimizer.step()
            total += loss.detach() * len(idx)
        l1, ssim, psnr = assess(model, x, y, kind, alpha, scale)
        train_l1 = total.item() / FIT
        if not all(map(math.isfinite, (train_l1, l1, ssim, psnr))):
            raise ValueError(f"非有限指标 {name} epoch={epoch}")
        row = dict(epoch=epoch, lr=optimizer.param_groups[0]["lr"], train_l1=train_l1,
                   holdout_l1=l1, holdout_ssim=ssim, holdout_psnr_db=psnr)
        history.append(row)
        with path.with_suffix(".csv").open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(row))
            writer.writeheader()
            writer.writerows(history)
        if ssim > best:
            best = ssim
            config.update(best_epoch=epoch, best_holdout_ssim=ssim)
            weights = {k: v.detach().contiguous().cpu() for k, v in model.state_dict().items()}
        print(f"{name} {epoch}/{EPOCHS} train={train_l1:.5f} holdout={l1:.5f} "
              f"SSIM={ssim:.5f} PSNR={psnr:.2f} {time.perf_counter()-started:.1f}s")
        schedule.step()
    tmp = path.with_suffix(".tmp")
    torch.save(dict(model=weights, config=config, history=history), tmp)
    tmp.replace(path)


def main():
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("本训练方案需要支持 BF16 的 CUDA 设备")
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    split = load_split_classifier(device)
    split.full.requires_grad_(False)
    calibration = json.loads((BASE / "feature_std.json").read_text(encoding="utf-8"))
    if calibration["calibration_split"] != "train" or calibration["split_layer"] != "layer2":
        raise ValueError("需要 train 的 layer2 定标")
    dataset, manifest = make_split(split)
    digest = hashlib.sha256(manifest).hexdigest()
    plan = dict(decoder="FeatureDecoder-v1", split="layer2", weights="IMAGENET1K_V1",
                feature_std=round(calibration["feature_std_from_calibration"], 6),
                seed=INIT, sample_seed=SAMPLE, shuffle_seed=SHUFFLE, noise_seed=NOISE,
                holdout_seed=DEV, samples_sha256=digest, train_samples=FIT, holdout_samples=HOLDOUT,
                batch_size=BATCH, epochs=EPOCHS, version="v2", optimizer="Adam", lr=LR,
                schedule="cosine to 4e-5", loss="L1", selection="max holdout SSIM",
                cache="FP16 features, uint8 RGB", precision="BF16 autocast", torch=str(torch.__version__),
                device=torch.cuda.get_device_name(), preprocess="official weights.transforms()")
    plan_path = OUT / "plan.json"
    if plan_path.exists() and json.loads(plan_path.read_text(encoding="utf-8")) != plan:
        raise ValueError("训练配置或清单已改变，请使用独立目录保留原实验")
    plan_path.write_text(json.dumps(plan, indent=2), encoding="utf-8")
    (OUT / "train_samples.csv").write_bytes(manifest)
    if all(checkpoint_path(k, a).is_file() for k, a in CONDITIONS):
        print("所有 V2 权重已存在，跳过训练")
        return
    print("提取 Tiny train 的 5400 张图像特征")
    x, y = cache(split, dataset, device)
    del split, dataset
    for kind, alpha in CONDITIONS:
        train_one(x, y, plan, kind, alpha)
    print("训练完成")


if __name__ == "__main__":
    main()
