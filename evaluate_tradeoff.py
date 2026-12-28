"""第十一阶段。固定验证图像，在同一份 layer2 特征上联合评价分类与重构。"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import statistics
import time
from collections import Counter
from itertools import islice
from pathlib import Path

import torch
import torchvision
from torch.utils.data import DataLoader

from imagenet_model import ARCH, check_split_equivalence, load_split_classifier
from imagenet_noise import NOISE_TYPES, add_feature_noise, make_generator
from imagenet_reconstruction import FeatureDecoder, batch_ssim, to_rgb
from tiny_imagenet_data import make_tiny_dataset

ROOT = Path(__file__).resolve().parent
BASE = ROOT / "artifacts/imagenet"
OUT = BASE / "tradeoff"
ALPHAS = (0.05, 0.10, 0.20, 0.40, 0.80)
MATCHED = (0.20, 0.40, 0.80)
SEEDS = (11, 22, 33)
SAMPLE_SEED, NOISE_OFFSET = 11, 100000
COUNT, BATCH, TIMED_BATCHES = 1000, 2, 80
CLEAN = ("clean", 0.0)


def write_csv(name, rows):
    with (OUT / name).open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_decoders(device, scale, version="v1"):
    decoders, files = {}, {}
    directory = (BASE / "v2" if version == "v2" else BASE) / "reconstruction"
    plan = {}
    if version == "v2":
        plan = json.loads((directory / "plan.json").read_text(encoding="utf-8"))
        if hashlib.sha256((directory / "train_samples.csv").read_bytes()).hexdigest() != plan["samples_sha256"]:
            raise ValueError("V2 训练清单与配置不一致")
    keys = [CLEAN] + [(k, a) for k in NOISE_TYPES for a in MATCHED]
    for key in keys:
        kind, alpha = key
        name = "clean" if key == CLEAN else f"match_{kind}_a{alpha:.3f}"
        path = directory / f"decoder_{name}.pt"
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        config = checkpoint["config"]
        expected = dict(plan, noise=kind, alpha=alpha, split="layer2", weights="IMAGENET1K_V1",
                        decoder="FeatureDecoder-v1", seed=11)
        if any(config[k] != v for k, v in expected.items()) or not math.isclose(
                config["feature_std"], scale, abs_tol=5e-7):
            raise ValueError(f"重构器配置或定标尺度不一致 {path}")
        model = FeatureDecoder()
        model.load_state_dict(checkpoint["model"])
        decoders[key] = model.to(device).eval()
        files[key] = (path.name, hashlib.sha256(path.read_bytes()).hexdigest())
    return decoders, files


def conditions():
    yield "clean", (*CLEAN, None)
    for kind in NOISE_TYPES:
        for alpha in ALPHAS:
            for seed in SEEDS:
                yield f"{kind}_a{alpha:.2f}_s{seed}", (kind, alpha, seed)


def generators(device):
    return {key: make_generator(device, seed + NOISE_OFFSET)
            for key, (_, _, seed) in conditions() if seed is not None}


def perturb(features, kind, alpha, scale, generator):
    if kind == "clean":
        return features
    return add_feature_noise(features, kind, alpha, scale, generator=generator)


def benchmark(edge, batches, scale):
    """轮换测量顺序。CUDA 在当前流记录事件，每轮结束后统一同步。"""
    device = batches[0].device
    cuda = device.type == "cuda"
    order = list(conditions())
    rng = random.Random(SAMPLE_SEED)
    warm = generators(device)
    for key, (kind, alpha, _) in order:
        perturb(edge(batches[0]), kind, alpha, scale, warm.get(key))
    if cuda:
        torch.cuda.synchronize()

    def stamp():
        if not cuda:
            return time.perf_counter()
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        return event

    def elapsed(start, end):
        return start.elapsed_time(end) if cuda else (end - start) * 1000

    streams = generators(device)
    samples = {key: [] for key, _ in order}
    records = []
    for index, images in enumerate(batches):
        rng.shuffle(order)
        stamps = {}
        for key, (kind, alpha, _) in order:
            start = stamp()
            features = edge(images)
            middle = stamp()
            if kind == "clean":
                end = middle
            else:
                noisy = perturb(features, kind, alpha, scale, streams[key])
                end = stamp()
                del noisy
            stamps[key] = start, middle, end
        if cuda:
            torch.cuda.synchronize()
        for key, (start, middle, end) in stamps.items():
            noise = elapsed(middle, end)
            local = elapsed(start, end)
            records.append(dict(run_id=key, batch_index=index, batch_size=len(images),
                                noise_ms=noise, local_ms=local))
            samples[key].append((noise, local))
    write_csv("timings.csv", records)
    return {key: tuple(statistics.median(v) for v in zip(*pairs))
            for key, pairs in samples.items()}


@torch.inference_mode()
def main(version="v1"):
    global OUT
    OUT = (BASE / "v2" if version == "v2" else BASE) / "tradeoff"
    OUT.mkdir(parents=True, exist_ok=True)
    calibration = json.loads((BASE / "feature_std.json").read_text(encoding="utf-8"))
    if (calibration["architecture"], calibration["split_layer"],
            calibration["calibration_split"]) != (ARCH, "layer2", "train"):
        raise ValueError("需要对应模型 layer2 的训练集定标文件")
    # 与训练重构器以及第九、十阶段评价时传入的小数精度一致。
    scale = round(calibration["feature_std_from_calibration"], 6)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    split = load_split_classifier(device)
    split.full.requires_grad_(False)
    decoders, files = load_decoders(device, scale, version)
    dataset = make_tiny_dataset(ROOT / "data/imagenet/tiny-imagenet-200/val", split.preprocess,
                                split.categories, COUNT, SAMPLE_SEED)
    if len(dataset) != COUNT or dataset.dataset.wnid_to_imagenet1k != calibration["wnid_to_imagenet1k"]:
        raise ValueError("评价集数量或标签映射不一致")
    manifest = [dict(image=dataset.dataset.samples[i][0].name, imagenet1k=dataset.dataset.targets[i])
                for i in dataset.indices]
    if (len(set(row["image"] for row in manifest)) != COUNT or
            sorted(Counter(row["imagenet1k"] for row in manifest).values()) != [COUNT // 200] * 200):
        raise ValueError("验证清单有重复或类别不均衡")
    write_csv("samples.csv", manifest)
    loader = DataLoader(dataset, batch_size=BATCH, shuffle=False)
    batches = [images.to(device) for images, _ in islice(loader, TIMED_BATCHES)]
    check = check_split_equivalence(split, batches[0])
    feature = split.edge(batches[0])
    payload = feature[0].numel() * feature.element_size()
    print("开始测量边端耗时", flush=True)
    timings = benchmark(split.edge, batches, scale)
    del batches

    # 每批只提取一次特征。重新创建随机流，计时和预热不消耗评价用的随机数。
    streams = generators(device)
    rows, totals = [], {}
    for index, (images, labels) in enumerate(loader, 1):
        images, labels = images.to(device), labels.to(device)
        target, features = to_rgb(images), split.edge(images)
        for key, (kind, alpha, seed) in conditions():
            observed = perturb(features, kind, alpha, scale, streams.get(key))
            correct = (split.cloud(observed).argmax(1) == labels).float()
            energy = (observed - features).square().flatten(1).mean(1)
            for decoder_key in ([CLEAN, (kind, alpha)] if alpha in MATCHED else [CLEAN]):
                prediction = decoders[decoder_key](observed)
                ssim = batch_ssim(target, prediction)
                mse = (target - prediction).square().flatten(1).mean(1).clamp_min(1e-12)
                scores = torch.stack((correct, energy, ssim, -10 * mse.log10()), dim=1)
                totals.setdefault((key, decoder_key), []).append(scores)
        if index % 50 == 0:
            print(f"联合评价 {index}/{len(loader)} 批", flush=True)

    configs = dict(conditions())
    for (key, decoder_key), parts in totals.items():
        kind, alpha, seed = configs[key]
        condition = "clean" if not seed else ("non_matched" if decoder_key == CLEAN else "matched")
        scores = torch.cat(parts).double().cpu()
        if len(scores) != COUNT or not torch.isfinite(scores).all():
            raise ValueError(f"评价结果异常 {key}")
        correct, energy, ssim, psnr = scores.mean(0).tolist()
        noise_ms, local_ms = timings[key]
        rows.append(dict(run_id=key, noise_type=kind, alpha=alpha, seed=seed,
                         generator_seed=seed + NOISE_OFFSET if seed else None,
                         condition=condition, decoder=files[decoder_key][0], samples=COUNT,
                         feature_std=scale, sigma=alpha * scale, noise_mse=energy,
                         correct=int(scores[:, 0].sum()), top1_pct=100 * correct,
                         ssim=ssim, ssim_p50=scores[:, 2].quantile(.5).item(), psnr_db=psnr,
                         noise_ms=noise_ms, local_ms=local_ms, batch_size=BATCH,
                         dtype=str(feature.dtype), payload_bytes=payload))
    meta = dict(architecture=ARCH, torch=torch.__version__, torchvision=torchvision.__version__,
                device=torch.cuda.get_device_name() if device.type == "cuda" else "cpu",
                split_check=check, sample_seed=SAMPLE_SEED, seeds=SEEDS, noise_offset=NOISE_OFFSET,
                samples=COUNT, batch_size=BATCH, dtype=str(feature.dtype), payload_bytes=payload,
                calibration="../../feature_std.json" if version == "v2" else "../feature_std.json",
                decoder_version=version, scale=scale, split="val",
                decoder_sha256=dict(files.values()), warmup_batches_per_run=1,
                timed_batches=TIMED_BATCHES, timing="CUDA Events" if device.type == "cuda" else "perf_counter",
                timing_scope="预处理张量已在设备上，edge 开始至扰动结束，每批毫秒，取中位数",
                samples_sha256=hashlib.sha256((OUT / "samples.csv").read_bytes()).hexdigest())
    (OUT / "metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    write_csv("runs.csv", rows)
    print(f"已写入 {OUT}，共 {len(rows)} 条重构评价记录")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", choices=("v1", "v2"), default="v1")
    main(parser.parse_args().version)
