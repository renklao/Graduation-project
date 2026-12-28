"""比较两版重构器。核对评价清单与噪声，导出逐组变化和同图并排样例。"""
import csv
import json

import torch
from PIL import Image, ImageDraw, ImageFont

from evaluate_tradeoff import BASE, CLEAN, ROOT, load_decoders
from imagenet_model import load_split_classifier
from imagenet_noise import add_feature_noise, make_generator
from imagenet_reconstruction import batch_ssim, to_rgb

NEW = BASE / "v2"


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def compare():
    old, new = BASE / "tradeoff", NEW / "tradeoff"
    samples = read_rows(new / "samples.csv")
    if samples != read_rows(old / "samples.csv"):
        raise ValueError("两版验证图像不同，不能配对比较")
    def runs(folder):
        return {(r["run_id"], r["condition"]): tuple(r[k] for k in (
            "generator_seed", "samples", "feature_std", "sigma", "noise_mse", "correct"))
            for r in read_rows(folder / "runs.csv")}

    if runs(old) != runs(new):
        raise ValueError("两版评价的噪声或分类结果不同，请核对运行环境")
    def key(row):
        return row["noise_type"], row["alpha"], row["condition"]

    previous = {key(r): r for r in read_rows(old / "summary.csv")}
    rows = []
    for current in read_rows(new / "summary.csv"):
        prior = previous.pop(key(current))
        item = {k: current[k] for k in ("noise_type", "alpha", "condition", "top1_pct", "eligible")}
        for metric in ("ssim", "psnr_db"):
            item["v1_" + metric] = float(prior[metric])
            item["v2_" + metric] = float(current[metric])
            item["change_" + metric] = float(current[metric]) - float(prior[metric])
        rows.append(item)
    if previous or len(rows) != 25:
        raise ValueError("两版条件未对齐")
    with (NEW / "version_comparison.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return samples


def font(size):
    for face in ("msyh.ttc", "NotoSansCJK-Regular.ttc", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(face, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


@torch.inference_mode()
def examples(samples):
    meta = json.loads((NEW / "tradeoff/metadata.json").read_text(encoding="utf-8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    split = load_split_classifier(device)
    scale = meta["scale"]
    versions = []
    for version, folder in (("v1", BASE), ("v2", NEW)):
        models, files = load_decoders(device, scale, version)
        recorded = json.loads((folder / "tradeoff/metadata.json").read_text(encoding="utf-8"))
        if dict(files.values()) != recorded["decoder_sha256"]:
            raise ValueError("当前权重与运行记录不符")
        versions.append(models)
    # 第一批、同一噪声随机流，保证分类与两个版本的输入完全相同。
    batch = samples[:meta["batch_size"]]
    images = []
    for row in batch:
        with Image.open(ROOT / "data/imagenet/tiny-imagenet-200/val/images" / row["image"]) as img:
            images.append(split.preprocess(img.convert("RGB")))
    inputs = torch.stack(images).to(device)
    target = to_rgb(inputs)
    features = split.edge(inputs)
    seed = meta["noise_offset"] + meta["seeds"][0]
    for kind, label in (("gaussian", "逐元素高斯"), ("channel_gaussian", "通道高斯")):
        observed = add_feature_noise(features, kind, .4, scale, generator=make_generator(device, seed))
        results = [(target, None)]
        for signal, decoder in ((features, CLEAN), (observed, CLEAN), (observed, (kind, .4))):
            for models in versions:
                output = models[decoder](signal)
                results.append((output, batch_ssim(target, output)))
        canvas = Image.new("RGB", (1712, 128 + 272 * len(batch)), "#f2f5f9")
        draw = ImageDraw.Draw(canvas)
        draw.text((24, 14), f"{label}   /   α = 0.40   /   噪声随机种子 {seed}", font=font(25), fill="#192f4b")
        for i, title in enumerate(("模型输入", "无噪基线   V1", "无噪基线   V2", "非匹配   V1",
                                   "非匹配   V2", "匹配   V1", "匹配   V2")):
            x = 24 + i * 240
            color = "#00766e" if i in (2, 4, 6) else "#334a61"
            draw.text((x, 72), title, font=font(20), fill=color)
            tensor, ssim = results[i]
            for j, row in enumerate(batch):
                y = 112 + j * 272
                pixels = (tensor[j].permute(1, 2, 0) * 255).round().byte().cpu().numpy()
                canvas.paste(Image.fromarray(pixels), (x, y))
                caption = row["image"] if ssim is None else f"SSIM  {ssim[j].item():.4f}"
                draw.text((x, y + 229), caption, font=font(18), fill=color)
        canvas.save(NEW / f"examples_{kind}.png")


if __name__ == "__main__":
    examples(compare())
