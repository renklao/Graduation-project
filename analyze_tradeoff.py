"""用第十一阶段联合评价记录生成对照表及三张图，无需模型或原始图像。"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, median, stdev

BASE = Path(__file__).resolve().parent / "artifacts/imagenet"
OUT = BASE / "tradeoff"
LIMIT_PP = 2
METHODS = {
    "gaussian": ("逐元素高斯", "#1165ad", "o"),
    "laplace": ("逐元素拉普拉斯", "#c45516", "^"),
    "channel_gaussian": ("通道高斯", "#008375", "s"),
}
METRICS = ("top1_pct", "ssim", "ssim_p50", "psnr_db", "noise_mse", "noise_ms", "local_ms")


def read_csv(name):
    with (OUT / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def validate(runs, meta):
    if hashlib.sha256((OUT / "samples.csv").read_bytes()).hexdigest() != meta["samples_sha256"]:
        raise ValueError("验证清单发生变化")
    expected = {("clean", 0., "clean", "")}
    for kind in METHODS:
        for a in (.05, .10, .20, .40, .80):
            for seed in meta["seeds"]:
                expected.add((kind, a, "non_matched", str(seed)))
                if a >= .20:
                    expected.add((kind, a, "matched", str(seed)))
    observations = {}
    batches = defaultdict(dict)
    for b in read_csv("timings.csv"):
        group = batches[b["run_id"]]
        i = int(b["batch_index"])
        noise, local = float(b["noise_ms"]), float(b["local_ms"])
        if (i in group or int(b["batch_size"]) != meta["batch_size"]
                or not 0 <= noise <= local or not math.isfinite(local)):
            raise ValueError(f"批次计时异常 {b}")
        group[i] = noise, local
    for r in runs:
        a = float(r["alpha"])
        key = r["noise_type"], a, r["condition"], r["seed"]
        if key not in expected:
            raise ValueError(f"重复或未知配置 {key}")
        expected.remove(key)
        if (int(r["samples"]) != meta["samples"] or int(r["batch_size"]) != meta["batch_size"]
                or float(r["feature_std"]) != meta["scale"] or r["dtype"] != meta["dtype"]
                or int(r["payload_bytes"]) != meta["payload_bytes"]
                or not math.isclose(float(r["top1_pct"]), 100 * int(r["correct"]) / meta["samples"])
                or not all(math.isfinite(float(r[m])) for m in METRICS)):
            raise ValueError(f"记录与测量口径不符 {key}")
        if r["seed"] and int(r["generator_seed"]) != int(r["seed"]) + meta["noise_offset"]:
            raise ValueError(f"随机种子不符 {key}")
        # 能量偏差超过 5% 时暂停汇总，避免异常观测参与比较。
        sigma = a * meta["scale"]
        if float(r["sigma"]) != sigma or not math.isclose(float(r["noise_mse"]), sigma**2, rel_tol=.05):
            raise ValueError(f"请核查扰动能量 {key}")
        obs = tuple(r[k] for k in ("noise_type", "alpha", "seed", "correct", "noise_mse",
                                   "local_ms", "noise_ms"))
        if observations.setdefault(r["run_id"], obs) != obs:
            raise ValueError(f"同一观测的分类或耗时不一致 {key}")
        group = batches[r["run_id"]]
        if (group.keys() != set(range(meta["timed_batches"]))
                or tuple(map(median, zip(*group.values()))) != (float(r["noise_ms"]), float(r["local_ms"]))):
            raise ValueError(f"计时记录不完整或中位数不一致 {key}")
    if expected or len(observations) != 1 + 15 * len(meta["seeds"]):
        raise ValueError(f"缺少实验记录或共享观测 {expected}")


def within_limit(loss_pp):
    return loss_pp <= LIMIT_PP or math.isclose(loss_pp, LIMIT_PP, abs_tol=1e-10)


def summarize(runs):
    groups = defaultdict(list)
    for r in runs:
        groups[r["noise_type"], float(r["alpha"]), r["condition"]].append(r)
    clean = groups["clean", 0., "clean"][0]
    summary = []
    for (kind, alpha, condition), rows in groups.items():
        item = dict(noise_type=kind, alpha=alpha, condition=condition,
                    run_ids="|".join(r["run_id"] for r in rows), repeats=len(rows))
        for metric in METRICS:
            values = [float(r[metric]) for r in rows]
            item[metric] = mean(values)
            item[metric + "_sd"] = stdev(values) if len(rows) > 1 else None
        baseline = float(clean["top1_pct"])
        loss = baseline - item["top1_pct"]
        item.update(loss_pp=loss, eligible=within_limit(loss),
                    passes=sum(within_limit(baseline - float(r["top1_pct"])) for r in rows),
                    delta_ssim=item["ssim"] - float(clean["ssim"]),
                    delta_psnr_db=item["psnr_db"] - float(clean["psnr_db"]),
                    delta_local_ms=item["local_ms"] - float(clean["local_ms"]),
                    sigma=float(rows[0]["sigma"]), payload_bytes=int(clean["payload_bytes"]))
        summary.append(item)
    return summary


def write_comparison(summary):
    """供演示页面使用，各组以三个评价噪声种子的均值作比较。"""
    ref = {(r["noise_type"], r["alpha"]): r["ssim"] for r in summary
           if r["condition"] == "non_matched"}
    rows = []
    for r in summary:
        kind, alpha = r["noise_type"], r["alpha"]
        condition = "clean_baseline" if kind == "clean" else r["condition"]
        gain = r["ssim"] - ref[kind, alpha] if condition == "matched" else None
        rows.append(dict(noise_type=kind, alpha=alpha, condition=condition,
                         mean_ssim=r["ssim"], mean_psnr_db=r["psnr_db"],
                         ssim_vs_clean=r["delta_ssim"], ssim_gain_vs_nonmatched=gain,
                         run_ids=r["run_ids"]))
    with (OUT.parent / "reconstruction_comparison.csv").open(
            "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot(summary, meta):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    plt.rcParams.update({
        "font.sans-serif": ["Microsoft YaHei", "Noto Sans CJK SC", "SimHei", "Arial Unicode MS", "DejaVu Sans"],
        "font.size": 10, "text.color": "#182d45", "axes.labelcolor": "#344963",
        "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#c0ccda",
        "xtick.color": "#415870", "ytick.color": "#415870", "axes.unicode_minus": False,
    })
    clean = next(r for r in summary if r["condition"] == "clean")
    floor = clean["top1_pct"] - LIMIT_PP
    ink, red = "#30455e", "#a0354a"

    def panels(title, subtitles):
        fig, axes = plt.subplots(1, 2, figsize=(12, 5.7))
        fig.subplots_adjust(left=.083, right=.975, bottom=.20, top=.72, wspace=.25)
        fig.text(.045, .89, title, fontsize=18, weight="bold")
        fig.text(.95, .9, f"Tiny ImageNet-200   /   layer2   /   n = {meta['samples']}", ha="right", color=ink)
        handles = [Line2D([], [], marker=m, linestyle="", color=c, label=n, markersize=7)
                   for n, c, m in METHODS.values()]
        handles.append(Line2D([], [], marker="D", linestyle="", color=ink, label="无噪基线"))
        fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(.03, .875),
                   ncols=4, frameon=False, handletextpad=.3)
        for ax, subtitle in zip(axes, subtitles):
            ax.set_title(subtitle, loc="left", pad=10, fontsize=12, weight="bold")
            ax.set_axisbelow(True)
            ax.grid(color="#e2eaf2", lw=.8)
        return fig, axes

    def save(fig, name, note):
        fig.text(.045, .042, note, color=ink, fontsize=10)
        fig.savefig(OUT / f"{name}.png", dpi=180)
        plt.close(fig)

    if meta.get("decoder_version") == "v2":
        fig, axes = plt.subplots(1, 3, figsize=(13, 5.2), sharey=True)
        fig.subplots_adjust(left=.075, right=.98, top=.73, bottom=.21, wspace=.13)
        fig.text(.045, .90, "重构器训练进度", weight="bold", fontsize=18)
        fig.text(.97, .91, "Tiny train   /   每组训练 5000 张   /   留出 400 张", ha="right", color=ink)
        for ax, (kind, (name, _, _)) in zip(axes, METHODS.items()):
            ax.set_title(name, loc="left", pad=10, fontsize=12, weight="bold")
            ax.set_axisbelow(True)
            ax.grid(color="#e2eaf2", lw=.8)
            for alpha, color in zip((0, .2, .4, .8), (ink, "#008375", "#1165ad", "#c45516")):
                tag = f"match_{kind}_a{alpha:.3f}" if alpha else "clean"
                log = read_csv(f"../reconstruction/decoder_{tag}.csv")
                epochs = [int(r["epoch"]) for r in log]
                scores = [float(r["holdout_ssim"]) for r in log]
                i = scores.index(max(scores))
                ax.plot(epochs, scores, lw=1.8, color=color, ls="-" if alpha else "--",
                        label=f"α = {alpha:.2f}" if alpha else "无噪基线")
                ax.scatter(epochs[i], scores[i], color=color, s=27)
            ax.set_xticks([1, 2, 4, 6, 8, 10])
            ax.set_xlabel("训练轮次")
        axes[0].set_ylabel("留出集平均 SSIM")
        fig.legend(*axes[0].get_legend_handles_labels(), loc="upper left",
                   bbox_to_anchor=(.035, .88), ncols=4, frameon=False)
        save(fig, "training", "圆点为各组保存的最佳轮次。训练和选模只使用 Tiny train，正式验证集仅用于最后评价。")

    def series(kind, condition):
        return sorted((r for r in summary if r["noise_type"] == kind and r["condition"] == condition),
                      key=lambda r: r["alpha"])

    def curve(ax, metric, condition):
        matched = condition == "matched"
        for kind, (_, color, marker) in METHODS.items():
            rows = ([] if matched else [clean]) + series(kind, condition)
            ax.errorbar([r["alpha"] for r in rows], [r[metric] for r in rows],
                        yerr=[r[metric + "_sd"] or 0 for r in rows], color=color, lw=1.7,
                        marker=marker, ms=6, capsize=3, elinewidth=1, markerfacecolor="white")
        ax.scatter(0, clean[metric], color=ink, marker="D", zorder=5)
        ticks = [0, .2, .4, .8] if matched else [0, .05, .1, .2, .4, .8]
        ax.set_xticks(ticks, [f"{a:g}" for a in ticks], fontsize=9)
        ax.set_xlim(-.02, .83)
        ax.set_xlabel("噪声强度 α")

    def ssim_bounds(rows):
        low = min(r["ssim"] - (r["ssim_sd"] or 0) for r in rows)
        high = max(r["ssim"] + (r["ssim_sd"] or 0) for r in rows)
        pad = max(.001, (high - low) * .15)
        return low - pad, high + pad

    fig, axes = panels("噪声强度与分类准确率", ("全部观测点", "比较线附近的局部放大"))
    for ax, bounds in zip(axes, [(0, 27), (21, 25.7)]):
        curve(ax, "top1_pct", "non_matched")
        ax.set_ylim(*bounds)
        ax.set_ylabel("Top-1 准确率（%）")
        ax.axhline(floor, color=red, ls="--", lw=1.2)
    save(fig, "accuracy", f"红虚线为 {floor:.2f}% 下限（无噪 {clean['top1_pct']:.2f}% 减 2 个百分点）。误差线表示噪声种子间的样本标准差，连线仅辅助阅读。")

    fig, axes = panels("噪声强度与图像重构相似度", ("非匹配重构器", "匹配重构器 · 仅核心档位"))
    for ax, condition in zip(axes, ["non_matched", "matched"]):
        curve(ax, "ssim", condition)
        ax.axhline(clean["ssim"], ls=":", color=ink)
        ax.set_ylabel("平均 SSIM")
        ax.set_ylim(*ssim_bounds(summary))
    save(fig, "ssim", "虚线为无噪基线。误差线表示种子间的样本标准差。α 为 0.05 和 0.10 时只有非匹配结果，右图不补点。")

    fig, axes = panels("准确率约束下的隐私与效用", ("非匹配 · 通过筛选的观测点", "匹配 · 通过筛选的核心档位"))
    for ax, condition in zip(axes, ["non_matched", "matched"]):
        ax.set_xlim(-.09, 2.12)
        ax.set_ylim(*ssim_bounds([r for r in summary if r["eligible"]]))
        ax.set_xticks([0, .5, 1, 1.5, 2])
        ax.set_xlabel("相对无噪的 Top-1 损失（百分点）")
        ax.set_ylabel("平均 SSIM")
        ax.axvline(LIMIT_PP, color=red, ls="--", lw=1.2)
        ax.scatter(0, clean["ssim"], color=ink, marker="D")
        for kind, (_, color, marker) in METHODS.items():
            for r in series(kind, condition):
                if not r["eligible"]:
                    continue
                x, y = r["loss_pp"], r["ssim"]
                ax.scatter(x, y, marker=marker, color=color, s=58, edgecolors="white", lw=.7)
                left = kind == "laplace" and r["alpha"] >= .2 or x > 1.7
                dx, dy = (-8 if left else 8), 0
                if r["alpha"] < .2 and kind != "channel_gaussian":
                    dx, dy = (0, 12) if r["alpha"] == .05 else (0, -12)
                ax.annotate(f"{r['alpha']:.2f}", (x, y), xytext=(dx, dy), textcoords="offset points",
                            color=color, ha=("center" if not dx else "right" if left else "left"),
                            va="center", fontsize=9)
    save(fig, "tradeoff", "数字为实测 α。仅保留平均损失不超过 2 个百分点的配置。越靠左准确率损失越小，越靠下重构相似度越低。")


def main():
    global OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", choices=("v1", "v2"), default="v1")
    parser.add_argument("--no-plots", action="store_true", help="仅用标准库生成 CSV")
    args = parser.parse_args()
    OUT = (BASE / "v2" if args.version == "v2" else BASE) / "tradeoff"
    runs = read_csv("runs.csv")
    meta = json.loads((OUT / "metadata.json").read_text(encoding="utf-8"))
    validate(runs, meta)
    summary = summarize(runs)
    if args.version == "v2":
        write_comparison(summary)
    for name, rows in [("summary", summary), ("eligible", [r for r in summary if r["eligible"]])]:
        with (OUT / f"{name}.csv").open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(summary[0]))
            writer.writeheader()
            writer.writerows(rows)
    if not args.no_plots:
        plot(summary, meta)


if __name__ == "__main__":
    main()
