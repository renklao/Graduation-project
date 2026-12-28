"""从补充实验的 CSV 重绘候选范围对照图，不需要模型权重。"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent / "artifacts/imagenet/candidates"


def main():
    with (OUT / "summary.csv").open(encoding="utf-8-sig") as f:
        data = list(csv.DictReader(f))
    ink, red = "#20344e", "#ac4051"
    plt.rcParams.update({
        "font.sans-serif": ["Microsoft YaHei", "Noto Sans CJK SC", "SimHei", "DejaVu Sans"],
        "text.color": ink, "axes.labelcolor": ink, "axes.unicode_minus": False,
        "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#bfccdc",
        "xtick.color": ink, "ytick.color": ink, "font.size": 10,
    })
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.8))
    fig.subplots_adjust(left=.085, bottom=.14, top=.79, right=.98, hspace=.36, wspace=.19)
    fig.text(.045, .92, "候选类别范围对分类效用的影响", fontsize=19, weight="bold")
    fig.text(.97, .925, "Tiny ImageNet-200   /   ResNet-18   /   layer2", ha="right")
    methods = [("gaussian", "逐元素高斯"), ("laplace", "逐元素拉普拉斯"),
               ("channel_gaussian", "通道高斯")]
    for axis_row, tag, caption in zip(axes, ("full", "fixed"), ("全量 10000 张", "固定 1000 张")):
        for ax, (kind, title) in zip(axis_row, methods):
            rows = [r for r in data if r["dataset"] == tag and r["noise_type"] in ("clean", kind)]
            rows.sort(key=lambda r: float(r["alpha"]))
            ticks = [float(r["alpha"]) for r in rows]
            for size, name, color, marker in [(1000, "全部 1000 类", "#24579b", "o"),
                                              (200, "限定 200 类", "#00806e", "s")]:
                ax.errorbar(ticks, [float(r[f"loss_{size}_pp"]) for r in rows],
                            yerr=[float(r[f"sd_{size}_pp"] or 0) for r in rows],
                            color=color, marker=marker, ms=5, markerfacecolor="white",
                            label=name, capsize=3, lw=1.7, elinewidth=1)
            ax.axhline(2, color=red, lw=1.2, ls="--", label="损失上限 2 个百分点")
            ax.set_axisbelow(True)
            ax.grid(color="#e3eaf1", lw=.8)
            ax.set_xlim(-.022, .84)
            ax.set_ylim(*((-2.5, 48) if kind == "channel_gaussian" else (-1, 4.1)))
            ax.set_xticks(ticks, [f"{v:g}" for v in ticks], fontsize=9, rotation=35)
            if tag == "full":
                ax.set_title(title, fontsize=13, weight="bold", loc="left", pad=10)
            else:
                ax.set_xlabel("噪声强度 α")
            if kind == "gaussian":
                ax.set_ylabel(caption + "\nTop-1 损失（百分点）")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), ncols=3, frameon=False,
               loc="upper left", bbox_to_anchor=(.035, .905))
    fig.text(.045, .035, "各自无噪 Top-1 减去加噪后的平均 Top-1。误差线为三个种子的样本标准差。通道高斯使用更大的纵轴范围。")
    fig.savefig(OUT / "candidate_loss.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
