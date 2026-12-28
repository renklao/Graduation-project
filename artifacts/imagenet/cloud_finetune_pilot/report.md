# 方案二小规模验证报告（clean 微调）

**结论：方案二可行，基线显著抬高，但噪声容忍度相对下降。建议作为独立补充实验，不替换主实验。**

## 配置

| 项 | 值 |
|---|---|
| 边端 | `layer2` 及之前全部冻结，`eval()` + `requires_grad_(False)` + `no_grad` 提取 |
| 云端 | `layer3`/`layer4`/`avgpool` 从官方权重复制，`fc` 换为 200 类并用官方 fc 的对应 200 列初始化 |
| 云端 BN | `frozen_stats`：只训练 affine γ/β，running stats 不变 |
| 微调数据 | Tiny train 10000 张（按 200 类均衡，seed 42），**仅干净特征**，3 epoch |
| 评价数据 | Tiny val 2000 张（按 200 类均衡，seed 43），仅评价，不参与训练/选模 |
| 学习率 | backbone 1e-4，fc 1e-3，Adam，batch 64 |
| 噪声尺度 | 复用第五阶段 `s=0.26864983475212495`（`sigma=alpha*s`），评价噪声种子 11 |
| 标签 | `tiny_candidate_ids()` 升序 200 个 ImageNet-1K 编号 → 本地 0–199 |
| 设备 | RTX 4060 Laptop，torch 2.14.1+cu126，训练耗时 155.1 s |

边端 `state_dict` 哈希（含 BN running_mean/var/num_batches_tracked）训练前后完全一致：
`bbeb9127c5931d7f...`。方案二「边端权重及 BN 统计量不变」的前提实测成立，因此重构器与噪声定标可继续复用。

训练曲线：epoch 1/2/3 的 val acc 为 59.40% / 58.90% / 58.95%，train acc 分别 56.73% / 76.13% / 88.54%。
第 1 个 epoch 已收敛，后续明显过拟合；完整实现应缩短训练或做留出选模。

## 结果（同一 2000 张 val，200 类限定口径）

| 条件 | 冻结云端 | 微调云端 | 增益 | 相对 clean 损失（冻结） | 相对 clean 损失（微调） |
|---|---|---|---|---|---|
| clean | 47.35% | 58.95% | **+11.60pp** | 0.00 | 0.00 |
| gaussian α=0.40 | 47.05% | 57.65% | +10.60pp | -0.30 | -1.30 |
| gaussian α=0.80 | 46.00% | 54.75% | +8.75pp | -1.35 | **-4.20** |
| laplace α=0.40 | 47.05% | 58.15% | +11.10pp | -0.30 | -0.80 |
| laplace α=0.80 | 44.25% | 54.10% | +9.85pp | -3.10 | -4.85 |
| channel_gaussian α=0.40 | 20.70% | 26.55% | +5.85pp | -26.65 | -32.40 |
| channel_gaussian α=0.80 | 2.25% | 4.10% | +1.85pp | -45.10 | -54.85 |

## 结论

1. **收益真实**：clean 口径 47.35% → 58.95%（+11.60pp），全部噪声条件的绝对准确率同步提升。仅用干净特征、3 个 epoch 即达成。
2. **基线抬高 ≠ 权衡改善**：干净特征微调不带来噪声鲁棒性，决策边界变尖锐，各档位相对 clean 的损失一致扩大（gaussian α=0.8 从 -1.35pp 扩到 -4.20pp；channel_gaussian α=0.4 从 -26.65pp 扩到 -32.40pp）。按主实验「准确率下降≤2pp」筛选线，微调后 gaussian/laplace α=0.8 将不再达标，可用噪声档位反而收窄。
3. **口径不可比**：本结果是 200 类封闭集且模型见过 Tiny train，与主实验 1000 类 23.24%、以及冻结模型 200 类限定 47.50% 均不可同表比较。第十一阶段 22.70% 筛选线、eligible 配置需按新口径重定。
4. **复用范围确认**：`feature_std.json`、10 个 V2 重构器权重、SSIM/PSNR 指标、噪声模块、401408 B 张量负载均可复用；分类侧（`classification.csv` 46 条件、candidates 对照、`v2/tradeoff` 的 top1 列）必须整条重测。

## 完整实现的注意事项

- 标签必须重映射到 0–199，否则 CE 越界；列序须与 `candidate_ids` 升序一致。
- 边端提取用 `no_grad()` 而非 `inference_mode()`，后者输出张量无法参与后续需要梯度的计算图。
- 不要缓存全量边端特征（100k 张约 37.35 GiB），在线提取、只回传云端。
- 训练/评价目录必须是不重叠的 train/val；微调集与第五阶段定标集、V2 重构器拟合集可能重叠（同属 train），报告须写明，但验证集始终只用于评价。
- 若希望改善噪声鲁棒性，需另做 noise-aware 加噪微调组，与 clean 微调并列对照，并明确区分「训练时适应」与加噪机制本身的作用。

## 落地替换（云端已接入项目）

**改动文件**

| 文件 | 改动 |
|---|---|
| `imagenet_model.py` | 新增 `FineTunedCloud`（散射包装）、`load_finetuned_cloud()`；`load_split_classifier(device, cloud_mode='frozen'\|'finetuned')`；`SplitClassifier` 增加 `cloud_mode`/`cloud_checkpoint`/`candidate_ids`；`check_split_equivalence` 在微调模式下只核验维度、不做 logits 等价断言 |
| `evaluate_imagenet.py` | 新增 `--cloud`，默认 `finetuned`；默认输出改为本目录 `classification_finetuned.csv`，不覆盖主实验 `classification.csv`；元数据记录云端模式与输出范围 |
| `predict_imagenet.py` | `InferenceEngine`/`serve`/`predict_cli` 支持 `--cloud`，默认 `finetuned`；`/api/config` 增加 `cloud_mode`、`cloud_checkpoint`；页面 badge 显示云端模式 |

**为什么必须散射包装**：微调云端 `fc` 是 200 类，而所有评价脚本用 ImageNet-1K 编号（0–999）标签与 `argmax` 比较。直接替换不报错、会静默产出垃圾准确率。`FineTunedCloud.forward` 把 200 个 logit 散射回对应的 1000 个 ImageNet-1K 列，其余 800 列填 `-1e4`，因此 1000 类标签口径、类别名索引、`_topk` 的 200 类候选筛选、`evaluate_candidates` 的 `index_select` 全部无需改动。实测：候选列与 `core` 输出逐元素相等、屏蔽列全为 -10000、argmax 必落在候选集内。

**命令**

```powershell
python predict_imagenet.py --serve                 # 默认微调云端
python predict_imagenet.py --serve --cloud frozen # 切回官方冻结云端
python -u evaluate_imagenet.py --cloud finetuned --calibration data/imagenet/tiny-imagenet-200/train --evaluation data/imagenet/tiny-imagenet-200/val --calibration-limit 5000 --evaluation-limit 10000 --batch-size 32 --workers 0 --alphas 0.05 0.1 0.2 0.4 0.8 --seeds 11 22 33
```

**验证**

- `python -m unittest -v test_predict_imagenet test_candidates test_tradeoff`：15 项全过（演示页在微调云端下联合重构 hook 行为不变）。
- 同一 1000 张 val 子集、同一配置对照：clean 准确率 frozen 22.40% → finetuned 61.10%；channel_gaussian α=0.2 为 18.00% → 54.10%。

**口径警告**：61.10% 是「200 类封闭集散射回 1000 维」的结果，**不能与主实验 1000 类开放集 23.24% 直接比较**（大部分增益来自只在 200 类里选）。公平的对照是冻结模型的 200 类限定口径 47.50%，微调收益约 +11~13pp。

**保持 frozen 的脚本**：`calibrate_feature_std.py`、`evaluate_candidates.py`、`evaluate_tradeoff.py`、`analyze_tradeoff.py`、`imagenet_reconstruction.py`、`train_reconstruction_v2.py`、`compare_reconstruction.py`。前两者是历史记录核验/定标，后者写入 `artifacts/imagenet/v2/tradeoff/`，切到微调云端会污染已完成的 V2 联合评价产物；它们也只用边端，边端未变故结果不受影响。`load_split_classifier` 默认保持 `frozen` 正是为了保护这条链路。
