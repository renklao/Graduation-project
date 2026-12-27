# 边云协同图像分类：Tiny ImageNet-200 预实验方案

项目使用 Tiny ImageNet-200 作为较小的有标签实验集，分类模型为 torchvision 官方 `ResNet18_Weights.IMAGENET1K_V1`。分类器不重新训练，冻结在 `layer2` 切分。Tiny 的200类WNID优先按官方 `imagenet_class_index.json`（ILSVRC2012 WNID→1000类索引，与权重 meta["categories"] 顺序一致）映射到ImageNet-1K输出编号；缺该索引时才回退 `words.txt` 名称精确匹配，出现同名歧义（如 `n02963159` cardigan）代码会停止，避免算出错误准确率。

## 数据包与目录

完整压缩包约236 MiB，下载到 `data/imagenet/tiny-imagenet-200.zip`。当前数据只包含Tiny ImageNet-200，不是完整ImageNet-1K。压缩包完成后运行：

```powershell
python prepare_tiny_imagenet.py
```

解压目录应为：

```text
data/imagenet/tiny-imagenet-200/
├── wnids.txt
├── words.txt
├── train/<wnid>/images/*.JPEG
└── val/
    ├── images/*.JPEG
    └── val_annotations.txt
```

训练集与验证集互不重叠；验证标签由官方 `val_annotations.txt` 读取，不要求把验证图片复制/移动到类别文件夹。脚本检查ZIP完整性、200个类别以及训练/验证图片数量。不要在ZIP尚未下载完成时运行解压。

## 模型与预处理

- 分类模型：torchvision ResNet-18，官方 `IMAGENET1K_V1` 权重，1000输出类别。
- Tiny ImageNet：200个类别、原图64×64；权重自带的官方预处理将其变换为224×224模型视图。
- 切分点：`layer2`，输出 `[N,128,28,28]`，FP32单图特征约392 KiB。
- 噪声：逐元素高斯、逐元素拉普拉斯、通道级高斯；边际标准差 `sigma=alpha*s`。
- 评估准确率时，Tiny的标签先映射到对应的ImageNet-1K类别编号，不能把Tiny本地0–199编号直接与模型argmax比较。

## 环境和数据校验

在已激活的 `(bishe)` PowerShell 环境里：

```powershell
Set-Location D:\bishe
python -u -c "import torch, torchvision; print(torch.__version__, torchvision.__version__, torch.cuda.is_available())"
python prepare_tiny_imagenet.py
```

首次模型调用需要官方ResNet权重；你已经成功下载到Torch Hub缓存。数据包下载未完成时，先不要执行第二条解压命令。

## 单图分类

```powershell
python predict_imagenet.py "C:\path\to\photo.jpg" --topk 5
```

输出是ImageNet-1K的1000类Top-k。它用于单图演示，不等价于Tiny ImageNet-200测试准确率。

### 交互式演示页面

`predict_imagenet.py` 内置零额外依赖的本地Web服务（仅标准库 `http.server`，无需Flask/FastAPI）：

```powershell
python predict_imagenet.py --serve --port 8000
```

浏览器打开 `http://127.0.0.1:8000/`。支持图片拖拽/粘贴上传、切换三种噪声及 α/随机种子、对比clean与加噪后的Top-k、查看layer2中间特征伪彩热力图与传输量（FP32单样本392 KiB）。服务默认绑定 `127.0.0.1`，`--no-browser` 可禁止自动打开浏览器。

页面第 06 卡片是中间特征重构的隐私侧演示：服务启动时扫描 `artifacts/imagenet/reconstruction/decoder_clean.pt` 与第十阶段的 `decoder_match_{noise}_a{alpha}.pt`，按请求懒加载并缓存 `FeatureDecoder-v1`，把同一批 clean 与加噪特征分别复原成图像，与模型输入视图并排显示，并给出单张图的 SSIM、PSNR 及二者相对 clean 的变化。卡片顶部可切换**非匹配条件**（`decoder_clean`，评价侧加噪、解码器未见过噪声）与**匹配条件**（按当前噪声+α 训练过，模拟知道加噪配置的攻击者）；匹配权重只在第十阶段核心档位 α=0.20/0.40/0.80 存在，其余档位该选项自动禁用并提示。切换后会标注实际生效的解码器，并列出第十阶段同条件 1000 样本统计 SSIM 供对照。目标图是权重预处理后的 224×224 中心裁剪视图，不是 64×64 源文件。单张图指标仅供交互演示，正式结论以第九、十阶段的 1000 样本统计为准。权重缺失时服务照常启动，仅该卡片显示不可用提示。CLI 预测不做重构。

页面第 07 卡片直接读 `artifacts/imagenet/reconstruction_comparison.csv/.json`，列出第十阶段 9 组「匹配 − 非匹配」ΔSSIM、clean 基线与结论边界（SSIM 下降不等于差分隐私证明）。汇总表缺失时给出提示，不影响推理。接口上 `/api/config` 返回 `matched_decoders` 与 `comparison`，`/api/predict` 接受 `decoder=auto|clean|match`；`auto` 在当前条件存在匹配权重时自动使用，缺失则回落到非匹配解码器并在响应里标注，不静默改结论。

噪声强度遵循 `sigma = alpha * s`。若 `artifacts/` 下已有 `feature_std.json` 或 `pilot_classification.json`，页面自动读取 `feature_std_from_calibration` 作为 `s` 默认值并标注「来自拟合集」；否则使用默认值1.0并标注「未拟合 · 默认值」。**该默认值仅供交互演示，不能作为正式实验的噪声强度依据。**

## 第五阶段：固定噪声尺度

```powershell
python -u calibrate_feature_std.py
```

默认在 Tiny train 上按类均衡抽 5000 张（`--sample-seed 42`），提取 layer2 特征 `[N,128,28,28]`，把全部元素作为一个总体计算全局标准差 `s`，写入 `artifacts/imagenet/feature_std.json`。JSON 同时记录抽样配置、200→1000 类映射、切分一致性检查、特征均值与元素总数，以及 `sigma = alpha * s` 在各 α 档位下的实际数值（`sigma_at_alpha`）。脚本拒绝传入 val 目录，验证集不参与定标。

`s` 是三组噪声共用的单标量，拉普拉斯尺度取 `sigma / sqrt(2)`。`evaluate_imagenet.py`、重构实验与交互页面共用同一尺度口径；页面会自动读取该 JSON 并标注「来自拟合集」。

## 小规模分类与噪声测试

```powershell
python -u evaluate_imagenet.py --calibration data/imagenet/tiny-imagenet-200/train --evaluation data/imagenet/tiny-imagenet-200/val --calibration-limit 1000 --evaluation-limit 1000 --batch-size 4 --workers 0 --alphas 0.05 0.2 --seeds 11 --out artifacts/imagenet/pilot_classification.csv
```

Tiny train用于估计特征尺度，Tiny val用于评价；各自按固定随机种子在200类内均衡抽样。该设置会产生1个干净基线和6个加噪条件（3噪声×2强度×1种子）。JSON记录映射、切分检查、标准差和抽样规模。先检查映射构造成功、CSV准确率合理，再扩大到更多样本、强度档位和至少3个噪声种子。

正式实验扩大到 α 五档与 3 个种子，评价集用全量 Tiny val：

```powershell
python -u evaluate_imagenet.py --calibration data/imagenet/tiny-imagenet-200/train --evaluation data/imagenet/tiny-imagenet-200/val --calibration-limit 5000 --evaluation-limit 10000 --batch-size 32 --workers 0 --alphas 0.05 0.1 0.2 0.4 0.8 --seeds 11 22 33 --out artifacts/imagenet/classification.csv
```

共 46 个条件（1 个 clean 基线 + 3 噪声×5 强度×3 种子），准确率变化以 clean 行为基准计算。

## 重构隐私预实验

从 `artifacts/imagenet/feature_std.json`（或 `pilot_classification.json`）读取 `feature_std_from_calibration`，将其实际数值替换下面的 `<S>`（不要原样输入）：

```powershell
python imagenet_reconstruction.py train --data data/imagenet/tiny-imagenet-200/train --noise clean --alpha 0 --feature-std <S> --limit 1000 --batch-size 2 --epochs 2 --checkpoint artifacts/imagenet/reconstruction/decoder_clean.pt
python imagenet_reconstruction.py evaluate --data data/imagenet/tiny-imagenet-200/val --noise clean --alpha 0 --feature-std <S> --limit 1000 --batch-size 2 --checkpoint artifacts/imagenet/reconstruction/decoder_clean.pt
```

之后使用相同训练预算训练匹配噪声解码器；无噪声解码器在加噪特征上评价为非匹配条件。验证图片不得用于训练解码器。由于输入原图只有64×64，脚本以模型预处理后的224×224视图作为重构目标，论文应说明这一点。

## 非匹配噪声重构评价（第九阶段）

复用第七阶段的 `decoder_clean.pt`，只在评价侧加噪，不重新训练：

```powershell
python imagenet_reconstruction.py evaluate --data data/imagenet/tiny-imagenet-200/val --noise gaussian --alpha 0.20 --feature-std 0.268650 --limit 1000 --batch-size 2 --seed 11 --checkpoint artifacts/imagenet/reconstruction/decoder_clean.pt
```

遍历 `--noise` 三种与 `--alpha` 五档共 15 个条件。`--seed` 固定为 11：它同时决定评价集抽样与噪声随机种子，改动会换掉评价图像、破坏条件间可比性。每个条件输出 `{stem}_eval_{noise}_a{alpha}_s{seed}.json`（含 `mean_ssim`、`mean_psnr_db` 与 `evaluation_noise/alpha`）和 4 张目标图｜重构图拼接 PNG；JSON 里的 `noise`/`alpha` 来自 checkpoint 的 clean 配置，据此区分匹配与非匹配条件。

## 匹配噪声重构评价（第十阶段）

训练预算与第七、九阶段保持一致：train 1000 样本、batch 2、epochs 2、默认 seed 11、lr 1e-4，只改变训练侧噪声条件；评价侧为 val 1000 样本、`--seed 11`、`--feature-std 0.268650`，与第九阶段完全相同，两组结果可直接比较。仅在核心档位 α=0.20、0.40、0.80 上训练按当前噪声条件拟合的解码器，3 噪声 × 3 档共 9 组；α=0.05、0.10 沿用第九阶段非匹配条件结果，并在汇总表里标注。

```powershell
python imagenet_reconstruction.py train --data data/imagenet/tiny-imagenet-200/train --noise gaussian --alpha 0.20 --feature-std 0.268650 --limit 1000 --batch-size 2 --epochs 2 --checkpoint artifacts/imagenet/reconstruction/decoder_match_gaussian_a0.200.pt
python imagenet_reconstruction.py evaluate --data data/imagenet/tiny-imagenet-200/val --noise gaussian --alpha 0.20 --feature-std 0.268650 --limit 1000 --batch-size 2 --seed 11 --checkpoint artifacts/imagenet/reconstruction/decoder_match_gaussian_a0.200.pt
```

checkpoint 的 `noise`/`alpha` 与评价侧 `evaluation_noise`/`evaluation_alpha` 一致即为匹配条件，据此与非匹配产物区分。产物命名 `decoder_match_{noise}_a{alpha}_eval_{noise}_a{alpha}_s11.json`；`.pt` 被 `.gitignore` 的 `artifacts/**/*.pt` 忽略，换机器需重训。`--seed` 固定 11 的理由同第九阶段，重构侧未做多种子，跨种子波动见第八阶段分类侧的 3 个种子。

## 第十一阶段：隐私、效用与额外开销

查看 [实验报告与三张图](artifacts/imagenet/tradeoff/report.md)、[全量对照表](artifacts/imagenet/tradeoff/summary.csv) 和 [通过筛选的对照表](artifacts/imagenet/tradeoff/eligible.csv)。第八阶段的 10000 张全量分类结果保留作独立参考。第十一阶段固定沿用第九、十阶段的 val 1000 张图，重新联合测量 Top-1 和重构指标。无噪 Top-1 为 24.70%，以跨噪声种子的平均 Top-1 至少 22.70% 为筛选条件。

在项目根目录运行。第一条需要 Tiny 验证集、第五阶段的 `feature_std.json`、官方分类权重，以及第七、十阶段的 10 个本地解码器 `.pt`。第二条可直接用仓库中的记录独立重绘，需 Matplotlib 和中文字体（如微软雅黑或 Noto Sans CJK SC）。

```powershell
python -u evaluate_tradeoff.py
python analyze_tradeoff.py
```

只重算 CSV 可用 `python analyze_tradeoff.py --no-plots`，仅依赖 Python 标准库。复跑会更新 `artifacts/imagenet/tradeoff/` 中的相应数据和图，书面报告记录本次实测，换设备或权重后需与新结果区分。模型权重未纳入 Git，缺失时按前述训练预算重建。

## 文件

- `prepare_tiny_imagenet.py`：压缩包校验与解压。
- `tiny_imagenet_data.py`：Tiny数据读取与ImageNet-1K标签映射。
- `imagenet_model.py`：官方权重加载及边云切分。
- `imagenet_noise.py`：三种特征扰动。
- `predict_imagenet.py`：单张图片预测（CLI），以及 `--serve` 交互式演示页面。
- `calibrate_feature_std.py`：第五阶段训练子集特征尺度校准，固定噪声尺度与配置。
- `evaluate_imagenet.py`：分类基线与加噪效用实验。
- `imagenet_reconstruction.py`：重构器训练与SSIM/PSNR评价。
- `evaluate_tradeoff.py`：固定样本、计时、联合评价和逐种子记录。
- `analyze_tradeoff.py`：核验记录、计算变化与跨种子波动、筛选配置及绘图。
