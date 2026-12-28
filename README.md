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

默认输出 ImageNet-1K 全部 1000 类的 Top-k。添加 `--candidates 200` 可限定 Tiny 的 200 类。单图演示中分数仅在所选候选范围内归一化，类别编号仍为 ImageNet-1K 编号。输入若属于候选集之外，限定模式也会给出集合内的类别。

### 补充实验：限定 Tiny 200 类候选范围

主实验保留 1000 类 Top-1。补充实验在相同分类得分中只对 Tiny 对应的 200 列排序，无需训练或更换权重。全量 10000 张上，无噪 Top-1 分别为 23.24% 与 47.50%。见[实验报告](artifacts/imagenet/candidates/report.md)、[分类汇总](artifacts/imagenet/candidates/summary.csv)和[固定子集与重构对照](artifacts/imagenet/candidates/fixed_tradeoff.csv)。

```powershell
python -u evaluate_candidates.py
python plot_candidates.py
python -m unittest -v test_candidates
```

第一条读取 Tiny 验证集、第五阶段标定、第八阶段分类结果和 V2 联合评价记录，重新计算两种口径。脚本逐条核对旧版正确数和固定子集噪声后输出到 `artifacts/imagenet/candidates/`。使用原实验的 CUDA 环境复跑，换设备导致随机流或数值不同会触发核验失败。绘图只需汇总 CSV、Matplotlib 和中文字体。

### 交互式演示页面

在「分类候选范围」切换 1000 类和 200 类，或在页面地址后加 `?candidates=200` 直接打开限定模式。接口 `/api/predict` 接受数值字段 `candidates`，默认 1000。限定模式需要 `feature_std.json` 中的类别映射和 `imagenet_class_index.json`。

`predict_imagenet.py` 内置零额外依赖的本地Web服务（仅标准库 `http.server`，无需Flask/FastAPI）：

```powershell
python predict_imagenet.py --serve --port 8000
```

浏览器打开 `http://127.0.0.1:8000/`。支持图片拖拽/粘贴上传、切换三种噪声及 α/随机种子、对比clean与加噪后的Top-k、查看layer2中间特征伪彩热力图与传输量（FP32单样本392 KiB）。服务默认绑定 `127.0.0.1`，`--no-browser` 可禁止自动打开浏览器。

页面第 06 卡片并排显示模型输入、无噪基线、非匹配重构和匹配重构。点击图片可放大。无噪基线固定由 `decoder_clean.pt` 重构。云端分类、非匹配解码器与匹配解码器共享同一份受扰特征。各列 SSIM、PSNR 都以预处理后的 224×224 模型视图为参照，下方依次报告非匹配相对无噪、匹配相对无噪、匹配相对非匹配的差值。第 07 卡片列出当前版本的验证集统计，单图结果仅供演示。

默认启动时检查 V2 的 10 个权重文件和评价摘要。整套权重校验通过且比较表存在时使用 V2，否则沿用 V1。页面顶部显示实际版本。V1 展示第十阶段种子 11 的结果，V2 展示相同 1000 张验证图上三个噪声种子的均值。可用 `--decoder-version v1` 或 `--decoder-version v2` 指定版本。已启动的服务需要重新启动才能加载新的代码和权重。

- 本地有 `val_25.JPEG` 时可点击「用验证集样图体验四图对照」，自动使用通道高斯 α=0.40、种子 0 和定标尺度。也可以上传图片并点击「开始推理」。首次推理后修改参数会自动更新，清除或更换图片会同步清除旧结果。
- 「匹配档位」按钮切换 α=0.20、0.40、0.80 并恢复定标尺度。当前为无噪声时，点击档位会启用逐元素高斯。没有噪声时只显示输入与无噪基线。未训练的强度、权重缺失或自定义尺度与训练配置不符时，匹配列留空并说明原因。缺少无噪解码器时分类仍可使用。
- `/api/predict` 保留 `decoder=auto|clean|match` 及原有 `noisy` 字段。页面使用 `auto`，读取 `reconstruction.non_matched` 和 `reconstruction.matched` 的图像、SSIM 及 PSNR。缺失的结果为 `null`，原因见 `match_note`。CLI 预测不做重构。
- 使用 `python -m unittest -v test_predict_imagenet` 核查基线一致性、共享特征和本地匹配权重。需本地数据与权重。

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

## 重构器 V2 等预算重训

见[重训结果与样例](artifacts/imagenet/v2/report.md)、[新旧版本对照](artifacts/imagenet/v2/version_comparison.csv)及[训练曲线](artifacts/imagenet/v2/tradeoff/training.png)。第七至十一阶段原记录保留在 `artifacts/imagenet/`。V2 的训练与评价输出单独放在 `artifacts/imagenet/v2/`。V2 是训练版本，模型结构仍为 FeatureDecoder-v1。

```powershell
python -u train_reconstruction_v2.py
python -u evaluate_tradeoff.py --version v2
python analyze_tradeoff.py --version v2
python compare_reconstruction.py
python -m unittest -v test_predict_imagenet test_tradeoff
python predict_imagenet.py --serve --decoder-version v2
```

训练需要支持 BF16 的 CUDA 设备，本机使用 RTX 4060 Laptop GPU。按类别从 Tiny train 内抽取 25 张拟合、2 张留出，留出集排除 V1 训练图。每组独立初始化并按相同顺序训练 10 轮，每轮用同一组留出噪声计算平均 SSIM，取最高轮次。各组使用相同批量 16、Adam、L1 和余弦学习率计划。仅在训练时缓存半精度特征和 8 位 RGB 目标图，正式评价使用 FP32 重新提取特征。抽样清单、参数和每轮指标见 `v2/reconstruction/`。训练脚本会跳过同一计划已完成的组，中断的组从头开始。

正式评价仍使用第十一阶段的 1000 张验证图、批量 2 和噪声种子 11、22、33。比较脚本要求旧版的权重和评价记录也在本机，并核对两版样本、实际扰动均方值、分类正确数及权重摘要。若仅需 V2 的表格与图片，可跳过版本比较步骤。权重文件 `.pt` 由 Git 忽略，迁移时需另行复制或重训。不同设备与重复训练可能产生小幅差异。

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
