# 边云协同图像分类：ImageNet-1K预训练ResNet-18方案

当前主方案使用 torchvision 官方 `ResNet18_Weights.IMAGENET1K_V1`，不再训练分类器。分类模型冻结，在 `layer2` 输出处分为边缘端和云端；研究代码对中间特征加入逐元素高斯、逐元素拉普拉斯和通道共享高斯噪声，并比较Top-1准确率。CIFAR-100旧脚本与历史产物仍保留，避免丢失已有实验；当前ImageNet入口以本文件为准。

## 实验边界

- 模型：torchvision ResNet-18，ImageNet-1K V1官方权重，1000类。
- 预处理：直接使用对应权重对象的 `weights.transforms()`，不自行重复归一化。
- 切分：标准ResNet-18的 `layer2`，224×224预处理下特征为 `[N, 128, 28, 28]`，FP32单样本约392 KiB。程序会在启动时检查切分模型与完整模型logits一致。
- 噪声：`gaussian`、`laplace`、`channel_gaussian`；标准差按 `sigma = alpha * s`，其中`s`仅由独立拟合集特征估计。通道级噪声在每个样本的每个通道内共享空间噪声，不跨样本共享。
- 预训练权重下载：第一次调用模型时，torchvision会下载约45 MB权重；需要可访问PyTorch模型权重源，或预先将对应权重放入torch hub缓存。
- ImageNet数据集不随项目提供，也不会由脚本自动下载。请遵循数据集访问/许可要求，自行准备有标签的ImageNet-1K数据。模型推理只需要图片；论文准确率评价需要标签，重构评价还需要原图与特征配对。

## 数据目录

评价脚本使用 `torchvision.datasets.ImageFolder`。训练/拟合集与评价集必须分开，建议使用官方训练目录估计特征尺度，官方验证目录做独立评价。两边需要是1000个类别目录，类别目录名为官方WordNet synset ID（例如 `n01440764`）；ImageFolder按类别目录名排序建立标签映射。

```text
data/imagenet/
├── train/
│   ├── n01440764/*.JPEG
│   ├── n01443537/*.JPEG
│   └── ... 共1000个类别目录
└── val/
    ├── n01440764/*.JPEG
    ├── n01443537/*.JPEG
    └── ... 共1000个类别目录
```

如果手头的官方验证图片是平铺文件、没有类别目录，先按官方标注整理成上述结构；**不要把无标签测试图片的预测结果冒充准确率**。类别编号必须与ImageNet-1K synset顺序一致。建议正式实验前用少量人工核对的图片验证目录映射。

## 环境

项目原有 `bishe` 环境与依赖文件保留。先检查：

```powershell
Set-Location D:\bishe
conda run -n bishe --no-capture-output python -c "import torch, torchvision; print(torch.__version__, torchvision.__version__, torch.cuda.is_available())"
```

如当前环境无法启动或导入PyTorch，先修复原环境；不要直接覆盖/重建环境，以免影响已有权重和实验记录。

## 单张图片分类

```powershell
conda run -n bishe --no-capture-output python predict_imagenet.py "C:\path\to\photo.jpg" --topk 5
```

输出是ImageNet的1000类Top-k预测。softmax分数是模型分数，不应直接解释为校准后的真实概率。

## 分类效用加噪实验

先用较小子集验证流程；正式结果应使用预先固定、互不重叠的拟合集和独立评价集。

```powershell
conda run -n bishe --no-capture-output python evaluate_imagenet.py `
  --calibration data/imagenet/train `
  --evaluation data/imagenet/val `
  --calibration-limit 1000 `
  --evaluation-limit 1000 `
  --batch-size 16 `
  --workers 0 `
  --out artifacts/imagenet/pilot_classification.csv
```

通过预实验后，再按固定的样本清单扩大到正式规模，例如：

```powershell
conda run -n bishe --no-capture-output python evaluate_imagenet.py `
  --calibration data/imagenet/train `
  --evaluation data/imagenet/val `
  --calibration-limit 5000 `
  --evaluation-limit 10000 `
  --batch-size 16 `
  --workers 0 `
  --out artifacts/imagenet/classification.csv
```

默认比较alpha `0.05, 0.1, 0.2, 0.4, 0.8`，每种噪声三个随机种子。`--evaluation-limit` 当前取目录排序后的前N张，用于预实验；论文正式评价前应产生并保存固定随机、按类别分层的样本清单，不宜直接拿前N张作为代表性测试集。

产物：

- `classification.csv`：clean基线及各噪声、强度、种子的分类准确率。
- 同名 `.json`：权重版本、预处理、切分一致性检查、特征尺度及样本数。

## 重构隐私实验

`imagenet_reconstruction.py` 使用固定的官方分类器提取layer2特征，训练轻量解码器；训练目标是权重预处理后的224×224中心裁剪图（反归一化到[0,1]），因此报告中应明确SSIM比较的是模型实际看到的预处理视图，而非原始文件的完整尺寸。

先从 `classification.json` 读取 `feature_std_from_calibration`，把实际数值传给 `--feature-std`。以下 `<S>` 是占位符，不可原样输入。先用100–1000张、少量epoch做可行性试验：

```powershell
# 无噪声基线解码器
conda run -n bishe --no-capture-output python imagenet_reconstruction.py train `
  --data data/imagenet/train --noise clean --alpha 0 --feature-std <S> `
  --limit 1000 --batch-size 4 --epochs 2 `
  --checkpoint artifacts/imagenet/reconstruction/decoder_clean.pt

# 无噪声基线重构质量
conda run -n bishe --no-capture-output python imagenet_reconstruction.py evaluate `
  --data data/imagenet/val --noise clean --alpha 0 --feature-std <S> `
  --limit 1000 --batch-size 4 `
  --checkpoint artifacts/imagenet/reconstruction/decoder_clean.pt

# 同一个无噪声解码器在加噪特征上评估（噪声不匹配条件）
conda run -n bishe --no-capture-output python imagenet_reconstruction.py evaluate `
  --data data/imagenet/val --noise gaussian --alpha 0.2 --feature-std <S> `
  --limit 1000 --batch-size 4 `
  --checkpoint artifacts/imagenet/reconstruction/decoder_clean.pt

# 训练匹配条件解码器，再用独立验证数据评估（噪声匹配条件）
conda run -n bishe --no-capture-output python imagenet_reconstruction.py train `
  --data data/imagenet/train --noise gaussian --alpha 0.2 --feature-std <S> `
  --limit 1000 --batch-size 4 --epochs 2 `
  --checkpoint artifacts/imagenet/reconstruction/decoder_gaussian_a020.pt
conda run -n bishe --no-capture-output python imagenet_reconstruction.py evaluate `
  --data data/imagenet/val --noise gaussian --alpha 0.2 --feature-std <S> `
  --limit 1000 --batch-size 4 `
  --checkpoint artifacts/imagenet/reconstruction/decoder_gaussian_a020.pt
```

正式实验必须使用不重叠的训练/评价图片、固定样本清单和固定训练预算；匹配与非匹配解码器需保持训练样本量、模型容量和轮数一致。正式数据规模与轮数先依据试运行时长、显存和无噪声SSIM基线确定。脚本会写平均SSIM、PSNR及固定顺序的重构示例。
## 文件说明

- `imagenet_model.py`：官方预训练权重、边端/云端模块、切分一致性测试。
- `imagenet_noise.py`：三种特征扰动及可复现随机数生成。
- `predict_imagenet.py`：单张图Top-k预测。
- `evaluate_imagenet.py`：尺度拟合、基线和噪声分类效用评价。
- `imagenet_reconstruction.py`：无噪/匹配噪声解码器训练、匹配/不匹配重构评价与SSIM/PSNR。
- `classifier.py`、`cifar_data.py`、`train.py`、`evaluate.py`、`predict_image.py`：旧CIFAR-100阶段代码，暂保留作历史参考，不属于新的ImageNet主入口。

