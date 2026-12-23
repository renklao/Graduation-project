# 边云协同图像分类：环境与 CIFAR-100

本项目使用 `D:\Conda\envs\bishe\python.exe`。前两阶段已经完成，无需重新安装或下载。第三阶段在同一个环境中训练并验证 ResNet-18。

## 在 Windows 终端复查

```powershell
Set-Location D:\bishe
conda run -n bishe --no-capture-output python prepare_data.py
```

也可在 Anaconda Prompt 中 `conda activate bishe` 后进入项目目录，运行 `python prepare_data.py`。在 IDE 中请选 `bishe` 的解释器，而非 base。

- `artifacts/check.json`：实际运行环境、各视图样本数、RGB 统计量与测试结果。
- `artifacts/fit_samples.png`：前 16 个拟合样本，按最邻近方式放大用于查看。
- `data/split.json`：固定的官方训练集下标（从 0 开始）、类别名称、随机种子、均值与标准差。后续实验请保留同一份划分。重复运行会核对现有记录，遇到不一致会中止。
- `data/cifar-100-python/`：官方格式数据。`data/cifar-100-python.tar.gz` 是本地缓存，已核对 torchvision 的 MD5 `eb9058c3a382ffc7106e4002c42a8d85`。本次下载来源为 `https://dataset.bj.bcebos.com/cifar/cifar-100-python.tar.gz`。已有数据优先本地复用；若解压数据和缓存同时缺失，准备脚本会尝试 torchvision 默认下载源。

## 数据接口

```python
import torch
from cifar_data import SEED, make_loaders, to_rgb

if __name__ == '__main__':
    torch.manual_seed(SEED)  # 固定主进程随机增强；划分种子始终为 42
    loaders = make_loaders(batch_size=128, num_workers=0)
    x, y = next(iter(loaders['train']))
    print(x.shape, y.shape)  # [128, 3, 32, 32], [128]
    x_fit, y_fit = next(iter(loaders['fit']))
    original = to_rgb(x_fit)  # [0, 1]；与拟合特征按顺序配对
```

| 入口 | 图片数 | 用途与预处理 |
| --- | ---: | --- |
| `train` | 45,000 | 分类训练；随机打乱、补边 4 像素后随机裁剪为 32×32、随机水平翻转 |
| `fit` | 45,000 | 与 train 是同一批样本，不重复计数；无增强，按编号提取特征 |
| `val` | 5,000 | 无增强；选择配置及验证 |
| `test` | 10,000 | 官方测试集，无增强；仅 `make_loaders(include_test=True)` 时加载，用于最终评估 |

官方训练集按类别分层，每类 450 张拟合、50 张验证。所有入口采用同一组 RGB 均值与总体标准差，只从未增强的拟合集计算。输入保持 32×32、float32，标签为 0–99 的 int64 细类编号。最后一批不丢弃，代码应使用实际批量大小。`num_workers=0` 适合 Windows 调试。若改为多进程，请保留上述入口保护。

验收会核对数据完整性、每类数量、划分互斥及覆盖、每个入口的首批数据、拟合集首批反归一化后的像素和标签，以及训练批次的 CUDA 卷积与反向传播。测试集只做格式与加载检查，不用于调参或训练。

## 第三阶段：训练与验证分类器

已训练的模型可以直接加载，不需要再训练。`classifier.py` 使用 CIFAR 专用 ResNet-18：首层 3×3、步长 1 卷积，取消最大池化，输出 100 类。32×32 输入在 `layer2` 的输出为 `[N, 128, 16, 16]`。单样本 FP32 特征为128 KiB；

```python
import torch
from classifier import load_classifier
from cifar_data import make_loaders

model = load_classifier(device='cuda')  # 默认加载 best.pt，处于 eval 模式
images, labels = next(iter(make_loaders()['val']))
with torch.inference_mode():
    logits = model(images.cuda())
    predictions = logits.argmax(dim=1)
```

在 `D:\bishe` 下使用 PowerShell：

```powershell
# 使用原始 val DataLoader 重新评估当前最佳权重，并生成曲线（不会训练）
conda run -n bishe --no-capture-output python evaluate.py

# 从头开启新一轮实验时指定单独目录；不会覆盖当前最优模型
conda run -n bishe --no-capture-output python train.py --out artifacts/resnet18_cifar_run02
# 若中断，用相同配置续训
conda run -n bishe --no-capture-output python train.py --out artifacts/resnet18_cifar_run02 --resume
# 新实验完成后独立复核
conda run -n bishe --no-capture-output python evaluate.py --out artifacts/resnet18_cifar_run02```

- `train.py` 默认从头训练 200 轮，批量 128，随机种子 42，交叉熵损失，SGD（Nesterov 动量 0.9、权重衰减 0.0005）。前 5 轮线性预热至 0.1，此后余弦下降到 0.001。训练使用 BF16 混合精度（硬件支持时），验证使用 FP32。不会加载预训练权重，不使用测试集。
- 复用 `split.json` 和第二阶段的数据集，在 GPU 缓存原始训练图像，按批实现相同的补零随机裁剪、水平翻转和归一化。每轮随机种子为 `seed + epoch`，按样本数加权汇总，包含尾批。续训恢复参数、动量和训练历史，按轮次确定学习率与随机序列；不保证不同硬件间逐位一致。`--stop-after 1` 可用于只先跑第 1 轮而不改变总计划。
- `artifacts/resnet18_cifar/best.pt`：CIFAR 优化版验证 Top-1 最高的模型（78.98%，第180轮），若并列取最早轮次；`last.pt`：第200轮完整模型、优化器和历史，仅用于恢复。`validation.json` 记录独立复核结果，`curves.png` 是优化版训练曲线。`config.json` 记录运行参数，`history.csv` 按轮记录训练、验证、学习率及耗时，Top-1 单位为百分比。训练指标在随机增强和参数更新过程中累计，不等同于固定权重下测得的拟合准确率。
- `evaluate.py` 复核最佳权重与记录一致性，并使用第二阶段未增强的完整验证集重新计算准确率和损失，结果写入 `validation.json`。`curves.png` 为两张训练曲线，中文字体使用本机 Windows 的微软雅黑。此处准确率仅为验证结果，不能代替后续测试集结果。





## 单张图片分类可视化

在 `bishe` 环境从 PowerShell 运行：

```powershell
# 弹出窗口手动选择图片
conda run -n bishe --no-capture-output python predict_image.py

# 或直接指定路径
conda run -n bishe --no-capture-output python predict_image.py --image "C:\Users\31293\Pictures\your-image.jpg"
```

结果写入 `artifacts/predictions/`，每张图会生成包含原图、Top-1、Top-5候选及 softmax 分数的 PNG，以及相应 JSON。模型是 CIFAR-100 分类器，只能在其100个类别中选择；建议用 CIFAR-100 风格的32×32小图观察演示，不要把任意互联网图片上的高 softmax 分数解读为可靠判断。输入会直接缩放为32×32，长宽比不一致的图像会变形；展示面板仍保留原图比例。
