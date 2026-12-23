"""在 GPU 上训练 CIFAR-100 ResNet-18；每轮完成后保存可恢复的快照。"""
import argparse
import csv
import json
import math
from pathlib import Path
import time

import torch
from torch.nn import functional as F

from cifar_data import SEED, load_info, make_loaders
from classifier import RUN, build_classifier, check_shapes, split_digest


def cache_images(loaders):
    # 复用第二阶段的样本编号和原始像素。以 uint8 常驻 GPU，避免每轮重复解码和传输。
    ds = loaders['fit'].dataset.dataset
    images = torch.as_tensor(ds.data, device='cuda').contiguous()
    labels = torch.tensor(ds.targets, device='cuda')
    fit, val = [torch.tensor(loaders[k].dataset.indices, device='cuda') for k in ('fit', 'val')]
    info = load_info()
    mean, std = [torch.tensor(info[k], device='cuda') for k in ('mean', 'std')]
    return images, labels, fit, val, mean, std


def inputs(images, idx, mean, std, augment):
    if augment:
        # 与 RandomCrop(32, padding=4) 和 RandomHorizontalFlip 等价，每张独立采样。
        shift = torch.randint(-4, 5, (2, len(idx), 1, 1), device=idx.device)
        axis = torch.arange(32, device=idx.device)
        flip = torch.rand((len(idx), 1, 1), device=idx.device) < .5
        x = shift[0] + torch.where(flip, 31 - axis, axis)
        y = shift[1] + axis[:, None]
        valid = (x >= 0) & (x < 32) & (y >= 0) & (y < 32)
        pixels = images[idx[:, None, None], y.clamp(0, 31), x.clamp(0, 31)]
        pixels.masked_fill_(~valid[..., None], 0)
    else:
        pixels = images[idx]
    return ((pixels.float() / 255 - mean) / std).permute(0, 3, 1, 2)


def run_epoch(model, data, batch_size, optimizer=None, amp=False):
    images, labels, fit, val, mean, std = data
    training = optimizer is not None
    model.train(training)
    order = fit[torch.randperm(len(fit), device=fit.device)] if training else val
    totals = torch.zeros(2, device=images.device, dtype=torch.float64)
    with torch.set_grad_enabled(training):
        for idx in order.split(batch_size):
            x = inputs(images, idx, mean, std, training)
            y = labels[idx]
            if training:
                optimizer.zero_grad(set_to_none=True)
            # 验证始终用 float32，只有训练采用 BF16 混合精度。
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=training and amp):
                logits = model(x)
                loss = F.cross_entropy(logits, y)
            if training:
                loss.backward()
                optimizer.step()
            totals[0] += loss.detach() * len(idx)
            totals[1] += (logits.detach().argmax(1) == y).sum()
    loss_sum, correct = totals.tolist()
    if not math.isfinite(loss_sum):
        raise FloatingPointError('非有限损失，保留上轮断点')
    return loss_sum / len(order), 100 * correct / len(order)


def lr_for(epoch, config):
    # 轮次从 1 开始，线性预热后余弦退火。只依赖总计划与当前轮次。
    n = config['epochs']
    warm = min(5, max(1, n // 10))
    if epoch <= warm:
        return config['lr'] * epoch / warm
    t = (epoch - warm) / (n - warm)
    return config['lr'] * (0.01 + 0.99 * (1 + math.cos(math.pi * t)) / 2)


def save_atomic(obj, path):
    tmp = path.with_suffix('.tmp')
    torch.save(obj, tmp)
    tmp.replace(path)


def publish(out, model, config, history):
    best = max(history, key=lambda r: r['val_top1'])
    if best is history[-1]:
        save_atomic(dict(model=model.state_dict(), config=config, metrics=best), out / 'best.pt')
    elif not (out / 'best.pt').exists():
        raise FileNotFoundError('缺少早期最佳权重，请恢复 best.pt')
    tmp = out / 'history.tmp'
    with tmp.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=history[0].keys())
        writer.writeheader()
        writer.writerows(history)
    tmp.replace(out / 'history.csv')
    return best


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=RUN)
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--lr', type=float, default=0.1)
    parser.add_argument('--seed', type=int, default=SEED)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--stop-after', type=int, help='本次运行到第几轮，保留原学习率计划')
    args = parser.parse_args()
    if args.epochs < 1 or args.lr <= 0 or args.batch_size < 2 or 45000 % args.batch_size == 1:
        parser.error('轮数与学习率必须为正，每批至少包含两张图像（含尾批）')
    if args.stop_after is not None and not 1 <= args.stop_after <= args.epochs:
        parser.error('--stop-after 超出训练计划')
    if not torch.cuda.is_available():
        raise RuntimeError('请在支持 CUDA 的 bishe 环境中运行')
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    last = out / 'last.pt'
    if not args.resume and any(out.iterdir()):
        parser.error('输出目录非空。继续训练请用 --resume，新实验请指定新的 --out。')
    config = dict(arch='cifar_resnet18_3x3_no_maxpool_v1', classes=100, epochs=args.epochs,
                  batch_size=args.batch_size, lr=args.lr, momentum=.9, weight_decay=5e-4,
                  seed=args.seed, split_sha256=split_digest(), bf16=torch.cuda.is_bf16_supported(),
                  torch_version=str(torch.__version__), device=torch.cuda.get_device_name())
    torch.manual_seed(args.seed)
    loaders = make_loaders(batch_size=args.batch_size)
    data = cache_images(loaders)
    # 避免切换为 GPU 批处理后，归一化和标签顺序与原有接口不一致。
    images, labels, _, val, mean, std = data
    ref_x, ref_y = next(iter(loaders['val']))
    idx = val[:len(ref_y)]
    torch.testing.assert_close(inputs(images, idx, mean, std, False), ref_x.cuda())
    torch.testing.assert_close(labels[idx], ref_y.cuda())
    model = build_classifier().to(device='cuda', memory_format=torch.channels_last)
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=config['momentum'],
                                weight_decay=config['weight_decay'], nesterov=True, foreach=True)
    history = []
    if args.resume:
        saved = torch.load(last, map_location='cpu', weights_only=True)
        if saved['config'] != config:
            raise ValueError('配置与断点不一致，请核对 config.json 并使用原始参数')
        model.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        history = saved['history']
        del saved
        publish(out, model, config, history)
    check_shapes(model, ref_x[:2].cuda())
    (out / 'config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
    print(f"{config['device']} | train={len(data[2])} val={len(val)} | start={len(history)+1} | {out}", flush=True)
    for epoch in range(len(history) + 1, (args.stop_after or args.epochs) + 1):
        # 按轮次固定 GPU 采样和增强序列，续训不需要重放已完成轮次。
        torch.manual_seed(args.seed + epoch)
        start = time.perf_counter()
        lr = lr_for(epoch, config)
        optimizer.param_groups[0]['lr'] = lr
        train_loss, train_acc = run_epoch(model, data, args.batch_size, optimizer, config['bf16'])
        val_loss, val_acc = run_epoch(model, data, args.batch_size)
        secs = time.perf_counter() - start
        history.append(dict(epoch=epoch, lr=lr, train_loss=train_loss, train_top1=train_acc,
                            val_loss=val_loss, val_top1=val_acc, seconds=round(secs, 3)))
        save_atomic(dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                         config=config, history=history), last)
        best = publish(out, model, config, history)
        print(f"{epoch:02}/{args.epochs} lr={lr:.5f} train={train_loss:.4f}/{train_acc:.2f}% "
              f"val={val_loss:.4f}/{val_acc:.2f}% best={best['val_top1']:.2f}% "
              f"({secs:.1f}s)", flush=True)


if __name__ == '__main__':
    main()



