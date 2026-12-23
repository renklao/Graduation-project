"""独立加载最佳分类器，用原始 DataLoader 复核验证集指标、绘制训练曲线。"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
import torch
from torch.nn import functional as F

from cifar_data import make_loaders
from classifier import RUN, check_shapes, load_classifier


def plot(history, best, path):
    scale = 2
    canvas = Image.new('RGB', (1360 * scale, 650 * scale), '#ffffff')
    draw = ImageDraw.Draw(canvas)
    ink, muted, train, val = '#11263a', '#546679', '#3464c8', '#008472'
    fontdir = Path('C:/Windows/Fonts')

    def text(x, y, content, size=16, color=ink, anchor='lm', bold=False):
        name = 'msyhbd.ttc' if bold else 'msyh.ttc'
        font = ImageFont.truetype(str(fontdir / name), size * scale)
        draw.text((x * scale, y * scale), content, fill=color, font=font, anchor=anchor)

    def line(points, color, width=1):
        draw.line([(round(x * scale), round(y * scale)) for x, y in points],
                  fill=color, width=round(width * scale), joint='curve')

    n = len(history)
    text(48, 48, 'ResNet-18  /  CIFAR-100 分类训练', 30, bold=True)
    text(48, 98, f'最佳验证准确率 {best["val_top1"]:.2f}%    ·    第 {int(best["epoch"])} 轮    ·    共 {n} 轮', 19, val, bold=True)
    for x, color, label in [(1050, train, '训练集'), (1190, val, '验证集')]:
        line([(x, 83), (x + 36, 83)], color, 3)
        text(x + 46, 83, label, 17)
    line([(48, 133), (1312, 133)], '#dce5eb')
    for left, key, title in [(92, 'top1', 'Top-1 准确率（%）'), (752, 'loss', '交叉熵损失')]:
        text(left - 44, 175, title, 21, bold=True)
        right, top, bottom = left + 545, 222, 533
        ceiling = 100 if key == 'top1' else max(5, math.ceil(max(max(r['train_loss'], r['val_loss']) for r in history)))
        def xy(epoch, value):
            return (left + (epoch - 1) / max(n - 1, 1) * (right - left),
                    bottom - value / ceiling * (bottom - top))
        for i in range(6):
            v = i * ceiling / 5
            _, y = xy(1, v)
            line([(left, y), (right, y)], '#dfe7ee')
            text(left - 14, y, f'{v:g}', 15, muted, 'rm')
        ticks = sorted(set([1, n] + [round(n * i / 4) for i in range(1, 4) if n >= 5]))
        for epoch in ticks:
            x, _ = xy(epoch, 0)
            text(x, bottom + 23, str(epoch), 15, muted, 'mm')
        text((left + right) / 2, bottom + 53, '训练轮次', 16, muted, 'mm')
        for name, color in [('train', train), ('val', val)]:
            line([xy(r['epoch'], r[f'{name}_{key}']) for r in history], color, 2.6)
        x, y = xy(best['epoch'], best['val_' + key])
        draw.ellipse(((x-6)*scale, (y-6)*scale, (x+6)*scale, (y+6)*scale),
                     fill=val, outline='white', width=2*scale)
    text(48, 625, '圆点标出验证准确率最高的轮次。训练集使用随机裁剪和水平翻转，验证集不做随机增强。', 15, muted)
    canvas.save(path)


@torch.inference_mode()
def verify(out):
    with (out / 'history.csv').open(encoding='utf-8', newline='') as f:
        history = [{k: float(v) for k, v in row.items()} for row in csv.DictReader(f)]
    config = json.loads((out / 'config.json').read_text(encoding='utf-8'))
    if [r['epoch'] for r in history] != list(range(1, config['epochs'] + 1)):
        raise ValueError('历史记录不完整，请先完成训练')
    best = max(history, key=lambda row: row['val_top1'])
    weights = out / 'best.pt'
    saved = torch.load(weights, map_location='cpu', weights_only=True)
    if saved['config'] != config or saved['metrics'] != best:
        raise ValueError('权重与历史记录不一致')
    del saved
    model = load_classifier(weights, 'cuda').to(memory_format=torch.channels_last)
    loader = make_loaders(batch_size=config['batch_size'])['val']
    correct, count, loss_sum = 0, 0, 0.
    for images, labels in loader:
        images = images.cuda(memory_format=torch.channels_last)
        labels = labels.cuda()
        if not count:
            check_shapes(model, images[:1])
            check_shapes(model, images)
        logits = model(images)
        correct += (logits.argmax(1) == labels).sum().item()
        loss_sum += F.cross_entropy(logits, labels, reduction='sum').item()
        count += len(labels)
    acc, loss = 100 * correct / count, loss_sum / count
    if count != 5000 or acc != best['val_top1'] or not math.isclose(loss, best['val_loss'], abs_tol=1e-5):
        raise ValueError(f'独立验证未通过：{correct}/{count}, loss={loss}, expected={best}')
    report = dict(epochs=len(history), best_epoch=int(best['epoch']), val_top1=acc,
                  correct=correct, count=count, val_loss=loss, layer2_shape=[128, 16, 16],
                  output_classes=100, test_used=False, last_epoch=history[-1],
                  weights_sha256=hashlib.sha256(weights.read_bytes()).hexdigest())
    plot(history, best, out / 'curves.png')
    result = json.dumps(report, indent=2)
    (out / 'validation.json').write_text(result, encoding='utf-8')
    print(result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=RUN)
    verify(parser.parse_args().out)

