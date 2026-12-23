"""选择一张图片，用 CIFAR-100 最佳分类器预测并生成可视化结果。"""
import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
import torch
from torchvision.transforms import functional as TF

from cifar_data import load_info
from classifier import load_classifier

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'artifacts' / 'predictions'


def choose_image():
    """未提供命令行路径时，弹出 Windows 图片选择窗口。"""
    try:
        import tkinter as tk
        from tkinter import filedialog
    except ImportError as exc:
        raise RuntimeError('当前 Python 没有 tkinter，请用 --image 指定图片路径') from exc
    window = tk.Tk()
    window.withdraw()
    window.attributes('-topmost', True)
    path = filedialog.askopenfilename(
        title='选择一张要分类的图片',
        filetypes=[('图片文件', '*.png *.jpg *.jpeg *.bmp *.webp *.tif *.tiff'), ('所有文件', '*.*')],
    )
    window.destroy()
    if not path:
        raise SystemExit('没有选择图片。')
    return Path(path)


def get_font(size, bold=False):
    candidates = ([r'C:\Windows\Fonts\msyhbd.ttc', r'C:\Windows\Fonts\msyh.ttc']
                  if bold else [r'C:\Windows\Fonts\msyh.ttc', r'C:\Windows\Fonts\arial.ttf'])
    for candidate in candidates:
        try:
            return ImageFont.truetype(candidate, size)
        except OSError:
            continue
    return ImageFont.load_default()


def render(source, classes, predictions, output):
    width, height = 1040, 660
    canvas = Image.new('RGB', (width, height), '#f4f7fb')
    draw = ImageDraw.Draw(canvas)
    draw.rounded_rectangle((22, 22, width - 22, height - 22), radius=24, fill='white', outline='#dce4ee', width=2)
    draw.text((52, 47), 'CIFAR-100 图片分类演示', font=get_font(32, True), fill='#12243a')
    draw.text((53, 94), '模型输入会缩放为 32×32 RGB，并使用训练集统计量标准化', font=get_font(17), fill='#63758a')

    thumb = source.copy()
    scale = min(420 / source.width, 420 / source.height)
    size = (max(1, round(source.width * scale)), max(1, round(source.height * scale)))
    resampling = Image.Resampling.NEAREST if max(source.size) <= 128 else Image.Resampling.LANCZOS
    thumb = thumb.resize(size, resampling)
    preview = Image.new('RGB', (440, 440), '#e8eef6')
    preview.paste(thumb, ((440 - thumb.width) // 2, (440 - thumb.height) // 2))
    canvas.paste(preview, (50, 160))
    draw.text((270, 615), '输入图片预览', font=get_font(17), fill='#53677e', anchor='mm')

    draw.text((540, 166), '预测结果', font=get_font(23, True), fill='#12243a')
    name, probability, index = predictions[0]
    draw.text((540, 216), name, font=get_font(42, True), fill='#087f72')
    draw.text((542, 275), f'Top-1 置信度：{probability:.1%}', font=get_font(19), fill='#42566d')
    draw.text((540, 328), 'Top-5 候选', font=get_font(20, True), fill='#12243a')
    bar_left, bar_width = 540, 240
    for row, (label, prob, _) in enumerate(predictions):
        y = 376 + row * 48
        draw.text((bar_left, y), f'{row + 1}. {label}', font=get_font(17), fill='#263a50', anchor='lm')
        x0, x1 = bar_left + 150, bar_left + 150 + bar_width
        draw.rounded_rectangle((x0, y - 8, x1, y + 8), radius=8, fill='#e8edf3')
        fill = max(2, int(bar_width * prob))
        draw.rounded_rectangle((x0, y - 8, x0 + fill, y + 8), radius=8, fill='#21a28f' if row == 0 else '#7aaee8')
        draw.text((x1 + 12, y), f'{prob:.1%}', font=get_font(15), fill='#63758a', anchor='lm')
    draw.text((52, 637), '仅在 CIFAR-100 的100个类别中选择；非该数据集风格的图片结果可能不可靠。',
              font=get_font(15), fill='#687b90')
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image', type=Path, help='图片路径；省略则打开文件选择窗口')
    parser.add_argument('--topk', type=int, default=5, choices=range(1, 11))
    parser.add_argument('--out', type=Path, default=OUT)
    args = parser.parse_args()
    image_path = args.image or choose_image()
    if not image_path.is_file():
        parser.error(f'找不到图片：{image_path}')
    source = Image.open(image_path).convert('RGB')
    info = load_info()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = load_classifier(device=device)
    tensor = TF.to_tensor(source.resize((32, 32), Image.Resampling.BICUBIC))
    mean = torch.tensor(info['mean']).view(3, 1, 1)
    std = torch.tensor(info['std']).view(3, 1, 1)
    tensor = ((tensor - mean) / std).unsqueeze(0).to(device)
    with torch.inference_mode():
        probability = model(tensor).float().softmax(dim=1)[0]
    values, indices = probability.topk(args.topk)
    predictions = [(info['classes'][i], float(p), int(i)) for p, i in zip(values.cpu(), indices.cpu())]

    args.out.mkdir(parents=True, exist_ok=True)
    output_image = args.out / f'{image_path.stem}_prediction.png'
    output_json = args.out / f'{image_path.stem}_prediction.json'
    render(source, info['classes'], predictions, output_image)
    result = {
        'image': str(image_path.resolve()), 'model': 'CIFAR-100 CIFAR-ResNet-18',
        'device': device, 'input_resize': [32, 32],
        'prediction': predictions[0][0], 'confidence': predictions[0][1],
        'topk': [{'class': name, 'confidence': prob, 'class_index': idx}
                 for name, prob, idx in predictions],
        'warning': 'Confidence is softmax probability within the 100 CIFAR-100 classes, not an open-set confidence guarantee.',
        'visualization': str(output_image.resolve()),
    }
    output_json.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()

