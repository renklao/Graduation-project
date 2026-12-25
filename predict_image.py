"""
conda run -n bishe --no-capture-output python predict_image.py --serve
# 自动开浏览器；Ctrl+C 停止
# 可选：--port 9000、--no-open（不自动开浏览器）
# 服务跑在 http://127.0.0.1:8765/
"""

"""选择一张图片，用 CIFAR-100 最佳分类器预测并生成可视化结果。"""
import argparse
import base64
import html
import io
import json
import threading
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont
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


W, H, S = 1100, 720, 2  # 逻辑尺寸与 2× 超采样，最后缩放以获得平滑的边缘和文字
BG_TOP, BG_BOTTOM = '#eef3fa', '#dfe8f4'
INK, MUTED = '#12243a', '#63758a'
TEAL, TEAL_LIGHT = '#0b877b', '#26c3a6'
BLUE, BLUE_LIGHT = '#3464c8', '#7aaee8'
TRACK, LINE, PANEL = '#e9eef5', '#e6edf5', '#f5f8fc'


def _rgb(color):
    return tuple(int(color[i:i + 2], 16) for i in (1, 3, 5))


def _gradient(size, start, end, horizontal=False):
    """线性渐变 RGBA 图，用于背景、Top-1 结果卡和进度条。"""
    w, h = size
    a, b = _rgb(start), _rgb(end)
    length = w if horizontal else h
    img = Image.new('RGB', size)
    draw = ImageDraw.Draw(img)
    for i in range(length):
        t = i / max(length - 1, 1)
        color = tuple(round(x + (y - x) * t) for x, y in zip(a, b))
        draw.line([(i, 0), (i, h)] if horizontal else [(0, i), (w, i)], fill=color)
    return img.convert('RGBA')


def _shadow(canvas, box, radius, blur=18, alpha=60):
    """在 RGBA 画布上叠加模糊阴影，box/radius/blur 均为像素单位。"""
    layer = Image.new('RGBA', canvas.size, (0, 0, 0, 0))
    ImageDraw.Draw(layer).rounded_rectangle(box, radius=radius, fill=(20, 42, 72, alpha))
    canvas.alpha_composite(layer.filter(ImageFilter.GaussianBlur(blur)))


def _paste_rounded(canvas, img, xy, radius):
    """按圆角遮罩把图片合成到画布，避免 paste 破坏 RGBA 的 alpha 通道。"""
    layer = Image.new('RGBA', canvas.size, (0, 0, 0, 0))
    layer.paste(img.convert('RGBA'), xy)
    mask = Image.new('L', canvas.size, 0)
    ImageDraw.Draw(mask).rounded_rectangle(
        (xy[0], xy[1], xy[0] + img.width - 1, xy[1] + img.height - 1),
        radius=radius, fill=255)
    layer.putalpha(mask)
    canvas.alpha_composite(layer)


def render(source, classes, predictions, output):
    def box(*values):
        return tuple(round(v * S) for v in values)

    canvas = Image.new('RGBA', (W * S, H * S), (0, 0, 0, 0))
    canvas.alpha_composite(_gradient((W * S, H * S), BG_TOP, BG_BOTTOM))
    draw = ImageDraw.Draw(canvas, 'RGBA')

    def text(x, y, content, size=16, color=INK, anchor='lm', bold=False):
        draw.text((x * S, y * S), content, font=get_font(round(size * S), bold),
                  fill=_rgb(color) + (255,), anchor=anchor)

    def rect(coords, radius, fill, outline=None, width=1):
        draw.rounded_rectangle(box(*coords), radius=round(radius * S),
                               fill=_rgb(fill) + (255,),
                               outline=_rgb(outline) + (255,) if outline else None,
                               width=round(width * S))

    def line(points, color, width=1):
        draw.line([(x * S, y * S) for x, y in points], fill=_rgb(color) + (255,),
                  width=round(width * S), joint='curve')

    # 主卡片与柔和投影
    _shadow(canvas, box(24, 30, 1076, 700), 28 * S, blur=20 * S, alpha=55)
    rect((24, 24, 1076, 696), 28, '#ffffff')
    _paste_rounded(canvas, _gradient((64 * S, 4 * S), TEAL, BLUE, horizontal=True),
                   (60 * S, 44 * S), 2 * S)

    # 标题区
    rect((60, 60, 218, 90), 15, '#12304e')
    text(139, 75, 'CIFAR-100 · DEMO', 13, '#ffffff', 'mm', True)
    text(60, 120, '图像分类结果', 34, INK, 'lm', True)
    text(60, 154, '模型输入会缩放为 32×32 RGB，并使用训练集统计量标准化', 16, MUTED)
    text(1040, 120, 'RESNET-18  ·  100 CLASSES', 14, MUTED, 'rm', True)
    line([(60, 178), (1040, 178)], LINE, 1.5)

    # 左侧：输入图片预览卡
    _shadow(canvas, box(60, 202, 500, 636), 20 * S, blur=14 * S, alpha=32)
    rect((60, 200, 500, 632), 20, PANEL, LINE, 1.5)
    preview = Image.new('RGB', (400 * S, 340 * S), '#e8eef6')
    thumb = source.copy()
    scale = min(400 / source.width, 340 / source.height)
    size = (max(1, round(source.width * scale * S)), max(1, round(source.height * scale * S)))
    resampling = Image.Resampling.NEAREST if max(source.size) <= 128 else Image.Resampling.LANCZOS
    thumb = thumb.resize(size, resampling)
    preview.paste(thumb, ((preview.width - thumb.width) // 2, (preview.height - thumb.height) // 2))
    _paste_rounded(canvas, preview, (80 * S, 218 * S), 14 * S)
    text(280, 606, '输入图片预览', 16, MUTED, 'mm')

    # 右上：Top-1 高亮结果卡
    rect((540, 208, 546, 236), 3, TEAL)
    text(560, 222, '预测结果', 20, INK, 'lm', True)
    _shadow(canvas, box(540, 246, 1040, 364), 20 * S, blur=14 * S, alpha=48)
    _paste_rounded(canvas, _gradient((500 * S, 118 * S), '#102b46', '#0b7d74', horizontal=True),
                   (540 * S, 242 * S), 20 * S)
    name, probability, index = predictions[0]
    text(568, 270, 'TOP-1 预测', 13, '#8fd8cc', 'lm', True)
    text(566, 306, name, 40, '#ffffff', 'lm', True)
    text(1012, 292, f'{probability:.1%}', 34, '#ffffff', 'rm', True)
    text(1012, 330, '置信度', 13, '#a9d8d2', 'rm')

    # 右下：Top-5 候选与渐变进度条
    text(540, 392, 'Top-5 候选', 20, INK, 'lm', True)
    line([(666, 392), (1040, 392)], LINE, 1.5)
    bar_x0, bar_x1, bar_h = 730, 950, 12
    for row, (label, prob, _) in enumerate(predictions):
        y = 428 + row * 47
        first = row == 0
        rect((540, y - 12, 566, y + 12), 12, TEAL if first else '#eef3fa')
        text(553, y, str(row + 1), 13, '#ffffff' if first else '#4b6380', 'mm', True)
        text(578, y, label, 17, INK if first else '#263a50', 'lm', first)
        rect((bar_x0, y - bar_h / 2, bar_x1, y + bar_h / 2), bar_h / 2, TRACK)
        fill_w = max(4, round((bar_x1 - bar_x0) * min(prob, 1.0)))
        grad = _gradient((fill_w * S, bar_h * S),
                         TEAL if first else BLUE, TEAL_LIGHT if first else BLUE_LIGHT, horizontal=True)
        _paste_rounded(canvas, grad, (bar_x0 * S, round((y - bar_h / 2) * S)), round(bar_h / 2 * S))
        text(964, y, f'{prob:.1%}', 15, TEAL if first else MUTED, 'lm', True)

    # 底部说明条
    rect((60, 652, 1040, 690), 12, '#f2f6fb')
    draw.ellipse(box(78, 665, 88, 675), fill=_rgb(TEAL) + (255,))
    text(100, 671, '仅在 CIFAR-100 的 100 个类别中选择；非该数据集风格的图片结果可能不可靠。', 14, MUTED)

    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.convert('RGB').resize((W, H), Image.Resampling.LANCZOS).save(output)


HTML_NOTICE = '仅在 CIFAR-100 的 100 个类别中选择；非该数据集风格的图片结果可能不可靠。'

HTML_CSS = """
:root {
  --ink:#12243a; --muted:#63758a; --teal:#0b877b; --blue:#3464c8;
  --line:#e6edf5; --track:#e9eef5;
}
* { box-sizing:border-box; }
body {
  margin:0; padding:48px 24px; min-height:100vh; color:var(--ink);
  background:linear-gradient(160deg,#eef3fa 0%,#dfe8f4 100%);
  font-family:"Microsoft YaHei","PingFang SC","Segoe UI",system-ui,-apple-system,sans-serif;
  -webkit-font-smoothing:antialiased;
}
.card {
  max-width:1080px; margin:0 auto; background:#fff; border-radius:28px;
  box-shadow:0 24px 64px rgba(20,42,72,.14); overflow:hidden;
  animation:rise .45s ease-out both;
}
@keyframes rise { from { opacity:0; transform:translateY(12px); } to { opacity:1; transform:none; } }
.accent { width:64px; height:4px; margin-left:60px; border-radius:0 0 4px 4px;
  background:linear-gradient(90deg,var(--teal),var(--blue)); }
header { display:flex; align-items:flex-start; justify-content:space-between; gap:24px;
  padding:34px 60px 26px; }
.badge { display:inline-block; padding:7px 16px; border-radius:15px; background:#12304e;
  color:#fff; font-size:13px; font-weight:700; letter-spacing:.4px; }
h1 { margin:18px 0 6px; font-size:34px; letter-spacing:-.5px; }
.sub { margin:0; color:var(--muted); font-size:15px; }
.arch { flex:none; margin-top:52px; color:var(--muted); font-size:14px;
  font-weight:700; letter-spacing:.6px; }
hr { border:0; border-top:1px solid var(--line); margin:0 60px; }
.grid { display:grid; grid-template-columns:minmax(0,.86fr) minmax(0,1.14fr);
  gap:36px; padding:34px 60px; }
.frame { background:#f5f8fc; border:1px solid var(--line); border-radius:20px;
  padding:20px; display:flex; align-items:center; justify-content:center; min-height:340px; }
.frame img { max-width:100%; max-height:340px; border-radius:14px; display:block; }
.caption { text-align:center; color:var(--muted); font-size:15px; margin-top:16px; }
h2 { margin:0 0 18px; font-size:20px; padding-left:14px;
  border-left:6px solid var(--teal); line-height:1.1; }
.hero { display:flex; align-items:center; justify-content:space-between; gap:20px;
  padding:24px 28px; border-radius:20px; color:#fff;
  background:linear-gradient(105deg,#102b46,#0b7d74);
  box-shadow:0 12px 28px rgba(11,125,116,.22); }
.kicker { font-size:13px; font-weight:700; color:#8fd8cc; letter-spacing:.8px; }
.hero-name { font-size:40px; font-weight:700; margin-top:6px; letter-spacing:-.5px; }
.hero-prob { font-size:34px; font-weight:700; white-space:nowrap; text-align:right; }
.hero-prob small { display:block; font-size:13px; font-weight:400; color:#a9d8d2; }
h3 { margin:28px 0 14px; font-size:20px; display:flex; align-items:center; gap:18px; }
h3::after { content:""; flex:1; height:1px; background:var(--line); }
.ranks { list-style:none; margin:0; padding:0; }
.ranks li { display:grid; grid-template-columns:26px minmax(90px,1fr) minmax(100px,220px) 56px;
  gap:14px; align-items:center; padding:9px 0; }
.rank { width:24px; height:24px; border-radius:12px; background:#eef3fa; color:#4b6380;
  font-size:13px; font-weight:700; display:flex; align-items:center; justify-content:center; }
.rank.first { background:var(--teal); color:#fff; }
.label { font-size:16px; color:#263a50; }
.label.strong { font-weight:700; color:var(--ink); }
.track { height:12px; border-radius:6px; background:var(--track); overflow:hidden; }
.fill { display:block; height:100%; width:var(--w); border-radius:6px;
  background:linear-gradient(90deg,var(--blue),#7aaee8);
  animation:grow .9s cubic-bezier(.2,.8,.2,1) both; }
.fill.teal { background:linear-gradient(90deg,var(--teal),#26c3a6); }
@keyframes grow { from { width:0; } to { width:var(--w); } }
.pct { font-size:15px; color:var(--muted); text-align:right; }
.pct.strong { color:var(--teal); font-weight:700; }
.meta { margin:0 60px 20px; padding:18px 22px; border-radius:14px; background:#f5f8fc;
  display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:10px 28px; }
.meta div { display:flex; gap:12px; font-size:14px; min-width:0; }
.meta span { color:var(--muted); flex:none; width:72px; }
.meta strong { font-weight:600; color:#263a50; overflow-wrap:anywhere; }
.notice { margin:0 60px; padding:14px 22px 14px 42px; border-radius:12px;
  background:#f2f6fb; color:var(--muted); font-size:14px; position:relative; }
.notice::before { content:""; position:absolute; left:22px; top:50%; width:9px; height:9px;
  margin-top:-4px; border-radius:50%; background:var(--teal); }
footer { padding:20px 60px 28px; color:#8a9bb0; font-size:13px; }
@media (max-width:860px) {
  body { padding:20px 12px; }
  header, .grid, .notice, footer { padding-left:28px; padding-right:28px; }
  hr { margin:0 28px; }
  .grid { grid-template-columns:1fr; gap:28px; }
  .arch { display:none; }
  .meta { grid-template-columns:1fr; margin-left:28px; margin-right:28px; }
}
@media (max-width:520px) {
  .ranks li { grid-template-columns:26px 1fr 56px; }
  .track { display:none; }
  .hero-name { font-size:30px; }
  .hero-prob { font-size:26px; }
  h1 { font-size:28px; }
}
"""


def _inline_image(source, max_side=440):
    """把预览图编码为 data URI，报告页因此不依赖任何外部文件。"""
    scale = min(1.0, max_side / max(source.size))
    size = (max(1, round(source.width * scale)), max(1, round(source.height * scale)))
    resampling = Image.Resampling.NEAREST if max(source.size) <= 128 else Image.Resampling.LANCZOS
    thumb = source.resize(size, resampling)
    buf = io.BytesIO()
    if max(source.size) <= 128:
        mime, fmt, options = 'image/png', 'PNG', {}
    else:
        mime, fmt, options = 'image/jpeg', 'JPEG', dict(quality=88)
    thumb.save(buf, format=fmt, **options)
    return mime, base64.b64encode(buf.getvalue()).decode('ascii')


def render_html(source, predictions, output, result):
    """生成自包含 HTML 报告：样式与图片全部内嵌，双击即可查看。"""
    esc = html.escape
    mime, data = _inline_image(source)
    rows = []
    for i, (name, prob, _) in enumerate(predictions):
        first = i == 0
        rows.append(
            f'<li style="--w:{prob:.3%}">'
            f'<span class="rank{" first" if first else ""}">{i + 1}</span>'
            f'<span class="label{" strong" if first else ""}">{esc(name)}</span>'
            f'<span class="track"><span class="fill{" teal" if first else ""}"></span></span>'
            f'<span class="pct{" strong" if first else ""}">{prob:.1%}</span>'
            '</li>'
        )
    ranks = '\n'.join(rows)
    top_name, top_prob, _ = predictions[0]
    meta = [('模型', result['model']), ('计算设备', result['device']),
            ('模型输入', ' × '.join(map(str, result['input_resize']))),
            ('原始尺寸', f'{source.width} × {source.height}'),
            ('图片路径', result['image'])]
    meta_html = '\n'.join(
        f'<div><span>{esc(k)}</span><strong>{esc(str(v))}</strong></div>' for k, v in meta)
    document = f'''<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>CIFAR-100 图像分类结果 · {esc(top_name)}</title>
<style>{HTML_CSS}</style>
</head>
<body>
<main class="card">
  <div class="accent"></div>
  <header>
    <div>
      <span class="badge">CIFAR-100 · DEMO</span>
      <h1>图像分类结果</h1>
      <p class="sub">模型输入会缩放为 32×32 RGB，并使用训练集统计量标准化</p>
    </div>
    <span class="arch">RESNET-18 · 100 CLASSES</span>
  </header>
  <hr>
  <div class="grid">
    <section>
      <div class="frame"><img src="data:{mime};base64,{data}" alt="输入图片预览"></div>
      <div class="caption">输入图片预览</div>
    </section>
    <section>
      <h2>预测结果</h2>
      <div class="hero">
        <div>
          <div class="kicker">TOP-1 预测</div>
          <div class="hero-name">{esc(top_name)}</div>
        </div>
        <div class="hero-prob">{top_prob:.1%}<small>置信度</small></div>
      </div>
      <h3>Top-{len(predictions)} 候选</h3>
      <ol class="ranks">
{ranks}
      </ol>
    </section>
  </div>
  <div class="meta">
{meta_html}
  </div>
  <div class="notice">{esc(HTML_NOTICE)}</div>
  <footer>同目录结果文件：{esc(output.stem)}.png · {esc(output.stem)}.json</footer>
</main>
</body>
</html>
'''
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(document, encoding='utf-8')


class Runtime:
    """加载一次分类器，供命令行模式与本地网页服务共用。"""

    def __init__(self):
        self.info = load_info()
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.model = load_classifier(device=self.device)
        self.mean = torch.tensor(self.info['mean']).view(3, 1, 1)
        self.std = torch.tensor(self.info['std']).view(3, 1, 1)
        self.lock = threading.Lock()

    def classify(self, source, topk=5):
        with self.lock:  # 同一时刻只跑一次推理，避免多线程争用同一份权重
            return self._infer(source, topk)

    @torch.inference_mode()
    def _infer(self, source, topk):
        tensor = TF.to_tensor(source.resize((32, 32), Image.Resampling.BICUBIC))
        tensor = ((tensor - self.mean) / self.std).unsqueeze(0).to(self.device)
        probability = self.model(tensor).float().softmax(dim=1)[0]
        values, indices = probability.topk(topk)
        return [(self.info['classes'][i], float(p), int(i))
                for p, i in zip(values.cpu(), indices.cpu())]


EXTRA_CSS = """
[hidden] { display:none !important; }
.drop { border:2px dashed #c7d6e6; border-radius:20px; background:#f5f8fc;
  padding:38px 24px; text-align:center; cursor:pointer; transition:.2s; }
.drop:hover, .drop.over { border-color:var(--teal); background:#eef8f6; transform:translateY(-2px); }
.drop svg { width:46px; height:46px; stroke:var(--teal); }
.drop p { margin:12px 0 6px; font-size:17px; font-weight:700; }
.drop small { color:var(--muted); font-size:13px; }
#preview { max-width:100%; max-height:340px; border-radius:14px; display:block; margin:0 auto; }
.actions { display:flex; align-items:center; justify-content:space-between; gap:16px; margin-top:12px; }
.status { min-height:22px; font-size:14px; color:var(--muted); }
.status.err { color:#c0392b; }
.status.ok { color:var(--teal); }
.status.busy { color:var(--blue); }
.status.busy::before { content:""; display:inline-block; width:12px; height:12px; margin-right:8px;
  border-radius:50%; border:2px solid #c7d6e6; border-top-color:var(--blue);
  animation:spin .7s linear infinite; vertical-align:-2px; }
@keyframes spin { to { transform:rotate(360deg); } }
button { border:0; border-radius:12px; padding:10px 20px; background:#12304e; color:#fff;
  font-size:14px; font-weight:700; cursor:pointer; white-space:nowrap; }
button:disabled { opacity:.45; cursor:default; }
"""

SERVE_JS = """
const drop = document.getElementById('drop');
const input = document.getElementById('file');
const frame = document.getElementById('frame');
const preview = document.getElementById('preview');
const filename = document.getElementById('filename');
const status = document.getElementById('status');
const again = document.getElementById('again');
const result = document.getElementById('result');
const placeholder = document.getElementById('placeholder');
const ranks = document.getElementById('ranks');
let current = null;

function setStatus(msg, kind) {
  status.textContent = msg || '';
  status.className = 'status' + (kind ? ' ' + kind : '');
}

function span(cls, text) {
  const el = document.createElement('span');
  el.className = cls;
  el.textContent = text;
  return el;
}

function readFile(file) {
  if (!file) return;
  if (!file.type || !file.type.startsWith('image/')) { setStatus('请选择图片文件', 'err'); return; }
  if (file.size > 12 * 1024 * 1024) { setStatus('图片过大（上限 12 MiB）', 'err'); return; }
  const reader = new FileReader();
  reader.onerror = () => setStatus('读取图片失败', 'err');
  reader.onload = () => {
    current = reader.result;
    preview.src = current;
    frame.hidden = false;
    filename.textContent = file.name + ' · ' + (file.size / 1024).toFixed(0) + ' KiB';
    predict();
  };
  reader.readAsDataURL(file);
}

function show(data) {
  document.getElementById('hero-name').textContent = data.prediction;
  document.getElementById('hero-prob').textContent = (data.confidence * 100).toFixed(1) + '%';
  document.getElementById('topk-title').textContent = 'Top-' + data.topk.length + ' 候选';
  ranks.replaceChildren();
  data.topk.forEach((item, i) => {
    const li = document.createElement('li');
    li.style.setProperty('--w', (item.confidence * 100).toFixed(3) + '%');
    li.appendChild(span('rank' + (i === 0 ? ' first' : ''), String(i + 1)));
    li.appendChild(span('label' + (i === 0 ? ' strong' : ''), item.class));
    const track = span('track', '');
    track.appendChild(span('fill' + (i === 0 ? ' teal' : ''), ''));
    li.appendChild(track);
    li.appendChild(span('pct' + (i === 0 ? ' strong' : ''), (item.confidence * 100).toFixed(1) + '%'));
    ranks.appendChild(li);
  });
  placeholder.hidden = true;
  result.hidden = false;
}

async function predict() {
  if (!current) return;
  setStatus('正在分类…', 'busy');
  again.disabled = true;
  try {
    const res = await fetch('/predict', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({image: current, topk: 5})
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || ('HTTP ' + res.status));
    show(data);
    setStatus('分类完成', 'ok');
  } catch (e) {
    setStatus('失败：' + e.message, 'err');
  } finally {
    again.disabled = false;
  }
}

drop.addEventListener('click', () => input.click());
input.addEventListener('change', () => readFile(input.files[0]));
['dragenter', 'dragover'].forEach(t => drop.addEventListener(t, e => {
  e.preventDefault(); drop.classList.add('over');
}));
['dragleave', 'drop'].forEach(t => drop.addEventListener(t, e => {
  e.preventDefault(); drop.classList.remove('over');
}));
drop.addEventListener('drop', e => readFile(e.dataTransfer.files[0]));
document.addEventListener('dragover', e => e.preventDefault());
document.addEventListener('drop', e => e.preventDefault());
document.addEventListener('paste', e => {
  const files = e.clipboardData && e.clipboardData.files;
  if (files && files.length) readFile(files[0]);
});
again.addEventListener('click', predict);
"""

SERVE_HTML = f'''<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>CIFAR-100 图像分类 · 本地拖放识别</title>
<style>{HTML_CSS}{EXTRA_CSS}</style>
</head>
<body>
<main class="card">
  <div class="accent"></div>
  <header>
    <div>
      <span class="badge">CIFAR-100 · DEMO</span>
      <h1>图像分类演示</h1>
      <p class="sub">拖入图片后由本地 PyTorch 服务完成推理，结果直接显示在本页</p>
    </div>
    <span class="arch">RESNET-18 · 100 CLASSES</span>
  </header>
  <hr>
  <div class="grid">
    <section>
      <div class="drop" id="drop">
        <svg viewBox="0 0 48 48" fill="none" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round">
          <path d="M24 32V10m0 0-8 8m8-8 8 8"/>
          <path d="M8 30v6a4 4 0 0 0 4 4h24a4 4 0 0 0 4-4v-6"/>
        </svg>
        <p>把图片拖到这里</p>
        <small>或点击选择 / Ctrl+V 粘贴 · 支持 PNG、JPG、WebP 等</small>
        <input type="file" id="file" accept="image/*" hidden>
      </div>
      <div class="frame" id="frame" hidden><img id="preview" alt="图片预览"></div>
      <div class="caption" id="filename">尚未选择图片</div>
      <div class="actions">
        <div class="status" id="status"></div>
        <button id="again" disabled>重新分类</button>
      </div>
    </section>
    <section>
      <h2>预测结果</h2>
      <div id="placeholder" class="notice">选择一张图片后，结果会显示在这里。</div>
      <div id="result" hidden>
        <div class="hero">
          <div>
            <div class="kicker">TOP-1 预测</div>
            <div class="hero-name" id="hero-name">--</div>
          </div>
          <div class="hero-prob"><span id="hero-prob">--</span><small>置信度</small></div>
        </div>
        <h3 id="topk-title">Top-5 候选</h3>
        <ol class="ranks" id="ranks"></ol>
      </div>
    </section>
  </div>
  <div class="notice">{HTML_NOTICE}</div>
  <footer>图片仅在本机 127.0.0.1 传输，不上传至任何外部服务。</footer>
</main>
<script>{SERVE_JS}</script>
</body>
</html>
'''


def serve(runtime, port=8765, open_browser=True):
    """本地网页服务：拖放图片 → 浏览器 POST base64 → 本地 PyTorch 推理 → 页面回显结果。"""
    import webbrowser
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    class Handler(BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'

        def log_message(self, fmt, *args):
            pass  # 静默，避免每次请求刷屏

        def _send(self, body, content_type, status=200):
            self.send_response(status)
            self.send_header('Content-Type', content_type)
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, status=200):
            self._send(json.dumps(obj, ensure_ascii=False).encode('utf-8'),
                       'application/json; charset=utf-8', status)

        def do_GET(self):
            if self.path.split('?')[0] in ('/', '/index.html'):
                self._send(SERVE_HTML.encode('utf-8'), 'text/html; charset=utf-8')
            else:
                self._json({'error': 'not found'}, 404)

        def do_POST(self):
            if self.path.split('?')[0] != '/predict':
                self._json({'error': 'not found'}, 404)
                return
            try:
                length = int(self.headers.get('Content-Length', 0))
                if not 0 < length <= 12 * 1024 * 1024:
                    raise ValueError('请求体过大或为空（上限 12 MiB）')
                payload = json.loads(self.rfile.read(length))
                data = payload['image']
                if data.startswith('data:'):
                    data = data.split(',', 1)[1]
                raw = base64.b64decode(data, validate=True)
                source = Image.open(io.BytesIO(raw)).convert('RGB')
                topk = int(payload.get('topk', 5))
                if not 1 <= topk <= 10:
                    raise ValueError('topk 需在 1–10 之间')
                predictions = runtime.classify(source, topk)
                self._json({
                    'prediction': predictions[0][0], 'confidence': predictions[0][1],
                    'size': [source.width, source.height],
                    'topk': [{'class': n, 'confidence': p, 'class_index': i}
                             for n, p, i in predictions],
                })
            except Exception as exc:
                self._json({'error': str(exc)}, 400)

    server = ThreadingHTTPServer(('127.0.0.1', port), Handler)
    url = f'http://127.0.0.1:{server.server_port}/'
    print(f'本地分类服务已启动：{url}\n把图片拖进页面即可分类；Ctrl+C 停止。', flush=True)
    if open_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print('\n服务已停止。', flush=True)
    finally:
        server.server_close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image', type=Path, help='图片路径；省略则打开文件选择窗口')
    parser.add_argument('--topk', type=int, default=5, choices=range(1, 11))
    parser.add_argument('--out', type=Path, default=OUT)
    parser.add_argument('--json', action='store_true', help='仍以 JSON 打印到控制台（供管道使用）')
    parser.add_argument('--serve', action='store_true', help='启动本地网页服务，在浏览器里拖放图片分类')
    parser.add_argument('--port', type=int, default=8765, help='网页服务端口，默认 8765')
    parser.add_argument('--no-open', action='store_true', help='启动服务时不自动打开浏览器')
    args = parser.parse_args()
    if args.serve:
        serve(Runtime(), args.port, not args.no_open)
        return
    image_path = args.image or choose_image()
    if not image_path.is_file():
        parser.error(f'找不到图片：{image_path}')
    runtime = Runtime()
    source = Image.open(image_path).convert('RGB')
    predictions = runtime.classify(source, args.topk)
    info, device = runtime.info, runtime.device

    args.out.mkdir(parents=True, exist_ok=True)
    output_image = args.out / f'{image_path.stem}_prediction.png'
    output_json = args.out / f'{image_path.stem}_prediction.json'
    output_html = args.out / f'{image_path.stem}_prediction.html'
    render(source, info['classes'], predictions, output_image)
    result = {
        'image': str(image_path.resolve()), 'model': 'CIFAR-100 CIFAR-ResNet-18',
        'device': device, 'input_resize': [32, 32],
        'prediction': predictions[0][0], 'confidence': predictions[0][1],
        'topk': [{'class': name, 'confidence': prob, 'class_index': idx}
                 for name, prob, idx in predictions],
        'warning': 'Confidence is softmax probability within the 100 CIFAR-100 classes, not an open-set confidence guarantee.',
        'visualization': str(output_image.resolve()),
        'report': str(output_html.resolve()),
    }
    render_html(source, predictions, output_html, result)
    output_json.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        top_line = '  |  '.join(f'{name} {prob:.1%}' for name, prob, _ in predictions)
        print('图像分类结果  ·  CIFAR-100 / CIFAR-ResNet-18')
        print(f'  输入     : {image_path.resolve()}')
        print(f'  Top-1    : {predictions[0][0]}  ({predictions[0][1]:.1%})')
        print(f'  Top-{len(predictions)}    : {top_line}')
        print(f'  网页报告 : {output_html.resolve()}')
        print(f'  可视化   : {output_image.resolve()}')
        print(f'  数据     : {output_json.resolve()}')


if __name__ == '__main__':
    main()

