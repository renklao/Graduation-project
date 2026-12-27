"""单张图片 Top-k 分类：命令行预测 + 本地交互式 Web 演示页面。

用法（保持原有 CLI 兼容）::

    python predict_imagenet.py "C:\\path\\to\\photo.jpg" --topk 5

启动交互页面（零额外依赖，仅用标准库 http.server）::

    python predict_imagenet.py --serve --port 8000

页面围绕课题「边云协同 + 中间特征加噪」设计：可上传图片、调节噪声类型/强度、
对比 clean 与加噪后的 Top-k 结果，可视化 layer2 中间特征在加噪前后的变化，
并用第七/十阶段的重构器（非匹配 decoder_clean 或匹配 decoder_match_*）把
clean / 加噪特征复原成图像，直观看到隐私侧的变化；页面 07 卡片展示第十阶段匹配对照表。
"""
from __future__ import annotations

import argparse
import base64
import csv
import io
import json
import re
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import torch
from PIL import Image

from imagenet_model import ARCH, EXPECTED_FEATURE_SHAPE, SPLIT_LAYER, load_split_classifier
from imagenet_noise import NOISE_TYPES, add_feature_noise, make_generator
from imagenet_reconstruction import FeatureDecoder, batch_ssim, to_rgb

MAX_IMAGE_BYTES = 12 * 1024 * 1024
DEFAULT_FEATURE_STD = 1.0
RECON_DIR = Path("artifacts") / "imagenet" / "reconstruction"
DECODER_PATH = RECON_DIR / "decoder_clean.pt"
COMPARISON_CSV = Path("artifacts") / "imagenet" / "reconstruction_comparison.csv"
COMPARISON_JSON = Path("artifacts") / "imagenet" / "reconstruction_comparison.json"
MATCHED_DECODER_RE = re.compile(
    r"^decoder_match_(clean|gaussian|laplace|channel_gaussian)_a(\d+\.\d+)\.pt$")
NOISE_LABELS = {
    "clean": "无噪声 (clean 基线)",
    "gaussian": "逐元素高斯",
    "laplace": "逐元素拉普拉斯",
    "channel_gaussian": "通道共享高斯",
}


def _scan_matched_decoders() -> dict[tuple[str, float], Path]:
    """扫描第十阶段按噪声条件拟合的重构器，按 (噪声类型, α) 索引。"""
    found: dict[tuple[str, float], Path] = {}
    if not RECON_DIR.is_dir():
        return found
    for path in sorted(RECON_DIR.glob("decoder_match_*.pt")):
        matched = MATCHED_DECODER_RE.match(path.name)
        if matched:
            found[(matched.group(1), float(matched.group(2)))] = path
    return found


def _load_comparison() -> dict:
    """读取第十阶段汇总表与结论，供页面 07 卡片使用；产物缺失时给空结构。"""
    result: dict = {"available": False, "rows": [], "clean_baseline": None,
                    "findings": [], "privacy_claim_boundary": None}
    if not COMPARISON_CSV.is_file():
        return result
    rows, baseline = [], None
    try:
        with COMPARISON_CSV.open(encoding="utf-8-sig", newline="") as handle:
            for raw in csv.DictReader(handle):
                row = {
                    "noise": raw["noise_type"],
                    "alpha": float(raw["alpha"]),
                    "condition": raw["condition"],
                    "mean_ssim": float(raw["mean_ssim"]),
                    "mean_psnr_db": float(raw["mean_psnr_db"]),
                    "ssim_vs_clean": float(raw["ssim_vs_clean"]),
                    "ssim_gain_vs_nonmatched": (
                        float(raw["ssim_gain_vs_nonmatched"])
                        if raw.get("ssim_gain_vs_nonmatched") else None),
                }
                rows.append(row)
                if row["condition"] == "clean_baseline":
                    baseline = row
    except (OSError, ValueError, KeyError):
        return result
    if COMPARISON_JSON.is_file():
        try:
            meta = json.loads(COMPARISON_JSON.read_text(encoding="utf-8"))
            result["findings"] = meta.get("findings", [])
            result["privacy_claim_boundary"] = meta.get("privacy_claim_boundary")
        except (OSError, ValueError):
            pass
    result.update({"available": True, "rows": rows, "clean_baseline": baseline})
    return result


# --------------------------------------------------------------------------- #
# 推理核心
# --------------------------------------------------------------------------- #
class InferenceEngine:
    """持有切分模型，供 CLI 与 Web 服务共用；推理加锁避免并发 CUDA 冲突。"""

    def __init__(self, device: torch.device):
        self.device = device
        self.split = load_split_classifier(device)
        self.categories = self.split.categories
        self.lock = threading.Lock()
        self.decoder = None           # 兼容字段：第七阶段 clean 解码器（非匹配条件）
        self.decoder_path = None
        self.decoder_error = None
        self.matched_paths = _scan_matched_decoders()
        self.comparison = _load_comparison()
        self._decoder_cache: dict[str, FeatureDecoder] = {}
        self.decoder, clean_meta = self._get_decoder("clean")
        self.decoder_path = clean_meta.get("checkpoint")
        self.decoder_error = clean_meta.get("error")

    @staticmethod
    def _decoder_id(noise: str, alpha: float) -> str:
        return f"match:{noise}:{alpha:.3f}"

    def _get_decoder(self, key: str) -> tuple[FeatureDecoder | None, dict]:
        """按 key 懒加载并缓存解码器，返回 (模型, 元信息)；失败不抛异常。"""
        if key == "clean":
            path = DECODER_PATH
            meta = {"id": "clean", "label": "decoder_clean.pt（非匹配）",
                    "condition": "non_matched", "noise": "clean", "alpha": 0.0}
        else:
            _, noise, alpha_str = key.split(":")
            alpha = float(alpha_str)
            path = self.matched_paths.get((noise, alpha))
            meta = {"id": key,
                    "label": f"decoder_match_{noise}_a{alpha:.3f}.pt（匹配）",
                    "condition": "matched", "noise": noise, "alpha": alpha}
        if path is None or not path.is_file():
            return None, {**meta, "error": f"未找到解码器权重 {path or key}"}
        if key not in self._decoder_cache:
            try:
                checkpoint = torch.load(path, map_location="cpu", weights_only=True)
                if checkpoint.get("config", {}).get("decoder") != "FeatureDecoder-v1":
                    raise ValueError("解码器权重版本不匹配")
                decoder = FeatureDecoder().to(self.device)
                decoder.load_state_dict(checkpoint["model"])
                decoder.eval()
                self._decoder_cache[key] = decoder
            except Exception as exc:  # noqa: BLE001
                return None, {**meta, "error": f"解码器加载失败: {exc}"}
        return self._decoder_cache[key], {**meta, "checkpoint": str(path)}

    def _resolve_decoder(self, mode: str, noise: str,
                         alpha: float) -> tuple[FeatureDecoder | None, dict]:
        """auto 跟随当前噪声条件；match 强制匹配；clean 强制非匹配。

        匹配权重只在第十阶段核心档位存在，缺失时回落到 clean 并标注，不静默改结论。
        """
        if noise == "clean" or alpha == 0:
            return self._get_decoder("clean")
        key = self._decoder_id(noise, alpha)
        want_match = mode == "match" or (mode == "auto" and (noise, alpha) in self.matched_paths)
        if want_match:
            decoder, meta = self._get_decoder(key)
            if decoder is not None:
                return decoder, meta
            decoder, meta = self._get_decoder("clean")
            return decoder, {**meta, "fallback_from": key,
                            "error": "当前条件没有匹配重构器，已回落到非匹配解码器"}
        return self._get_decoder("clean")

    def _benchmark(self, noise: str, alpha: float, condition: str) -> dict | None:
        """取第十阶段 1000 样本统计，用于和页面单张演示的 SSIM 对照。"""
        for row in self.comparison["rows"]:
            if (row["noise"] == noise and abs(row["alpha"] - alpha) < 1e-6
                    and row["condition"] == condition):
                return row
        return None

    @staticmethod
    def _image_data_url(image: torch.Tensor) -> str:
        """把 [3,H,W] 的 [0,1] 张量编码成 PNG dataURL。"""
        arr = (image.clamp(0, 1).permute(1, 2, 0).float().cpu().numpy()
               * 255).round().clip(0, 255).astype(np.uint8)
        buf = io.BytesIO()
        Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
        return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

    def _topk(self, logits: torch.Tensor, topk: int) -> list[dict]:
        probs = logits.softmax(dim=0)
        k = min(topk, len(self.categories))
        scores, indices = probs.topk(k)
        return [
            {"rank": i, "index": int(idx), "label": self.categories[int(idx)],
             "score": float(score)}
            for i, (score, idx) in enumerate(zip(scores.tolist(), indices.tolist()), 1)
        ]

    @staticmethod
    def _decode_image(data_url: str) -> Image.Image:
        if not isinstance(data_url, str) or "," not in data_url:
            raise ValueError("图片数据格式错误，应为 data:image/...;base64,...")
        raw = base64.b64decode(data_url.split(",", 1)[1], validate=False)
        if len(raw) > MAX_IMAGE_BYTES:
            raise ValueError(f"图片过大（{len(raw) / 1e6:.1f} MB），上限 {MAX_IMAGE_BYTES / 1e6:.0f} MB")
        try:
            return Image.open(io.BytesIO(raw)).convert("RGB")
        except Exception as exc:  # noqa: BLE001
            raise ValueError(f"无法解析图片: {exc}") from exc

    @staticmethod
    def _colormap(norm: np.ndarray) -> np.ndarray:
        """深蓝 → 青 → 黄 → 橙红的伪彩映射，输入 [0,1]，输出 uint8 RGB。"""
        anchors = np.array([
            [8, 12, 38], [28, 60, 130], [32, 160, 190],
            [110, 220, 170], [245, 210, 90], [240, 110, 60], [255, 245, 220],
        ], dtype=np.float32)
        pos = np.clip(norm, 0, 1) * (len(anchors) - 1)
        lo = np.floor(pos).astype(int).clip(0, len(anchors) - 1)
        hi = (lo + 1).clip(0, len(anchors) - 1)
        t = (pos - lo)[..., None]
        rgb = anchors[lo] * (1 - t) + anchors[hi] * t
        return rgb.clip(0, 255).astype(np.uint8)

    def _feature_thumbnail(self, features: torch.Tensor) -> str:
        """把 [1,128,28,28] 特征按通道平均成 28×28 伪彩热力图，放大后返回 dataURL。"""
        arr = features[0].float().cpu().numpy().mean(axis=0)
        lo, hi = np.percentile(arr, [1, 99])
        norm = np.clip((arr - lo) / max(hi - lo, 1e-6), 0, 1)
        rgb = self._colormap(norm)
        img = Image.fromarray(rgb, mode="RGB").resize((224, 224), Image.BICUBIC)
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

    def predict(self, payload: dict, want_reconstruction: bool = True) -> dict:
        noise = payload.get("noise", "clean")
        if noise not in ("clean", *NOISE_TYPES):
            raise ValueError(f"未知噪声类型 {noise!r}")
        alpha = float(payload.get("alpha", 0.0))
        feature_std = float(payload.get("feature_std", DEFAULT_FEATURE_STD))
        seed = int(payload.get("seed", 0))
        topk = max(1, min(int(payload.get("topk", 5)), 20))
        decoder_mode = payload.get("decoder", "auto")
        if decoder_mode not in ("auto", "clean", "match"):
            raise ValueError(f"未知解码器模式 {decoder_mode!r}")
        if alpha < 0 or alpha > 5:
            raise ValueError("alpha 需在 0~5 之间")
        if feature_std <= 0:
            raise ValueError("feature_std 必须为正数")

        image = self._decode_image(payload.get("image", ""))
        tensor = self.split.preprocess(image).unsqueeze(0).to(self.device)
        started = time.perf_counter()
        with self.lock, torch.inference_mode():
            features = self.split.edge(tensor)
            if tuple(features.shape[1:]) != EXPECTED_FEATURE_SHAPE:
                raise RuntimeError(f"layer2 特征尺寸异常: {tuple(features.shape)}")
            clean_logits = self.split.cloud(features)[0]
            if noise == "clean" or alpha == 0:
                noisy_features = features
                sigma = 0.0
            else:
                generator = make_generator(self.device, seed)
                noisy_features = add_feature_noise(
                    features, noise, alpha, feature_std, generator=generator
                )
                sigma = alpha * feature_std
            noisy_logits = self.split.cloud(noisy_features)[0]
            clean_top = self._topk(clean_logits, topk)
            noisy_top = self._topk(noisy_logits, topk)
            f32 = features.float()
            delta = (noisy_features.float() - f32).norm().item()
            rel_delta = delta / max(f32.norm().item(), 1e-9)
            feature_maps = {
                "clean": self._feature_thumbnail(f32),
                "noisy": self._feature_thumbnail(noisy_features.float()),
            }
            decoder, dec_meta = self._resolve_decoder(decoder_mode, noise, alpha)
            reconstruction = None
            decode_ms = 0.0
            if want_reconstruction and decoder is not None:
                decode_started = time.perf_counter()
                target = to_rgb(tensor)
                clean_rec = decoder(f32)[0]
                noisy_rec = decoder(noisy_features.float())[0]

                def psnr_of(rec: torch.Tensor) -> float:
                    mse = (target - rec.unsqueeze(0)).square().flatten(1).mean(1).clamp_min(1e-12)
                    return float((-10 * torch.log10(mse))[0])

                condition = dec_meta["condition"]
                reconstruction = {
                    "target": self._image_data_url(target[0]),
                    "clean": self._image_data_url(clean_rec),
                    "noisy": self._image_data_url(noisy_rec),
                    "ssim_clean": float(batch_ssim(target, clean_rec.unsqueeze(0))[0]),
                    "ssim_noisy": float(batch_ssim(target, noisy_rec.unsqueeze(0))[0]),
                    "psnr_clean_db": psnr_of(clean_rec),
                    "psnr_noisy_db": psnr_of(noisy_rec),
                    "decoder": "FeatureDecoder-v1",
                    "condition": condition,
                    "decoder_id": dec_meta["id"],
                    "decoder_label": dec_meta["label"],
                    "decoder_checkpoint": dec_meta.get("checkpoint"),
                    "decoder_fallback": (dec_meta.get("error")
                                         if dec_meta.get("fallback_from") else None),
                    "benchmark": (self._benchmark(noise, alpha, condition)
                                  or (self.comparison["clean_baseline"]
                                      if noise == "clean" else None)),
                }
                decode_ms = (time.perf_counter() - decode_started) * 1000
        elapsed = (time.perf_counter() - started) * 1000 - decode_ms

        shape = list(features.shape)
        n_elem = int(np.prod(shape[1:]))
        return {
            "ok": True,
            "arch": ARCH,
            "split_layer": SPLIT_LAYER,
            "device": str(self.device),
            "cuda_name": torch.cuda.get_device_name(0) if self.device.type == "cuda" else "CPU",
            "feature_shape": shape,
            "feature_kib": n_elem * 4 / 1024,
            "sigma": sigma,
            "noise": noise,
            "alpha": alpha,
            "feature_std": feature_std,
            "seed": seed,
            "topk": topk,
            "elapsed_ms": elapsed,
            "decode_ms": decode_ms,
            "rel_feature_delta": rel_delta,
            "top1_changed": clean_top[0]["index"] != noisy_top[0]["index"],
            "top1_score_delta": noisy_top[0]["score"] - clean_top[0]["score"],
            "clean": clean_top,
            "noisy": noisy_top,
            "feature_maps": feature_maps,
            "reconstruction": reconstruction,
        }

    def config(self) -> dict:
        std, std_source = _load_calibrated_std()
        return {
            "arch": ARCH,
            "split_layer": SPLIT_LAYER,
            "device": str(self.device),
            "cuda_name": torch.cuda.get_device_name(0) if self.device.type == "cuda" else "CPU",
            "classes": len(self.categories),
            "feature_shape": list(EXPECTED_FEATURE_SHAPE),
            "feature_kib": int(np.prod(EXPECTED_FEATURE_SHAPE)) * 4 / 1024,
            "feature_std": std,
            "feature_std_source": std_source,
            "decoder_available": self.decoder is not None,
            "decoder_checkpoint": self.decoder_path,
            "decoder_error": self.decoder_error,
            "matched_decoders": [
                {"noise": noise, "alpha": alpha, "id": self._decoder_id(noise, alpha),
                 "checkpoint": str(path),
                 "mean_ssim": (self._benchmark(noise, alpha, "matched") or {}).get("mean_ssim"),
                 "ssim_gain_vs_nonmatched": (self._benchmark(noise, alpha, "matched") or {}).get(
                     "ssim_gain_vs_nonmatched")}
                for (noise, alpha), path in sorted(self.matched_paths.items())
            ],
            "comparison": self.comparison,
            "noise_types": [{"value": k, "label": v} for k, v in NOISE_LABELS.items()],
        }


def _load_calibrated_std() -> tuple[float, str]:
    """若已有分类实验产物，读取拟合集估计的特征尺度；否则返回默认值并标注来源。

    论文中的 sigma = alpha * s 要求 s 只由独立拟合集估计，默认值仅用于交互演示，
    不可直接当作正式实验的噪声强度依据。
    """
    candidates = sorted(Path("artifacts").rglob("*.json")) if Path("artifacts").is_dir() else []
    for path in reversed(candidates):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        value = data.get("feature_std_from_calibration") or data.get("feature_std")
        if isinstance(value, (int, float)) and value > 0:
            return float(value), "calibration"
    return DEFAULT_FEATURE_STD, "default"


# --------------------------------------------------------------------------- #
# Web 服务
# --------------------------------------------------------------------------- #
def make_handler(engine: InferenceEngine):
    class Handler(BaseHTTPRequestHandler):
        server_version = "BishePredict/1.0"

        def log_message(self, fmt: str, *args) -> None:
            if "/api/" in (self.path or ""):
                print(f"  [{self.command}] {self.path} {fmt % args}")

        def _send(self, status: int, body: bytes, ctype: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj: dict, status: int = 200) -> None:
            self._send(status, json.dumps(obj, ensure_ascii=False).encode("utf-8"),
                       "application/json; charset=utf-8")

        def do_GET(self) -> None:  # noqa: N802
            path = urlparse(self.path).path
            if path in ("/", "/index.html"):
                self._send(200, PAGE_HTML.encode("utf-8"), "text/html; charset=utf-8")
            elif path == "/api/config":
                self._json(engine.config())
            else:
                self._json({"ok": False, "error": "Not found"}, 404)

        def do_POST(self) -> None:  # noqa: N802
            if urlparse(self.path).path != "/api/predict":
                self._json({"ok": False, "error": "Not found"}, 404)
                return
            try:
                length = int(self.headers.get("Content-Length", 0))
                if length > MAX_IMAGE_BYTES * 2:
                    raise ValueError("请求体过大")
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                self._json(engine.predict(payload))
            except (ValueError, KeyError, TypeError, RuntimeError) as exc:
                self._json({"ok": False, "error": str(exc)}, 400)
            except Exception as exc:  # noqa: BLE001
                self._json({"ok": False, "error": f"推理失败: {exc}"}, 500)

    return Handler


def serve(port: int, host: str, open_browser: bool) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"加载 {ARCH} 到 {device} ...")
    engine = InferenceEngine(device)
    cfg = engine.config()
    server = ThreadingHTTPServer((host, port), make_handler(engine))
    url = f"http://{host}:{port}/"
    print(f"模型就绪 | {cfg['classes']} 类 | 切分 {cfg['split_layer']} | "
          f"特征 {cfg['feature_shape']} ({cfg['feature_kib']:.0f} KiB)")
    print(f"重构器 | 非匹配 {'可用' if cfg['decoder_available'] else '缺失'} | "
          f"匹配 {len(cfg['matched_decoders'])} 组 | "
          f"第十阶段对照表 {'可用' if cfg['comparison']['available'] else '缺失'}")
    print(f"页面地址: {url}   (Ctrl+C 退出)")
    if open_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n正在关闭服务 ...")
    finally:
        server.server_close()


def predict_cli(image_path: Path, topk: int) -> None:
    if not image_path.is_file():
        raise FileNotFoundError(image_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    engine = InferenceEngine(device)
    data_url = "data:image/png;base64," + base64.b64encode(image_path.read_bytes()).decode("ascii")
    result = engine.predict({"image": data_url, "topk": topk, "noise": "clean"},
                            want_reconstruction=False)
    print(f"图片: {image_path}")
    for item in result["clean"]:
        print(f"Top-{item['rank']}: {item['label']} ({item['score']:.2%})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("image", type=Path, nargs="?", help="待分类图片路径（CLI 模式）")
    parser.add_argument("--topk", type=int, default=5, help="CLI 模式返回的类别数")
    parser.add_argument("--serve", action="store_true", help="启动交互式 Web 页面")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--no-browser", action="store_true", help="启动服务时不自动打开浏览器")
    args = parser.parse_args()

    if args.serve:
        serve(args.port, args.host, not args.no_browser)
    elif args.image is not None:
        predict_cli(args.image, args.topk)
    else:
        parser.error("请提供图片路径，或使用 --serve 启动交互页面")


# --------------------------------------------------------------------------- #
# 前端页面（内嵌，无外部资源，离线可用）
# --------------------------------------------------------------------------- #
PAGE_HTML = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>边云协同 · 中间特征加噪可视化</title>
<style>
:root{
  --bg:#070b14; --surface:rgba(19,27,46,.72); --surface2:rgba(13,20,36,.86);
  --border:rgba(125,155,220,.15); --border-hi:rgba(110,190,255,.42);
  --text:#e9f0ff; --muted:#8a99b8; --dim:#5f6d8c;
  --a1:#42d3e5; --a2:#5b8cff; --a3:#a878ff; --warn:#ffb35c; --danger:#ff6f85; --ok:#3ddc97;
  --radius:18px; --mono:ui-monospace,SFMono-Regular,Consolas,"Cascadia Mono",monospace;
  --sans:ui-sans-serif,-apple-system,"Segoe UI","Microsoft YaHei","PingFang SC",sans-serif;
}
*{box-sizing:border-box}
html,body{margin:0;padding:0}
body{
  font-family:var(--sans); color:var(--text); background:var(--bg); min-height:100vh;
  -webkit-font-smoothing:antialiased; overflow-x:hidden;
}
body::before{
  content:""; position:fixed; inset:0; z-index:-2; pointer-events:none;
  background:
    radial-gradient(900px 600px at 12% -8%, rgba(66,211,229,.13), transparent 65%),
    radial-gradient(800px 600px at 92% 4%, rgba(168,120,255,.14), transparent 62%),
    radial-gradient(700px 700px at 60% 110%, rgba(91,140,255,.10), transparent 60%);
}
body::after{
  content:""; position:fixed; inset:0; z-index:-1; pointer-events:none; opacity:.35;
  background-image:linear-gradient(rgba(120,150,210,.055) 1px,transparent 1px),
                   linear-gradient(90deg,rgba(120,150,210,.055) 1px,transparent 1px);
  background-size:44px 44px;
  mask-image:linear-gradient(to bottom,black,transparent 85%);
}
.wrap{max-width:1400px; margin:0 auto; padding:28px 26px 50px}
/* ---------- header ---------- */
header{display:flex; align-items:flex-start; justify-content:space-between; gap:24px; flex-wrap:wrap; margin-bottom:26px}
.brand{display:flex; align-items:center; gap:15px}
.logo{
  width:50px;height:50px;border-radius:15px;flex:none; display:grid;place-items:center;
  background:linear-gradient(140deg,rgba(66,211,229,.22),rgba(168,120,255,.24));
  border:1px solid rgba(120,190,255,.3); box-shadow:0 8px 30px rgba(66,150,255,.18), inset 0 1px 0 rgba(255,255,255,.12);
}
.logo svg{width:27px;height:27px}
h1{font-size:22px;letter-spacing:.3px;margin:0 0 5px;font-weight:650}
h1 span{background:linear-gradient(90deg,var(--a1),var(--a2) 55%,var(--a3));-webkit-background-clip:text;background-clip:text;color:transparent}
.sub{font-size:12.5px;color:var(--muted);margin:0;letter-spacing:.2px}
.badges{display:flex;gap:9px;flex-wrap:wrap;align-items:center}
.badge{
  display:inline-flex;align-items:center;gap:7px;padding:8px 12px;border-radius:11px;font-size:11.5px;
  background:var(--surface);border:1px solid var(--border);color:var(--muted);white-space:nowrap;
  backdrop-filter:blur(12px);
}
.badge b{color:var(--text);font-weight:600;font-family:var(--mono);font-size:11px}
.dot{width:7px;height:7px;border-radius:50%;background:var(--ok);box-shadow:0 0 9px var(--ok)}
/* ---------- layout ---------- */
.grid{display:grid;grid-template-columns:352px minmax(0,1fr);gap:20px;align-items:start}
.col{display:flex;flex-direction:column;gap:20px;min-width:0}
.card{
  background:var(--surface);border:1px solid var(--border);border-radius:var(--radius);
  padding:20px;backdrop-filter:blur(18px);position:relative;overflow:hidden;
  box-shadow:0 18px 50px rgba(0,0,0,.28), inset 0 1px 0 rgba(255,255,255,.045);
  transition:border-color .25s ease;
}
.card:hover{border-color:rgba(125,165,235,.26)}
.card::before{content:"";position:absolute;top:0;left:20px;right:20px;height:1px;
  background:linear-gradient(90deg,transparent,rgba(120,190,255,.35),transparent)}
.card-h{display:flex;align-items:center;justify-content:space-between;gap:12px;margin-bottom:16px}
.card-h h2{font-size:13.5px;margin:0;font-weight:640;letter-spacing:.4px;display:flex;align-items:center;gap:9px}
.card-h .idx{font:600 10px var(--mono);color:var(--a1);border:1px solid rgba(66,211,229,.3);
  background:rgba(66,211,229,.09);border-radius:6px;padding:3px 7px}
.hint{font-size:11px;color:var(--dim)}
/* ---------- upload ---------- */
.drop{
  border:1.5px dashed rgba(125,165,235,.32);border-radius:14px;background:rgba(9,16,30,.5);
  min-height:196px;display:flex;align-items:center;justify-content:center;flex-direction:column;
  gap:9px;cursor:pointer;transition:.22s ease;text-align:center;padding:18px;position:relative;overflow:hidden;
}
.drop:hover,.drop.over{border-color:var(--a1);background:rgba(66,211,229,.07);transform:translateY(-1px)}
.drop.over{box-shadow:0 0 0 4px rgba(66,211,229,.1)}
.drop svg{width:34px;height:34px;opacity:.7}
.drop .t1{font-size:13px;font-weight:600}
.drop .t2{font-size:11px;color:var(--dim);line-height:1.6}
.drop input{display:none}
.preview{position:relative;border-radius:14px;overflow:hidden;border:1px solid var(--border);background:#05080f;display:none}
.preview img{width:100%;height:230px;object-fit:contain;display:block}
.preview .tag{position:absolute;left:10px;bottom:10px;font:600 10px var(--mono);padding:6px 9px;
  border-radius:7px;background:rgba(6,12,24,.8);border:1px solid var(--border);color:var(--a1)}
.preview .clear{position:absolute;right:10px;top:10px;width:28px;height:28px;border-radius:8px;border:1px solid var(--border);
  background:rgba(6,12,24,.82);color:var(--muted);cursor:pointer;font-size:15px;line-height:1}
.preview .clear:hover{color:var(--danger);border-color:rgba(255,111,133,.5)}
/* ---------- controls ---------- */
.field{margin-bottom:17px}
.field:last-of-type{margin-bottom:0}
.lab{display:flex;justify-content:space-between;align-items:baseline;font-size:11.5px;color:var(--muted);margin-bottom:9px}
.lab b{font:600 12px var(--mono);color:var(--a1)}
.lab small{white-space:nowrap}
.seg{display:grid;grid-template-columns:1fr 1fr;gap:7px}
.seg button{
  font:500 11.5px var(--sans);color:var(--muted);background:rgba(9,16,30,.6);
  border:1px solid var(--border);border-radius:10px;padding:10px 8px;cursor:pointer;transition:.18s;
  text-align:center;
}
.seg button:hover{color:var(--text);border-color:rgba(125,165,235,.4)}
.seg button.on{color:#06121c;font-weight:700;border-color:transparent;
  background:linear-gradient(120deg,var(--a1),var(--a2));box-shadow:0 5px 18px rgba(66,160,255,.28)}
input[type=range]{width:100%;-webkit-appearance:none;appearance:none;height:5px;border-radius:5px;outline:none;
  background:linear-gradient(90deg,var(--a1),var(--a2));cursor:pointer}
input[type=range]::-webkit-slider-thumb{-webkit-appearance:none;width:16px;height:16px;border-radius:50%;
  background:#eafcff;border:3px solid var(--a2);box-shadow:0 2px 10px rgba(66,160,255,.6);cursor:pointer}
input[type=range]:disabled{opacity:.35;cursor:not-allowed}
.scale{display:flex;justify-content:space-between;font:10px var(--mono);color:var(--dim);margin-top:6px}
.row2{display:grid;grid-template-columns:1fr 1fr;gap:18px}
.inp{width:100%;background:rgba(9,16,30,.66);border:1px solid var(--border);border-radius:10px;
  padding:10px 11px;color:var(--text);font:600 12.5px var(--mono);outline:none;transition:.18s}
.inp:focus{border-color:var(--a1);box-shadow:0 0 0 3px rgba(66,211,229,.1)}
.inp:disabled{opacity:.4}
select.inp{cursor:pointer;font-family:var(--sans)}
.lab small{font-size:10px;color:var(--dim)}
.run{
  width:100%;margin-top:18px;padding:13px;border:0;border-radius:12px;cursor:pointer;
  font:700 13.5px var(--sans);letter-spacing:.6px;color:#04121b;
  background:linear-gradient(110deg,var(--a1),var(--a2) 55%,var(--a3));
  box-shadow:0 10px 30px rgba(70,150,255,.3);transition:.2s;position:relative;overflow:hidden;
}
.run:hover:not(:disabled){transform:translateY(-2px);box-shadow:0 14px 36px rgba(70,150,255,.42)}
.run:disabled{opacity:.5;cursor:not-allowed;box-shadow:none}
.run .spin{display:inline-block;width:13px;height:13px;border:2px solid rgba(4,18,27,.3);
  border-top-color:#04121b;border-radius:50%;animation:spin .7s linear infinite;vertical-align:-2px;margin-right:8px}
@keyframes spin{to{transform:rotate(360deg)}}
/* ---------- pipeline ---------- */
.pipe{display:flex;align-items:stretch;gap:0;overflow-x:auto;padding:4px 0 8px}
.node{
  flex:1;min-width:104px;background:rgba(9,16,30,.6);border:1px solid var(--border);
  border-radius:12px;padding:13px 10px;text-align:center;position:relative;
}
.node .ic{font:600 10px var(--mono);color:var(--a1);letter-spacing:1px;margin-bottom:7px}
.node .nm{font-size:12px;font-weight:620;margin-bottom:5px}
.node .ds{font:10px var(--mono);color:var(--dim);line-height:1.5}
.node.hot{border-color:rgba(168,120,255,.45);background:rgba(168,120,255,.09)}
.node.hot .ic{color:var(--a3)}
.arrow{flex:none;width:30px;display:grid;place-items:center;color:var(--a2);font-size:15px;position:relative}
.arrow::after{content:"";position:absolute;left:4px;right:4px;top:50%;height:1px;
  background:linear-gradient(90deg,transparent,var(--a2),transparent)}
.arrow span{position:relative;z-index:1;background:var(--bg);padding:0 3px}
.pipe-meta{display:flex;gap:8px;flex-wrap:wrap;margin-top:14px}
.chip{font:10.5px var(--mono);color:var(--muted);background:rgba(9,16,30,.6);
  border:1px solid var(--border);border-radius:8px;padding:6px 9px}
.chip b{color:var(--text)}
/* ---------- results ---------- */
.dual{display:grid;grid-template-columns:1fr 1fr;gap:16px}
.pane{background:rgba(9,16,30,.5);border:1px solid var(--border);border-radius:13px;padding:15px 14px;min-width:0}
.pane-h{display:flex;align-items:center;justify-content:space-between;margin-bottom:14px;gap:8px}
.pane-h .nm{font-size:12px;font-weight:660;display:flex;align-items:center;gap:7px}
.pane-h .nm i{width:7px;height:7px;border-radius:50%;background:var(--a1);box-shadow:0 0 8px var(--a1)}
.pane.noisy .nm i{background:var(--a3);box-shadow:0 0 8px var(--a3)}
.pane-h .meta{font:10px var(--mono);color:var(--dim)}
.bars{display:flex;flex-direction:column;gap:11px;min-height:150px}
.bar{position:relative}
.bar .top{display:flex;justify-content:space-between;gap:8px;font-size:11.5px;margin-bottom:5px}
.bar .nm{overflow:hidden;text-overflow:ellipsis;white-space:nowrap;color:var(--text)}
.bar .nm em{font:10px var(--mono);color:var(--dim);font-style:normal;margin-right:6px}
.bar .val{font:600 11px var(--mono);color:var(--a1);flex:none}
.pane.noisy .bar .val{color:var(--a3)}
.track{height:7px;border-radius:6px;background:rgba(120,150,210,.1);overflow:hidden}
.fill{height:100%;border-radius:6px;width:0;transition:width .75s cubic-bezier(.2,.8,.2,1);
  background:linear-gradient(90deg,rgba(66,211,229,.55),var(--a1));position:relative}
.pane.noisy .fill{background:linear-gradient(90deg,rgba(168,120,255,.5),var(--a3))}
.fill::after{content:"";position:absolute;inset:0;background:linear-gradient(90deg,transparent,rgba(255,255,255,.28),transparent);
  animation:sheen 2.4s linear infinite}
@keyframes sheen{0%{transform:translateX(-100%)}100%{transform:translateX(100%)}}
.empty{display:flex;align-items:center;justify-content:center;height:100%;min-height:150px;
  color:var(--dim);font-size:11.5px;text-align:center;line-height:1.7}
.verdict{display:flex;gap:9px;flex-wrap:wrap;margin-top:15px}
.vc{flex:1;min-width:120px;background:rgba(9,16,30,.55);border:1px solid var(--border);
  border-radius:11px;padding:11px 12px}
.vc .k{font-size:10px;color:var(--dim);margin-bottom:5px}
.vc .v{font:650 15px var(--mono);color:var(--text)}
.vc .v.good{color:var(--ok)} .vc .v.bad{color:var(--danger)} .vc .v.warn{color:var(--warn)}
/* ---------- feature maps ---------- */
.maps{display:grid;grid-template-columns:1fr 1fr;gap:14px}
.map{background:rgba(9,16,30,.5);border:1px solid var(--border);border-radius:13px;padding:12px;text-align:center}
.map img{width:100%;max-width:230px;aspect-ratio:1;object-fit:cover;border-radius:9px;
  image-rendering:auto;border:1px solid rgba(125,155,220,.16);background:#060b18}
.map .cap{font-size:11px;color:var(--muted);margin-top:10px;font-weight:600}
.map .cap2{font:10px var(--mono);color:var(--dim);margin-top:3px}
.legend{display:flex;align-items:center;gap:9px;margin-top:14px;font:10px var(--mono);color:var(--dim)}
.legend .ramp{height:7px;flex:1;border-radius:5px;
  background:linear-gradient(90deg,#080c26,#1c3c82,#20a0be,#6edcaa,#f5d25a,#f06e3c,#fff5dc)}
/* ---------- reconstruction ---------- */
.trip{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}
.rec{background:rgba(9,16,30,.5);border:1px solid var(--border);border-radius:13px;padding:11px;text-align:center;min-width:0}
.rec.hot{border-color:rgba(168,120,255,.38);background:rgba(168,120,255,.06)}
.rec img{width:100%;aspect-ratio:1;object-fit:cover;border-radius:9px;
  border:1px solid rgba(125,155,220,.16);background:#060b18}
.rec .cap{font-size:11px;color:var(--muted);margin-top:9px;font-weight:600}
.rec.hot .cap{color:#cbb4ff}
.rec .cap2{font:10px var(--mono);color:var(--dim);margin-top:3px;line-height:1.5}
.reconbar{display:flex;gap:9px;flex-wrap:wrap;margin-top:14px}
.rnote{margin-top:14px;padding-top:12px;border-top:1px solid var(--border);
  font-size:10.5px;color:var(--dim);line-height:1.8}
.rnote b{color:var(--warn);font-weight:600}
.rnote .ok{color:var(--ok)}
/* ---------- decoder switch ---------- */
.decbar{display:flex;align-items:center;gap:10px;flex-wrap:wrap;margin-bottom:16px}
.seg2{display:flex;gap:6px;background:rgba(9,16,30,.6);border:1px solid var(--border);
  border-radius:11px;padding:4px;flex:1;min-width:270px}
.seg2 button{flex:1;font:500 11.5px var(--sans);color:var(--muted);background:transparent;
  border:1px solid transparent;border-radius:8px;padding:9px 8px;cursor:pointer;transition:.18s;white-space:nowrap}
.seg2 button:hover:not(:disabled){color:var(--text)}
.seg2 button.on{color:#06121c;font-weight:700;background:linear-gradient(120deg,var(--a1),var(--a3))}
.seg2 button:disabled{opacity:.35;cursor:not-allowed}
.decstat{font:10px var(--mono);color:var(--dim);line-height:1.7}
.decstat b{color:var(--warn);font-weight:600}
.decstat .ok{color:var(--ok)}
/* ---------- stage10 comparison ---------- */
.csum{display:flex;gap:9px;flex-wrap:wrap;margin-bottom:15px}
.ctabwrap{overflow-x:auto}
.ctab{width:100%;border-collapse:collapse;font:10.5px var(--mono)}
.ctab th{text-align:left;color:var(--dim);font-weight:500;padding:8px 9px;
  border-bottom:1px solid var(--border);white-space:nowrap}
.ctab td{padding:8px 9px;border-bottom:1px solid rgba(125,155,220,.08);
  white-space:nowrap;color:var(--muted)}
.ctab td.nm{color:var(--text)}
.ctab tr:hover td{background:rgba(66,211,229,.04)}
.dcell{display:flex;align-items:center;gap:8px;min-width:170px}
.dtrack{position:relative;flex:1;height:6px;border-radius:4px;background:rgba(120,150,210,.1)}
.dzero{position:absolute;left:50%;top:-3px;bottom:-3px;width:1px;background:rgba(255,255,255,.28)}
.dfill{position:absolute;top:0;height:100%;border-radius:4px}
.dval{font:600 10.5px var(--mono);width:66px;text-align:right;flex:none}
.dval.neg{color:var(--ok)} .dval.pos{color:var(--warn)}
/* ---------- misc ---------- */
.toast{position:fixed;left:50%;bottom:28px;transform:translate(-50%,20px);opacity:0;pointer-events:none;
  background:rgba(20,28,46,.96);border:1px solid rgba(255,111,133,.45);color:#ffd9e0;
  padding:12px 18px;border-radius:12px;font-size:12.5px;z-index:99;transition:.25s;
  box-shadow:0 12px 40px rgba(0,0,0,.5);max-width:min(90vw,520px)}
.toast.show{opacity:1;transform:translate(-50%,0)}
footer{margin-top:24px;text-align:center;font-size:11px;color:var(--dim);line-height:1.9}
footer code{font:10.5px var(--mono);color:var(--muted);background:rgba(9,16,30,.6);
  padding:3px 7px;border-radius:6px;border:1px solid var(--border)}
@media(max-width:1080px){.grid{grid-template-columns:1fr}.col:first-child{order:0}}
@media(max-width:640px){.wrap{padding:18px 14px 36px}h1{font-size:18px}.dual,.maps{grid-template-columns:1fr}
  .trip{grid-template-columns:1fr 1fr}.card{padding:16px}.node{min-width:88px}}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div class="brand">
      <div class="logo">
        <svg viewBox="0 0 24 24" fill="none" stroke="url(#g)" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round">
          <defs><linearGradient id="g" x1="0" y1="0" x2="1" y2="1"><stop stop-color="#42d3e5"/><stop offset="1" stop-color="#a878ff"/></linearGradient></defs>
          <rect x="2" y="4" width="7" height="7" rx="1.6"/><rect x="15" y="4" width="7" height="7" rx="1.6"/>
          <rect x="2" y="15" width="7" height="5" rx="1.6"/><rect x="15" y="15" width="7" height="5" rx="1.6"/>
          <path d="M9 7.5h6M9 17.5h6M5.5 11v4M18.5 11v4"/>
        </svg>
      </div>
      <div>
        <h1>边云协同推理 <span>· 中间特征加噪可视化</span></h1>
        <p class="sub">Edge–Cloud Collaborative Inference / Feature-space Noise &amp; Privacy-Utility Trade-off</p>
      </div>
    </div>
    <div class="badges" id="badges"><span class="badge"><span class="dot"></span>正在连接…</span></div>
  </header>

  <div class="grid">
    <!-- 左栏 -->
    <div class="col">
      <section class="card">
        <div class="card-h"><h2><span class="idx">01</span> 输入图像</h2><span class="hint">拖拽 / 点击 / Ctrl+V</span></div>
        <div class="drop" id="drop">
          <svg viewBox="0 0 24 24" fill="none" stroke="#6fb6e8" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round">
            <path d="M12 16V4m0 0L7.5 8.5M12 4l4.5 4.5"/><path d="M4 15v3a2 2 0 002 2h12a2 2 0 002-2v-3"/>
          </svg>
          <div class="t1">上传一张图片开始推理</div>
          <div class="t2">支持 JPG / PNG / WEBP 等格式<br>ImageNet-1K 1000 类 · 单张推理</div>
          <input type="file" id="file" accept="image/*">
        </div>
        <div class="preview" id="preview">
          <img id="previewImg" alt="预览">
          <span class="tag" id="fileTag">IMAGE</span>
          <button class="clear" id="clear" title="清除">×</button>
        </div>
      </section>

      <section class="card">
        <div class="card-h"><h2><span class="idx">02</span> 加噪参数</h2><span class="hint">σ = α · s</span></div>
        <div class="field">
          <div class="lab"><span>噪声类型</span><small>作用于 layer2 输出</small></div>
          <div class="seg" id="seg"></div>
        </div>
        <div class="field">
          <div class="lab"><span>噪声强度 α</span><b id="alphaVal">0.20</b></div>
          <input type="range" id="alpha" min="0" max="1.5" step="0.05" value="0.2">
          <div class="scale"><span>0 (clean)</span><span>0.8</span><span>1.5</span></div>
        </div>
        <div class="row2">
          <div class="field">
            <div class="lab"><span>特征尺度 s</span><small id="fstdSrc">—</small></div>
            <input class="inp" id="fstd" type="number" step="0.001" min="0.0001" value="1.0">
          </div>
          <div class="field">
            <div class="lab"><span>随机种子</span><small>可复现</small></div>
            <input class="inp" id="seed" type="number" step="1" value="0">
          </div>
        </div>
        <div class="field">
          <div class="lab"><span>Top-k 展示</span><small>最多 10</small></div>
          <select class="inp" id="topk"><option>3</option><option selected>5</option><option>8</option><option>10</option></select>
        </div>
        <button class="run" id="run">开始推理</button>
      </section>
    </div>

    <!-- 右栏 -->
    <div class="col">
      <section class="card">
        <div class="card-h"><h2><span class="idx">03</span> 边云协同流水线</h2><span class="hint" id="archHint">—</span></div>
        <div class="pipe">
          <div class="node"><div class="ic">INPUT</div><div class="nm">原始图像</div><div class="ds">224×224<br>RGB 张量</div></div>
          <div class="arrow"><span>›</span></div>
          <div class="node"><div class="ic">EDGE</div><div class="nm">边缘端</div><div class="ds">stem / layer1<br>layer2</div></div>
          <div class="arrow"><span>›</span></div>
          <div class="node hot"><div class="ic">NOISE</div><div class="nm">中间特征</div><div class="ds" id="featDs">128×28×28<br>加噪传输</div></div>
          <div class="arrow"><span>›</span></div>
          <div class="node"><div class="ic">CLOUD</div><div class="nm">云端</div><div class="ds">layer3/4<br>fc</div></div>
          <div class="arrow"><span>›</span></div>
          <div class="node"><div class="ic">OUTPUT</div><div class="nm">Top-k</div><div class="ds">softmax<br>1000 类</div></div>
        </div>
        <div class="pipe-meta" id="pipeMeta"></div>
      </section>

      <section class="card">
        <div class="card-h"><h2><span class="idx">04</span> 分类效用对比</h2><span class="hint" id="timeHint">等待推理</span></div>
        <div class="dual">
          <div class="pane" id="paneClean">
            <div class="pane-h"><div class="nm"><i></i> Clean 基线</div><div class="meta">无噪声</div></div>
            <div class="bars" id="barsClean"><div class="empty">上传图片并点击「开始推理」<br>查看 Top-k 预测结果</div></div>
          </div>
          <div class="pane noisy" id="paneNoisy">
            <div class="pane-h"><div class="nm"><i></i> 加噪后</div><div class="meta" id="noisyMeta">—</div></div>
            <div class="bars" id="barsNoisy"><div class="empty">此处显示加噪后<br>的分类结果</div></div>
          </div>
        </div>
        <div class="verdict" id="verdict"></div>
      </section>

      <section class="card">
        <div class="card-h"><h2><span class="idx">05</span> 传输特征可视化</h2><span class="hint">128 通道空间平均 · 伪彩</span></div>
        <div class="maps">
          <div class="map"><img id="mapClean" alt="clean 特征"><div class="cap">Clean 特征</div><div class="cap2">layer2 · 通道平均</div></div>
          <div class="map"><img id="mapNoisy" alt="加噪特征"><div class="cap">加噪后特征</div><div class="cap2" id="mapNoisyCap">layer2 + 噪声</div></div>
        </div>
        <div class="legend"><span>低激活</span><div class="ramp"></div><span>高激活</span></div>
      </section>

      <section class="card">
        <div class="card-h"><h2><span class="idx">06</span> 中间特征重构 · 隐私侧</h2><span class="hint" id="reconHint">检查解码器…</span></div>
        <div class="decbar">
          <div class="seg2" id="decSeg">
            <button data-v="clean" class="on">非匹配 · decoder_clean</button>
            <button data-v="match">匹配 · decoder_match</button>
          </div>
          <span class="decstat" id="decStat">—</span>
        </div>
        <div class="trip">
          <div class="rec"><img id="recTarget" alt="模型输入视图"><div class="cap">模型输入视图</div><div class="cap2">224×224 中心裁剪 · 反归一化</div></div>
          <div class="rec"><img id="recClean" alt="clean 重构"><div class="cap">Clean 特征重构</div><div class="cap2" id="recCleanCap">SSIM —</div></div>
          <div class="rec hot"><img id="recNoisy" alt="加噪特征重构"><div class="cap">加噪特征重构</div><div class="cap2" id="recNoisyCap">SSIM —</div></div>
        </div>
        <div class="reconbar" id="reconBar"></div>
        <div class="rnote" id="reconNote">
          重构器 FeatureDecoder-v1 在 clean layer2 特征上训练（第七阶段 decoder_clean.pt），本页面为 <b>非匹配条件</b>：评价侧加噪，解码器未见过噪声。目标图是权重预处理后的 <b>224×224 中心裁剪视图</b>，不是 64×64 源文件；特征由本地 split.edge 重算，用于模拟拿到中间特征的攻击者。单张图 SSIM 仅供交互演示，正式结论见第九阶段 1000 样本统计。
        </div>
      </section>

      <section class="card">
        <div class="card-h"><h2><span class="idx">07</span> 第十阶段 · 匹配 vs 非匹配</h2><span class="hint" id="cmpHint">—</span></div>
        <div id="cmpBody"><div class="empty" style="width:100%">正在载入实验汇总…</div></div>
        <div class="rnote" id="cmpNote">—</div>
      </section>
    </div>
  </div>

  <footer>
    模型权重为 torchvision 官方 ImageNet-1K V1 · softmax 分数是模型分数，不等于校准后的真实概率<br>
    CLI: <code>python predict_imagenet.py photo.jpg --topk 5</code> &nbsp;·&nbsp; 页面: <code>python predict_imagenet.py --serve</code>
  </footer>
</div>
<div class="toast" id="toast"></div>

<script>
const $ = id => document.getElementById(id);
const S = { image:null, busy:false, noise:'clean', decoder:'clean', cfg:null };
const fmtPct = v => (v*100).toFixed(1) + '%';
const esc = s => String(s).replace(/[&<>"']/g, m=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[m]));
const PH_SVG = '<svg xmlns="http://www.w3.org/2000/svg" width="224" height="224">'+
  '<defs><linearGradient id="g" x1="0" y1="0" x2="1" y2="1"><stop stop-color="#0a1226"/>'+
  '<stop offset="1" stop-color="#14243e"/></linearGradient>'+
  '<pattern id="p" width="16" height="16" patternUnits="userSpaceOnUse">'+
  '<path d="M16 0H0V16" fill="none" stroke="#2b3f66" stroke-width="0.6"/></pattern></defs>'+
  '<rect width="224" height="224" fill="url(#g)"/><rect width="224" height="224" fill="url(#p)"/>'+
  '<circle cx="112" cy="112" r="40" fill="none" stroke="#3d6090" stroke-width="1" stroke-dasharray="5 6"/>'+
  '<circle cx="112" cy="112" r="4" fill="#42d3e5" opacity="0.6"/></svg>';
const PH = 'data:image/svg+xml;charset=utf-8,'+encodeURIComponent(PH_SVG);

function toast(msg){
  const t=$('toast'); t.textContent=msg; t.classList.add('show');
  clearTimeout(t._t); t._t=setTimeout(()=>t.classList.remove('show'),4200);
}
async function api(url, opt){
  const r = await fetch(url, opt);
  const d = await r.json();
  if(!r.ok || d.ok===false) throw new Error(d.error || ('HTTP '+r.status));
  return d;
}

/* ---- 初始化 ---- */
(async function init(){
  try{
    const c = await api('/api/config'); S.cfg=c;
    $('badges').innerHTML =
      '<span class="badge"><span class="dot"></span>模型已就绪</span>'+
      '<span class="badge">设备 <b>'+esc(c.device)+(c.cuda_name && c.device!=='cpu' ? ' · '+esc(c.cuda_name) : '')+'</b></span>'+
      '<span class="badge">类别 <b>'+c.classes+'</b></span>'+
      '<span class="badge">切分 <b>'+esc(c.split_layer)+'</b></span>';
    $('archHint').textContent = c.arch;
    $('mapClean').src = PH; $('mapNoisy').src = PH;
    ['recTarget','recClean','recNoisy'].forEach(id=>$(id).src=PH);
    const rh=$('reconHint');
    if(c.decoder_available){
      rh.textContent='解码器就绪 · '+c.matched_decoders.length+' 组匹配权重'; rh.style.color='var(--ok)';
      $('reconBar').innerHTML='<div class="empty" style="width:100%">上传图片并推理<br>查看特征复原效果</div>';
    }else{
      rh.textContent='解码器不可用'; rh.style.color='var(--warn)';
      $('reconNote').innerHTML='重构面板需要第七阶段的 <b>decoder_clean.pt</b>：'+esc(c.decoder_error||'权重缺失')+'。先跑第七阶段训练重构器，再重启服务即可启用。';
      $('reconBar').innerHTML='<div class="empty" style="width:100%">暂无重构数据</div>';
    }
    $('fstd').value = c.feature_std;
    const src=$('fstdSrc');
    src.textContent = c.feature_std_source==='calibration' ? '来自拟合集' : '未拟合 · 默认值';
    src.style.color = c.feature_std_source==='calibration' ? 'var(--ok)' : 'var(--warn)';
    $('seg').innerHTML = c.noise_types.map(n =>
      '<button data-v="'+n.value+'" class="'+(n.value==='clean'?'on':'')+'">'+esc(n.label)+'</button>').join('');
    $('seg').querySelectorAll('button').forEach(b=>b.addEventListener('click',()=>selectNoise(b.dataset.v)));
    $('decSeg').querySelectorAll('button').forEach(b=>b.addEventListener('click',()=>{
      if(b.disabled) return; S.decoder=b.dataset.v;
      $('decSeg').querySelectorAll('button').forEach(x=>x.classList.toggle('on',x.dataset.v===S.decoder));
      refreshDecoderUI();
    }));
    selectNoise('clean');
    refreshDecoderUI();
    renderComparison(c);
  }catch(e){ toast('配置加载失败: '+e.message); }
})();

function selectNoise(v){
  S.noise=v;
  $('seg').querySelectorAll('button').forEach(b=>b.classList.toggle('on',b.dataset.v===v));
  const dis = v==='clean';
  $('alpha').disabled=dis; $('seed').disabled=dis; $('fstd').disabled=dis;
  refreshPipe(); refreshDecoderUI();
}

function refreshPipe(){
  const c=S.cfg; if(!c) return;
  const sigma = S.noise==='clean' ? 0 : parseFloat($('alpha').value)*parseFloat($('fstd').value||1);
  $('featDs').innerHTML = c.feature_shape.join('×')+'<br>'+(S.noise==='clean'?'原始传输':'加噪传输');
  $('pipeMeta').innerHTML =
    '<span class="chip">特征形状 <b>'+c.feature_shape.join(' × ')+'</b></span>'+
    '<span class="chip">单样本传输量 <b>'+c.feature_kib.toFixed(0)+' KiB</b> (FP32)</span>'+
    '<span class="chip">σ = α·s <b>'+sigma.toFixed(4)+'</b></span>'+
    '<span class="chip">噪声 <b>'+esc((c.noise_types.find(n=>n.value===S.noise)||{}).label||S.noise)+'</b></span>';
}

const signed = (v,n) => (v>=0?'+':'')+Number(v).toFixed(n);
function noiseLabel(v){
  const c=S.cfg; return c ? ((c.noise_types.find(n=>n.value===v)||{}).label||v) : v;
}
function currentMatch(){
  const c=S.cfg; if(!c) return null;
  const a=parseFloat($('alpha').value);
  return (c.matched_decoders||[]).find(m=>m.noise===S.noise && Math.abs(m.alpha-a)<1e-6)||null;
}
function refreshDecoderUI(){
  const c=S.cfg; if(!c) return;
  const m=currentMatch();
  const btn=$('decSeg').querySelector('button[data-v="match"]');
  if(!m && S.decoder==='match'){
    S.decoder='clean';
    $('decSeg').querySelectorAll('button').forEach(x=>x.classList.toggle('on',x.dataset.v===S.decoder));
  }
  btn.disabled=!m;
  const st=$('decStat');
  if(m){
    st.innerHTML='当前条件有匹配权重 · 1000 样本 SSIM <span class="ok">'+m.mean_ssim.toFixed(4)+
      '</span> · ΔSSIM '+signed(m.ssim_gain_vs_nonmatched,4);
  }else if(S.noise==='clean'){
    st.textContent='无噪声条件只有 clean 基线，匹配/非匹配等价。';
  }else{
    st.innerHTML='<b>当前 α 无匹配权重</b> · 第十阶段只在 α=0.20 / 0.40 / 0.80 训练匹配解码器。';
  }
  if(c.decoder_available){
    const rh=$('reconHint');
    rh.textContent=(m&&S.decoder==='match'?'匹配条件 · ':'非匹配条件 · ')+
      (m&&S.decoder==='match'?m.checkpoint.split(/[\\/]/).pop():'decoder_clean');
    rh.style.color='var(--ok)';
  }
}

/* ---- 第十阶段对照表 ---- */
function renderComparison(c){
  const cmp=c.comparison||{}, body=$('cmpBody'), note=$('cmpNote');
  if(!cmp.available){
    $('cmpHint').textContent='汇总表缺失';
    body.innerHTML='<div class="empty" style="width:100%">未找到 <b>artifacts/imagenet/reconstruction_comparison.csv</b><br>先完成第十阶段并生成汇总表</div>';
    note.textContent='页面交互不依赖该表；它只用于展示正式实验结论。';
    return;
  }
  const rows=cmp.rows.filter(r=>r.condition==='matched');
  const non=cmp.rows.filter(r=>r.condition==='non_matched');
  const base=cmp.clean_baseline;
  const gains=rows.map(r=>r.ssim_gain_vs_nonmatched);
  $('cmpHint').textContent='val 1000 样本 · seed 11 · '+rows.length+' 组匹配条件';
  let html='<div class="csum">'+
    '<div class="vc"><div class="k">Clean 基线 SSIM (1000 样本)</div><div class="v">'+(base?base.mean_ssim.toFixed(4):'—')+'</div></div>'+
    '<div class="vc"><div class="k">ΔSSIM 范围（匹配 − 非匹配）</div><div class="v '+((Math.max(...gains)<0)?'good':'warn')+'">'+signed(Math.min(...gains),4)+' ~ '+signed(Math.max(...gains),4)+'</div></div>'+
    '<div class="vc"><div class="k">匹配重构器组数</div><div class="v">'+(c.matched_decoders||[]).length+' / 9</div></div>'+
    '</div>';
  html+='<div class="ctabwrap"><table class="ctab"><thead><tr>'+
    '<th>噪声类型</th><th>α</th><th>非匹配 SSIM</th><th>匹配 SSIM</th>'+
    '<th>ΔSSIM（匹配 − 非匹配）</th></tr></thead><tbody>';
  rows.forEach(r=>{
    const nm=non.find(x=>x.noise===r.noise && Math.abs(x.alpha-r.alpha)<1e-6);
    const g=r.ssim_gain_vs_nonmatched, w=Math.min(Math.abs(g)/0.08*50,50), left=g<0?50-w:50;
    const color=g<0?'var(--ok)':'var(--warn)';
    html+='<tr><td class="nm">'+esc(noiseLabel(r.noise))+'</td><td>'+r.alpha.toFixed(2)+'</td>'+
      '<td>'+(nm?nm.mean_ssim.toFixed(4):'—')+'</td><td>'+r.mean_ssim.toFixed(4)+'</td>'+
      '<td><div class="dcell"><div class="dtrack"><div class="dzero"></div>'+
      '<div class="dfill" style="left:'+left+'%;width:'+w+'%;background:'+color+'"></div></div>'+
      '<span class="dval '+(g<0?'neg':'pos')+'">'+signed(g,4)+'</span></div></td></tr>';
  });
  html+='</tbody></table></div>';
  body.innerHTML=html;
  const fl=(cmp.findings||[]).slice(0,3).map(f=>'· '+esc(f)).join('<br>');
  note.innerHTML='ΔSSIM 为负表示匹配重构器反而更难恢复结构。<b>SSIM 下降不等于差分隐私证明</b>。'+
    esc(cmp.privacy_claim_boundary||'')+'<br>'+fl;
}

function reconNoteText(d, rec){
  const matched=rec.condition==='matched', bm=rec.benchmark;
  const head=matched
    ? '当前为 <b>匹配条件</b>：解码器在同样的 '+esc(noiseLabel(d.noise))+' α='+d.alpha.toFixed(2)+
      ' 噪声特征上训练（第十阶段 '+esc(rec.decoder_label)+'），模拟知道加噪配置的攻击者。'
    : '当前为 <b>非匹配条件</b>：解码器只在 clean layer2 特征上训练（第七阶段 decoder_clean.pt），评价侧加噪，解码器未见过噪声。';
  const stat=bm ? '第十阶段同条件 1000 样本统计：平均 SSIM <span class="ok">'+bm.mean_ssim.toFixed(4)+
    '</span> · PSNR '+bm.mean_psnr_db.toFixed(2)+' dB。' : '';
  return head+' 目标图是权重预处理后的 <b>224×224 中心裁剪视图</b>，不是 64×64 源文件；'+
    '特征由本地 split.edge 重算，用于模拟拿到中间特征的攻击者。单张图 SSIM 仅供交互演示，'+
    stat+'正式结论见第九、十阶段统计与 07 卡片。'+
    (rec.decoder_fallback?' <b>'+esc(rec.decoder_fallback)+'</b>':'');
}

/* ---- 上传 ---- */
function loadFile(file){
  if(!file || !file.type.startsWith('image/')){ toast('请选择图片文件'); return; }
  if(file.size > 12*1024*1024){ toast('图片过大，上限 12 MB'); return; }
  const r=new FileReader();
  r.onload=()=>{ S.image=r.result;
    $('previewImg').src=r.result; $('preview').style.display='block'; $('drop').style.display='none';
    $('fileTag').textContent=(file.name||'PASTED').slice(0,28)+' · '+(file.size/1024).toFixed(0)+' KB';
  };
  r.readAsDataURL(file);
}
$('drop').addEventListener('click',()=>$('file').click());
$('file').addEventListener('change',e=>loadFile(e.target.files[0]));
['dragenter','dragover'].forEach(ev=>$('drop').addEventListener(ev,e=>{e.preventDefault();$('drop').classList.add('over')}));
['dragleave','drop'].forEach(ev=>$('drop').addEventListener(ev,e=>{e.preventDefault();$('drop').classList.remove('over')}));
$('drop').addEventListener('drop',e=>loadFile(e.dataTransfer.files[0]));
document.addEventListener('paste',e=>{ const it=[...(e.clipboardData||{}).items||[]].find(i=>i.type.startsWith('image/')); if(it) loadFile(it.getAsFile()); });
$('clear').addEventListener('click',()=>{ S.image=null; $('preview').style.display='none'; $('drop').style.display='flex'; $('file').value=''; });
$('alpha').addEventListener('input',e=>{ $('alphaVal').textContent=parseFloat(e.target.value).toFixed(2); refreshPipe(); refreshDecoderUI(); });
$('fstd').addEventListener('input',()=>{ refreshPipe(); refreshDecoderUI(); });
$('run').addEventListener('click',run);

/* ---- 推理 ---- */
async function run(){
  if(S.busy) return;
  if(!S.image){ toast('先上传一张图片'); return; }
  S.busy=true;
  const btn=$('run'); btn.disabled=true; btn.innerHTML='<span class="spin"></span>推理中…';
  try{
    const d = await api('/api/predict',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({image:S.image, noise:S.noise, alpha:parseFloat($('alpha').value),
        feature_std:parseFloat($('fstd').value), seed:parseInt($('seed').value||0),
        topk:parseInt($('topk').value), decoder:S.decoder})});
    render(d);
  }catch(e){ toast(e.message); }
  finally{ S.busy=false; btn.disabled=false; btn.textContent='开始推理'; }
}

function renderBars(el, items){
  const max = Math.max(...items.map(i=>i.score), 0.0001);
  el.innerHTML = items.map(i =>
    '<div class="bar"><div class="top"><span class="nm"><em>#'+i.index+'</em>'+esc(i.label)+'</span>'+
    '<span class="val">'+fmtPct(i.score)+'</span></div>'+
    '<div class="track"><div class="fill" data-w="'+(i.score/max*100).toFixed(1)+'"></div></div></div>').join('');
  requestAnimationFrame(()=>el.querySelectorAll('.fill').forEach(f=>f.style.width=f.dataset.w+'%'));
}

function render(d){
  renderBars($('barsClean'), d.clean);
  renderBars($('barsNoisy'), d.noisy);
  $('noisyMeta').textContent = d.noise==='clean' ? '无噪声' : (d.noise+' · α='+d.alpha);
  $('mapClean').src = d.feature_maps.clean;
  $('mapNoisy').src = d.feature_maps.noisy;
  const label = (S.cfg.noise_types.find(n=>n.value===d.noise)||{}).label || d.noise;
  $('mapNoisyCap').textContent = d.noise==='clean' ? 'layer2 (未加噪)' : label+' · σ='+d.sigma.toFixed(4);
  $('timeHint').textContent = '推理 '+d.elapsed_ms.toFixed(1)+' ms'+
    (d.decode_ms ? ' · 重构 '+d.decode_ms.toFixed(1)+' ms' : '')+' · '+d.device;
  const rec=d.reconstruction;
  if(rec){
    $('recTarget').src=rec.target; $('recClean').src=rec.clean; $('recNoisy').src=rec.noisy;
    $('recCleanCap').textContent='SSIM '+rec.ssim_clean.toFixed(4)+' · '+rec.psnr_clean_db.toFixed(2)+' dB';
    $('recNoisyCap').textContent='SSIM '+rec.ssim_noisy.toFixed(4)+' · '+rec.psnr_noisy_db.toFixed(2)+' dB';
    const ds=rec.ssim_noisy-rec.ssim_clean, dp=rec.psnr_noisy_db-rec.psnr_clean_db;
    const matched=rec.condition==='matched', bm=rec.benchmark;
    $('reconHint').textContent=(matched?'匹配条件 · ':'非匹配条件 · ')+
      (rec.decoder_checkpoint?rec.decoder_checkpoint.split(/[\\/]/).pop():rec.decoder_id);
    $('reconHint').style.color='var(--ok)';
    $('reconNote').innerHTML=reconNoteText(d,rec);
    $('reconBar').innerHTML=
      '<div class="vc"><div class="k">Clean 重构 SSIM</div><div class="v">'+rec.ssim_clean.toFixed(4)+'</div></div>'+
      '<div class="vc"><div class="k">加噪重构 SSIM</div><div class="v">'+rec.ssim_noisy.toFixed(4)+'</div></div>'+
      '<div class="vc"><div class="k">ΔSSIM（加噪 − 干净）</div><div class="v '+(ds<-0.005?'good':ds<0?'warn':'')+'">'+signed(ds,4)+'</div></div>'+
      '<div class="vc"><div class="k">ΔPSNR</div><div class="v">'+signed(dp,2)+' dB</div></div>'+
      '<div class="vc"><div class="k">1000 样本统计 SSIM</div><div class="v">'+(bm?bm.mean_ssim.toFixed(4):'—')+'</div></div>'+
      '<div class="vc"><div class="k">重构条件 / 解码器</div><div class="v" style="font-size:12px">'+
        (matched?'匹配':'非匹配')+' · '+esc(rec.decoder_id)+'</div></div>';
  }
  const changed=d.top1_changed, delta=d.top1_score_delta, rel=d.rel_feature_delta;
  $('verdict').innerHTML =
    '<div class="vc"><div class="k">Top-1 是否改变</div><div class="v '+(changed?'bad':'good')+'">'+(changed?'已改变':'保持不变')+'</div></div>'+
    '<div class="vc"><div class="k">Top-1 置信度变化</div><div class="v '+(delta>0?'good':delta<0?'warn':'')+'">'+(delta>=0?'+':'')+(delta*100).toFixed(2)+' pp</div></div>'+
    '<div class="vc"><div class="k">特征相对扰动 ‖Δf‖/‖f‖</div><div class="v">'+(rel*100).toFixed(2)+'%</div></div>'+
    '<div class="vc"><div class="k">噪声标准差 σ</div><div class="v">'+d.sigma.toFixed(4)+'</div></div>'+
    '<div class="vc"><div class="k">传输特征量</div><div class="v">'+d.feature_kib.toFixed(0)+' KiB</div></div>';
  refreshPipe();
}
</script>
</body>
</html>
"""


if __name__ == "__main__":
    main()
