"""用torchvision官方ImageNet-1K预训练ResNet-18对单张图片做Top-k分类。"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
from PIL import Image

from imagenet_model import load_split_classifier


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="待分类图片路径")
    parser.add_argument("--topk", type=int, default=5)
    args = parser.parse_args()
    if not args.image.is_file():
        raise FileNotFoundError(args.image)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    split = load_split_classifier(device)
    image = Image.open(args.image).convert("RGB")
    tensor = split.preprocess(image).unsqueeze(0).to(device)
    with torch.inference_mode():
        logits = split.cloud(split.edge(tensor))[0]
        probs = logits.softmax(dim=0)
        scores, indices = probs.topk(min(args.topk, len(split.categories)))
    print(f"图片: {args.image}")
    for rank, (score, index) in enumerate(zip(scores.tolist(), indices.tolist()), start=1):
        print(f"Top-{rank}: {split.categories[index]} ({score:.2%})")


if __name__ == "__main__":
    main()
