"""Tiny ImageNet-200读取及其标签到ImageNet-1K预训练输出的严格映射。"""
from __future__ import annotations

import json
import random
import re
import unicodedata
from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset, Subset

# ILSVRC2012 官方 WNID -> 1000类索引（与 torchvision 权重 meta["categories"] 顺序一致）。
# 名称字符串匹配无法区分大小写不同但归一化后同名的类别（如 Cardigan 犬种 / cardigan 毛衣），
# 因此优先使用官方 WNID 索引，避免算出错的准确率。
IMAGENET_CLASS_INDEX = Path(__file__).resolve().parent / "imagenet_class_index.json"


def _official_wnid_index() -> dict[str, int] | None:
    if not IMAGENET_CLASS_INDEX.is_file():
        return None
    data = json.loads(IMAGENET_CLASS_INDEX.read_text(encoding="utf-8"))
    if len(data) != 1000:
        raise ValueError(f"官方WNID索引应有1000条，实际 {len(data)} 条")
    return {value[0]: int(key) for key, value in data.items()}


def tiny_candidate_ids(mapping: dict[str, int]) -> list[int]:
    """核对 Tiny 官方类别清单的映射，返回按原 ImageNet-1K 编号升序的候选集。"""
    official = _official_wnid_index()
    if (not official or len(mapping) != 200 or len(set(mapping.values())) != 200
            or any(not isinstance(i, int) or not 0 <= i < 1000 or official.get(w) != i
                   for w, i in mapping.items())):
        raise ValueError("Tiny 200 类候选集必须是 200 个不同的官方 ImageNet-1K 编号")
    return sorted(mapping.values())


def _norm(text: str) -> str:
    text = unicodedata.normalize("NFKD", text).lower().replace("_", " ")
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", text).split())


def map_wnids_to_imagenet1k(dataset_root: Path, categories: list[str]) -> dict[str, int]:
    """用Tiny ImageNet words.txt别名与权重元数据类别名精确匹配，不猜测标签。"""
    wnids_file = dataset_root / "wnids.txt"
    words_file = dataset_root / "words.txt"
    if not wnids_file.is_file() or not words_file.is_file():
        raise FileNotFoundError(f"需要Tiny ImageNet根目录中的 {wnids_file.name} 和 {words_file.name}")
    wnids = [line.strip() for line in wnids_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    words: dict[str, str] = {}
    for line in words_file.read_text(encoding="utf-8").splitlines():
        wnid, sep, names = line.partition("\t")
        if sep:
            words[wnid.strip()] = names.strip()
    if len(wnids) != 200 or any(wnid not in words for wnid in wnids):
        raise ValueError("Tiny ImageNet元数据不完整：预期200个wnid及对应words.txt名称")

    official = _official_wnid_index()
    if official is not None:
        missing_wnid = [wnid for wnid in wnids if wnid not in official]
        if missing_wnid:
            raise ValueError(f"官方WNID索引未覆盖以下Tiny类别：{missing_wnid[:12]}")
        return {wnid: official[wnid] for wnid in wnids}

    # 无官方WNID索引时回退到名称精确匹配（存在同名歧义风险）。
    # torchvision类别名称由官方权重元数据给出。将每条类别及其逗号分隔别名建索引。
    name_to_indices: dict[str, set[int]] = {}
    for index, category in enumerate(categories):
        for alias in category.split(","):
            name_to_indices.setdefault(_norm(alias), set()).add(index)
        name_to_indices.setdefault(_norm(category), set()).add(index)

    mapping: dict[str, int] = {}
    missing: list[str] = []
    ambiguous: list[str] = []
    for wnid in wnids:
        aliases = [_norm(a) for a in words[wnid].split(",") if _norm(a)]
        # Prefer the longest exact alias: a short name such as "crane" may be ambiguous,
        # while its longer WordNet synonym is usually unique.
        matches: dict[int, int] = {}
        for alias in aliases:
            for index in name_to_indices.get(alias, set()):
                matches[index] = max(matches.get(index, 0), len(alias))
        if not matches:
            missing.append(f"{wnid}: {words[wnid]}")
            continue
        best = max(matches.values())
        winners = [index for index, score in matches.items() if score == best]
        if len(winners) == 1:
            mapping[wnid] = winners[0]
        else:
            ambiguous.append(f"{wnid}: {words[wnid]} -> {winners}")
    if missing or ambiguous:
        details = "\n".join((missing + ambiguous)[:12])
        raise ValueError(
            "Tiny ImageNet类别名无法无歧义地映射到官方ResNet-18的1000类；"
            "为避免错误准确率，停止运行。请提供官方WNID索引映射。\n" + details
        )
    return mapping


class TinyImageNet200(Dataset):
    """读取官方tiny-imagenet-200解压目录的train或带标注val部分。"""

    def __init__(self, split_dir: str | Path, transform=None, categories: list[str] | None = None):
        self.split_dir = Path(split_dir).resolve()
        self.root = self.split_dir.parent
        self.split = self.split_dir.name.lower()
        if self.split not in {"train", "val"}:
            raise ValueError("split_dir末级目录必须叫 train 或 val")
        self.transform = transform
        self.wnids = [line.strip() for line in (self.root / "wnids.txt").read_text(encoding="utf-8").splitlines() if line.strip()]
        self.classes = list(self.wnids)
        if categories is None:
            raise ValueError("必须传入官方预训练权重的1000类名称")
        self.wnid_to_imagenet1k = map_wnids_to_imagenet1k(self.root, categories)
        self.class_ids = [self.wnid_to_imagenet1k[w] for w in self.wnids]
        self.samples: list[tuple[Path, int]] = []

        if self.split == "train":
            for wnid in self.wnids:
                image_dir = self.split_dir / wnid / "images"
                if not image_dir.is_dir():
                    raise FileNotFoundError(f"Tiny ImageNet训练类别图片目录不存在：{image_dir}")
                self.samples.extend((p, self.wnid_to_imagenet1k[wnid])
                                    for p in sorted(image_dir.iterdir()) if p.suffix.lower() in {".jpeg", ".jpg", ".png"})
        else:
            image_dir = self.split_dir / "images"
            annotations = self.split_dir / "val_annotations.txt"
            if not image_dir.is_dir() or not annotations.is_file():
                raise FileNotFoundError("Tiny ImageNet验证集需要 val/images 和 val_annotations.txt")
            for line in annotations.read_text(encoding="utf-8").splitlines():
                fields = line.split("\t")
                if len(fields) < 2 or fields[1] not in self.wnid_to_imagenet1k:
                    continue
                image = image_dir / fields[0]
                if image.is_file():
                    self.samples.append((image, self.wnid_to_imagenet1k[fields[1]]))
        if not self.samples:
            raise ValueError(f"没有从 {self.split_dir} 找到有效图片及标签")
        self.targets = [label for _, label in self.samples]
        self.classes_count = len(self.wnids)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, target = self.samples[index]
        with Image.open(path) as image:
            image = image.convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, target


def make_tiny_dataset(split_dir: str | Path, transform, categories: list[str], limit: int | None = None,
                      seed: int = 42):
    dataset = TinyImageNet200(split_dir, transform, categories)
    if limit is None or limit >= len(dataset):
        return dataset
    if limit <= 0:
        raise ValueError("limit必须是正数")
    by_class: dict[int, list[int]] = {}
    for index, target in enumerate(dataset.targets):
        by_class.setdefault(target, []).append(index)
    rng = random.Random(seed)
    class_ids = sorted(by_class)
    base, extra = divmod(limit, len(class_ids))
    selected: list[int] = []
    for ordinal, class_id in enumerate(class_ids):
        candidates = by_class[class_id]
        quota = min(len(candidates), base + int(ordinal < extra))
        selected.extend(rng.sample(candidates, quota))
    if len(selected) < limit:
        chosen = set(selected)
        remaining = [i for i in range(len(dataset)) if i not in chosen]
        selected.extend(rng.sample(remaining, min(limit - len(selected), len(remaining))))
    return Subset(dataset, sorted(selected))



