"""安全解压 Stanford Tiny ImageNet-200 数据包并核对核心标注文件。"""
from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip", type=Path, default=ROOT / "data" / "imagenet" / "tiny-imagenet-200.zip")
    parser.add_argument("--dest", type=Path, default=ROOT / "data" / "imagenet")
    args = parser.parse_args()
    archive = args.zip.resolve()
    destination = args.dest.resolve()
    if not archive.is_file():
        raise FileNotFoundError(f"数据压缩包不存在或尚未下载完成：{archive}")
    with zipfile.ZipFile(archive) as zf:
        bad_member = zf.testzip()
        if bad_member:
            raise RuntimeError(f"ZIP校验失败，损坏文件：{bad_member}")
        members = zf.infolist()
        for item in members:
            target = (destination / item.filename).resolve()
            if destination != target and destination not in target.parents:
                raise RuntimeError(f"压缩包包含越界路径：{item.filename}")
        zf.extractall(destination)
    root = destination / "tiny-imagenet-200"
    required = [root / "wnids.txt", root / "words.txt", root / "train", root / "val" / "images",
                root / "val" / "val_annotations.txt"]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise RuntimeError("解压完成但缺少必要文件：\n" + "\n".join(missing))
    wnids = [x for x in (root / "wnids.txt").read_text(encoding="utf-8").splitlines() if x.strip()]
    if len(wnids) != 200:
        raise RuntimeError(f"期望200个类别，实际读取{len(wnids)}个")
    train_count = sum(1 for w in wnids for p in (root / "train" / w / "images").glob("*.JPEG"))
    val_count = sum(1 for line in (root / "val" / "val_annotations.txt").read_text(encoding="utf-8").splitlines() if line.strip())
    print(f"解压并检查完成：{root}")
    print(f"类别：{len(wnids)}；训练图片：{train_count}；带标签验证图片：{val_count}")


if __name__ == "__main__":
    main()
