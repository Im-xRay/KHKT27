"""Leakage-free train/val splitting, Otsu auto-labeling, and 4x augmentation."""

from __future__ import annotations

import argparse
import random
from pathlib import Path
import cv2
import numpy as np
import yaml

from agrisort.config import REPO_ROOT, load_taxonomy


def estimate_primary_bbox(img: np.ndarray) -> tuple[float, float, float, float]:
    """Estimate normalized YOLO bounding box (xc, yc, w, h) via Otsu contour extraction."""
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, mask = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return (0.5, 0.5, 0.82, 0.82)

    largest = max(contours, key=cv2.contourArea)
    x, y, bw, bh = cv2.boundingRect(largest)
    xc = max(0.05, min(0.95, (x + bw / 2.0) / w))
    yc = max(0.05, min(0.95, (y + bh / 2.0) / h))
    wn = max(0.10, min(0.90, bw / w))
    hn = max(0.10, min(0.90, bh / h))
    return (xc, yc, wn, hn)


def make_augmented_variants(
    img: np.ndarray, bbox: tuple[float, float, float, float]
) -> list[tuple[np.ndarray, tuple[float, float, float, float]]]:
    """Generate 4 geometry-consistent variants: original, flip-H, bright+, dark+flip-V."""
    xc, yc, bw, bh = bbox
    return [
        (img.copy(), bbox),
        (cv2.flip(img, 1), (1.0 - xc, yc, bw, bh)),
        (cv2.convertScaleAbs(img, alpha=1.2, beta=0), bbox),
        (cv2.flip(cv2.convertScaleAbs(img, alpha=0.85, beta=0), 0), (xc, 1.0 - yc, bw, bh)),
    ]


def build_yolo_dataset(
    raw_dir: Path,
    out_dir: Path,
    train_ratio: float = 0.8,
    seed: int = 42,
) -> tuple[int, int]:
    """Split raw images per class BEFORE augmentation to prevent train/val leakage."""
    taxonomy = load_taxonomy()
    img_size = taxonomy.image_size
    rng = random.Random(seed)

    for split in ("train", "val"):
        for sub in ("images", "labels"):
            target = out_dir / sub / split
            target.mkdir(parents=True, exist_ok=True)
            for old in target.glob("*.*"):
                old.unlink()

    split_records: dict[str, list[tuple[np.ndarray, int, tuple[float, float, float, float]]]] = {
        "train": [],
        "val": [],
    }

    for cls in taxonomy.classes:
        class_dir = raw_dir / cls.name
        if not class_dir.exists():
            print(f"skip: missing folder {class_dir}")
            continue

        images = sorted(class_dir.glob("*.jpg"))
        if not images:
            print(f"skip: no JPEGs in {class_dir}")
            continue

        rng.shuffle(images)
        n_train = int(len(images) * train_ratio)
        if n_train == len(images) and len(images) > 1:
            n_train -= 1

        raw_splits = {"train": images[:n_train], "val": images[n_train:]}
        for split_name, paths in raw_splits.items():
            for path in paths:
                img = cv2.imread(str(path))
                if img is None:
                    continue
                resized = cv2.resize(img, (img_size, img_size), interpolation=cv2.INTER_AREA)
                bbox = estimate_primary_bbox(resized)
                for aug_img, aug_bbox in make_augmented_variants(resized, bbox):
                    split_records[split_name].append((aug_img, cls.id, aug_bbox))

    for split_name, records in split_records.items():
        rng.shuffle(records)
        for idx, (img, cls_id, (xc, yc, bw, bh)) in enumerate(records):
            cv2.imwrite(str(out_dir / "images" / split_name / f"{idx:05d}.jpg"), img)
            (out_dir / "labels" / split_name / f"{idx:05d}.txt").write_text(
                f"{cls_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}\n",
                encoding="utf-8",
            )

    dataset_yaml = {
        "path": out_dir.resolve().as_posix(),
        "train": "images/train",
        "val": "images/val",
        "nc": len(taxonomy.classes),
        "names": taxonomy.names,
    }
    with (out_dir / "dataset.yaml").open("w", encoding="utf-8") as fh:
        yaml.safe_dump(dataset_yaml, fh, sort_keys=False)

    n_tr, n_va = len(split_records["train"]), len(split_records["val"])
    print(f"Built YOLO dataset at {out_dir}: train={n_tr}, val={n_va}")
    return n_tr, n_va


def main() -> None:
    parser = argparse.ArgumentParser(description="Build leakage-free YOLO dataset with Otsu auto-labels.")
    parser.add_argument("--raw-dir", type=Path, default=REPO_ROOT / "data" / "raw", help="Cleaned raw images")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "data" / "processed", help="YOLO dataset output")
    parser.add_argument("--train-ratio", type=float, default=0.8, help="Train split ratio")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    build_yolo_dataset(args.raw_dir, args.out_dir, train_ratio=args.train_ratio, seed=args.seed)


if __name__ == "__main__":
    main()
