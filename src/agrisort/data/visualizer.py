"""Visualize class distribution and sample bounding boxes for a YOLO dataset."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from agrisort.config import REPO_ROOT, load_taxonomy


def count_labels(label_dir: Path) -> Counter[int]:
    counts: Counter[int] = Counter()
    if not label_dir.exists():
        return counts
    for txt in label_dir.glob("*.txt"):
        for line in txt.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split()
            if len(parts) >= 5:
                counts[int(parts[0])] += 1
    return counts


def plot_distribution(dataset_dir: Path, out_path: Path) -> None:
    taxonomy = load_taxonomy()
    tr = count_labels(dataset_dir / "labels" / "train")
    va = count_labels(dataset_dir / "labels" / "val")

    ids = [c.id for c in taxonomy.classes]
    labels = [c.name for c in taxonomy.classes]
    x = np.arange(len(ids))
    width = 0.38

    fig, ax = plt.subplots(figsize=(14, 5.5))
    ax.bar(x - width / 2, [tr.get(i, 0) for i in ids], width, label="Train", color="#2f6fed")
    ax.bar(x + width / 2, [va.get(i, 0) for i in ids], width, label="Val", color="#f59e0b")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=40, ha="right", fontsize=8)
    ax.set_ylabel("Sample count")
    ax.set_title("Class Distribution (Train vs Val)")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), dpi=150)
    plt.close(fig)


def plot_sample_grid(dataset_dir: Path, out_path: Path, cell_size: int = 128) -> None:
    taxonomy = load_taxonomy()
    img_dir = dataset_dir / "images" / "train"
    lbl_dir = dataset_dir / "labels" / "train"

    first_per_class: dict[int, tuple[Path, str]] = {}
    for lbl in sorted(lbl_dir.glob("*.txt")):
        lines = lbl.read_text(encoding="utf-8").splitlines()
        if not lines:
            continue
        parts = lines[0].split()
        if len(parts) < 5:
            continue
        cls_id = int(parts[0])
        if cls_id not in first_per_class:
            img_path = img_dir / f"{lbl.stem}.jpg"
            if img_path.exists():
                first_per_class[cls_id] = (img_path, lines[0])

    cols, rows, gap = 5, 3, 6
    canvas = np.full(
        (rows * (cell_size + gap) + gap, cols * (cell_size + gap) + gap, 3),
        245,
        dtype=np.uint8,
    )

    for cls in taxonomy.classes:
        r, c = divmod(cls.id, cols)
        y0, x0 = gap + r * (cell_size + gap), gap + c * (cell_size + gap)
        if cls.id in first_per_class:
            img_path, line = first_per_class[cls.id]
            img = cv2.imread(str(img_path))
            if img is not None:
                _, xc, yc, bw, bh = (float(v) for v in line.split()[:5])
                ih, iw = img.shape[:2]
                cv2.rectangle(
                    img,
                    (int((xc - bw / 2) * iw), int((yc - bh / 2) * ih)),
                    (int((xc + bw / 2) * iw), int((yc + bh / 2) * ih)),
                    cls.color_bgr,
                    2,
                )
                tile = cv2.resize(img, (cell_size, cell_size))
                canvas[y0 : y0 + cell_size, x0 : x0 + cell_size] = tile
        cv2.putText(canvas, f"{cls.id}:{cls.name[:13]}", (x0 + 3, y0 + 13), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (20, 20, 20), 1)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate dataset class distribution and sample grid.")
    parser.add_argument("--dataset", type=Path, default=REPO_ROOT / "data" / "sample_yolo", help="YOLO dataset root")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "outputs" / "visualizations", help="Output folder")
    args = parser.parse_args()

    plot_distribution(args.dataset, args.out_dir / "class_distribution.png")
    plot_sample_grid(args.dataset, args.out_dir / "sample_grid.jpg")
    print(f"Saved visualizations to {args.out_dir}")


if __name__ == "__main__":
    main()
