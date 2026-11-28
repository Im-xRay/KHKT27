"""Train and validate YOLOv8n for agricultural produce sorting."""

from __future__ import annotations

import argparse
from pathlib import Path

from agrisort.config import REPO_ROOT, load_train_config


def resolve_device(requested: str) -> str:
    if requested != "auto":
        return requested
    import torch

    return "0" if torch.cuda.is_available() else "cpu"


def train_model(
    data_yaml: Path,
    weights: str | None = None,
    epochs: int | None = None,
    batch: int | None = None,
    imgsz: int | None = None,
    device: str = "auto",
    run_dir: Path = REPO_ROOT / "runs",
    run_name: str = "yolov8n_agri_192",
) -> Path:
    """Run YOLOv8 training and validation using configs/train.yaml defaults."""
    from ultralytics import YOLO

    cfg = load_train_config()
    m_cfg = cfg.get("model", {})
    t_cfg = cfg.get("train", {})

    resolved_device = resolve_device(device if device != "auto" else str(t_cfg.get("device", "auto")))
    base_weights = weights or str(m_cfg.get("base_weights", "yolov8n.pt"))
    img_size = imgsz or int(m_cfg.get("imgsz", 192))

    model = YOLO(base_weights)
    model.train(
        data=str(data_yaml),
        epochs=epochs or int(t_cfg.get("epochs", 80)),
        imgsz=img_size,
        batch=batch or int(t_cfg.get("batch", 32)),
        patience=int(t_cfg.get("patience", 20)),
        optimizer=str(t_cfg.get("optimizer", "AdamW")),
        lr0=float(t_cfg.get("lr0", 0.001)),
        lrf=float(t_cfg.get("lrf", 0.01)),
        weight_decay=float(t_cfg.get("weight_decay", 0.0005)),
        cos_lr=bool(t_cfg.get("cos_lr", True)),
        close_mosaic=int(t_cfg.get("close_mosaic", 10)),
        workers=int(t_cfg.get("workers", 4)),
        device=resolved_device,
        project=str(run_dir),
        name=run_name,
        exist_ok=True,
    )

    metrics = model.val()
    print(f"Validation mAP50={metrics.box.map50:.4f}, mAP50-95={metrics.box.map:.4f}")
    return run_dir / run_name / "weights" / "best.pt"


def main() -> None:
    parser = argparse.ArgumentParser(description="Train YOLOv8n agricultural sorting model.")
    parser.add_argument(
        "--data",
        type=Path,
        default=REPO_ROOT / "data" / "sample_yolo" / "dataset.yaml",
        help="Path to YOLO dataset.yaml",
    )
    parser.add_argument("--weights", type=str, default=None, help="Initial checkpoint (default from train.yaml)")
    parser.add_argument("--epochs", type=int, default=None, help="Training epochs override")
    parser.add_argument("--batch", type=int, default=None, help="Batch size override")
    parser.add_argument("--imgsz", type=int, default=None, help="Input resolution override")
    parser.add_argument("--device", type=str, default="auto", help="'auto', 'cpu', or GPU index")
    parser.add_argument("--run-dir", type=Path, default=REPO_ROOT / "runs", help="Training runs directory")
    parser.add_argument("--name", type=str, default="yolov8n_agri_192", help="Run name")
    args = parser.parse_args()

    best = train_model(
        data_yaml=args.data,
        weights=args.weights,
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        device=args.device,
        run_dir=args.run_dir,
        run_name=args.name,
    )
    print(f"Best weights: {best}")


if __name__ == "__main__":
    main()
