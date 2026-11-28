"""Export YOLOv8 PyTorch/SavedModel checkpoints to full-integer INT8 TFLite."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterator
import cv2
import numpy as np

from agrisort.config import REPO_ROOT, load_taxonomy, load_train_config
from agrisort.export.header_gen import write_cpp_header


def representative_dataset_gen(val_images_dir: Path, img_size: int, limit: int) -> Iterator[list[np.ndarray]]:
    """Yield calibrated RGB float32 tensors in [0, 1] for TFLite INT8 calibration."""
    for img_path in sorted(val_images_dir.glob("*.jpg"))[:limit]:
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        rgb = cv2.cvtColor(cv2.resize(img, (img_size, img_size)), cv2.COLOR_BGR2RGB)
        tensor = np.expand_dims(rgb.astype(np.float32) / 255.0, axis=0)
        yield [tensor]


def export_saved_model_to_int8(
    saved_model_dir: Path,
    val_images_dir: Path,
    output_tflite: Path,
    img_size: int,
    rep_samples: int,
) -> Path:
    """Quantize a TensorFlow SavedModel to full INT8 TFLite."""
    import tensorflow as tf

    converter = tf.lite.TFLiteConverter.from_saved_model(str(saved_model_dir))
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = lambda: representative_dataset_gen(val_images_dir, img_size, rep_samples)
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8

    tflite_bytes = converter.convert()
    output_tflite.parent.mkdir(parents=True, exist_ok=True)
    output_tflite.write_bytes(tflite_bytes)
    return output_tflite


def export_pt_via_ultralytics(
    weights_pt: Path,
    data_yaml: Path,
    output_tflite: Path,
    img_size: int,
) -> Path:
    """Export YOLOv8 .pt directly through Ultralytics INT8 TFLite exporter."""
    from ultralytics import YOLO

    model = YOLO(str(weights_pt))
    exported = Path(model.export(format="tflite", imgsz=img_size, int8=True, device="cpu", data=str(data_yaml)))
    output_tflite.parent.mkdir(parents=True, exist_ok=True)
    output_tflite.write_bytes(exported.read_bytes())
    return output_tflite


def main() -> None:
    taxonomy = load_taxonomy()
    train_cfg = load_train_config()
    q_cfg = train_cfg.get("quantization", {})

    parser = argparse.ArgumentParser(description="Export trained model to INT8 TFLite and firmware C++ header.")
    parser.add_argument("--weights", type=Path, default=REPO_ROOT / "models" / "yolov8n_agri_192.pt", help="PyTorch .pt")
    parser.add_argument("--saved-model", type=Path, default=None, help="Optional TF SavedModel directory")
    parser.add_argument(
        "--data",
        type=Path,
        default=REPO_ROOT / "data" / "sample_yolo" / "dataset.yaml",
        help="Dataset YAML (used by Ultralytics exporter)",
    )
    parser.add_argument(
        "--val-images",
        type=Path,
        default=REPO_ROOT / "data" / "sample_yolo" / "images" / "val",
        help="Calibration images for SavedModel quantization",
    )
    parser.add_argument(
        "--out-tflite",
        type=Path,
        default=REPO_ROOT / "models" / "yolov8n_agri_192_int8.tflite",
        help="Destination .tflite path",
    )
    parser.add_argument(
        "--out-header",
        type=Path,
        default=REPO_ROOT / "firmware" / "include" / "model_data.h",
        help="Destination C++ header path",
    )
    parser.add_argument("--skip-header", action="store_true", help="Do not regenerate model_data.h")
    args = parser.parse_args()

    if args.saved_model is not None:
        tflite_path = export_saved_model_to_int8(
            args.saved_model,
            args.val_images,
            args.out_tflite,
            taxonomy.image_size,
            int(q_cfg.get("representative_samples", 100)),
        )
    else:
        tflite_path = export_pt_via_ultralytics(args.weights, args.data, args.out_tflite, taxonomy.image_size)

    print(f"Saved INT8 TFLite: {tflite_path} ({tflite_path.stat().st_size / 1024:.2f} KB)")
    if not args.skip_header:
        header = write_cpp_header(tflite_path, args.out_header)
        print(f"Updated header: {header}")


if __name__ == "__main__":
    main()
