# End-to-End Pipeline Guide

All stages run through a single unified CLI on a standard PC: `python -m agrisort <command>`.

---

## 1. Collect Raw Images

Downloads images for all 15 classes using the search queries in `configs/classes.yaml`:

```bash
python -m agrisort collect --out data/raw --engine bing --min-side 120
```

Target specific classes or switch to Google:

```bash
python -m agrisort collect --engine google --classes durian_ripe disease_anthracnose
```

---

## 2. Clean & Deduplicate

Removes corrupt files and images smaller than `80px`, converts all valid images to 3-channel RGB JPEG, and removes perceptual-hash duplicates:

```bash
python -m agrisort clean --raw-dir data/raw --min-side 80
```

---

## 3. Auto-Label, Split & Augment

Splits each class **before** augmentation (80/20 by default) to prevent data leakage, estimates bounding boxes using Otsu thresholding, resizes to `192x192`, and applies 4x augmentation:

```bash
python -m agrisort label --raw-dir data/raw --out-dir data/processed --train-ratio 0.8
```

> **Note:** Otsu contour auto-labeling works best on clean single-object backgrounds. For cluttered conveyor environments, refine labels with LabelImg or Roboflow before training.

Generate class distribution plots and sample grids:

```bash
python -m agrisort visualize --dataset data/processed --out-dir outputs/visualizations
```

---

## 4. Train YOLOv8n

Uses defaults from `configs/train.yaml` (`--device auto` uses GPU if available, otherwise CPU):

```bash
python -m agrisort train --data data/processed/dataset.yaml --epochs 80 --device auto
```

Quick smoke test on the included sample dataset:

```bash
python -m agrisort train --data data/sample_yolo/dataset.yaml --epochs 5 --device auto
```

---

## 5. Export INT8 TFLite & Generate C++ Header

Exports PyTorch `.pt` (or `--saved-model`) to full-integer INT8 `.tflite` and regenerates `firmware/include/model_data.h`:

```bash
python -m agrisort export \
  --weights runs/yolov8n_agri_192/weights/best.pt \
  --data data/processed/dataset.yaml \
  --out-tflite models/yolov8n_agri_192_int8.tflite \
  --out-header firmware/include/model_data.h
```

Regenerate `model_data.h` alone from an existing `.tflite` file:

```bash
python -m agrisort header \
  --tflite models/yolov8n_agri_192_int8.tflite \
  --out firmware/include/model_data.h
```

---

## 6. Flash ESP32-S3 Firmware

```bash
cd firmware
pio run --target upload
pio device monitor
```
