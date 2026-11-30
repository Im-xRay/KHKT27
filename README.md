<div align="center">

# KHKT27: TinyML Computer Vision on ESP32-S3 with YOLOv8n INT8

**Zero-Cloud Edge-AI Agricultural Produce Ripeness & Disease Sorting System**  
*Built for Vietnam National Science & Engineering Fair 2027 (**ViSEF 2027**) — Targeting **Regeneron ISEF***

**English** | [Tiếng Việt](README.vi.md) | [Project Site (GitHub Pages)](https://im-xray.github.io/KHKT27/) | [Cite (CITATION.cff)](CITATION.cff)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Hardware: ESP32-S3](https://img.shields.io/badge/Hardware-ESP32--S3%20OPI%20PSRAM-green.svg)](docs/HARDWARE_BOM.md)
[![Model: YOLOv8n INT8](https://img.shields.io/badge/Model-YOLOv8n%20INT8%20TFLite-orange.svg)](models/yolov8n_agri_192_int8.tflite)
[![Build: PlatformIO](https://img.shields.io/badge/Firmware-PlatformIO-purple.svg)](firmware/platformio.ini)

</div>

---

## 1. Overview & Engineering Goal

Manual post-harvest sorting is labor-intensive and inconsistent. **KHKT27** (`Im-xRay/KHKT27`) is an open-source **TinyML computer vision** research project (Vietnam Science & Engineering Fair — **ViSEF 2027**, aiming for **Regeneron ISEF** in Embedded Systems / Robotics & Intelligent Machines) that executes full-integer **INT8 quantized YOLOv8n (`192×192` RGB)** natively on an **ESP32-S3** microcontroller with zero cloud or host PC dependency during operation:

- **15-Class Edge Object Detection (`192×192` RGB):** Identifies ripeness stages across 6 tropical fruits (mango, dragon fruit, durian, tomato, guava, banana) and 4 common plant diseases using `YOLOv8n`.
- **Full-Integer INT8 Quantization (`TFLITE_BUILTINS_INT8`):** Compresses the trained PyTorch checkpoint (`6.17 MiB` / `6,464,547` bytes) to a `3.20 MiB` (`3,356,200` bytes) TensorFlow Lite flatbuffer (`models/yolov8n_agri_192_int8.tflite`) compiled into `firmware/include/model_data.h`.
- **ESP32-S3 OPI PSRAM & ESP-NN Execution:** Allocates a `2560 KB` (`2,621,440` bytes) tensor arena directly in 8 MB Octal SPI (OPI) PSRAM via `heap_caps_malloc(..., MALLOC_CAP_SPIRAM)` with `qio_opi`, `-DESP_NN` SIMD acceleration, and a pruned `MicroMutableOpResolver<12>`.
- **3-Bin Servo Actuation:** Runs on-device Greedy IoU Non-Maximum Suppression (NMS) and routes produce automatically into **Unripe (45°)**, **Ripe (90°)**, and **Diseased (135°)** chutes.

---

## 2. System Architecture & Engineering Highlights

```
+---------------------------+     +---------------------------+     +---------------------------+
|   Data Pipeline (PC)      | --> |  Training & Quantization  | --> |    ESP32-S3 Firmware      |
|  - agrisort collect       |     |  - agrisort train         |     |  - camera_driver.h        |
|  - agrisort clean         |     |  - agrisort export        |     |  - yolo_detector.h        |
|  - agrisort label (Otsu)  |     |  - agrisort header        |     |  - sorting_rules.h        |
+---------------------------+     +---------------------------+     +---------------------------+
                                                                                  |
                                                                                  v
                                                                   Servo Sorting Chute (45/90/135°)
```

### Key Technical Innovations
- **Single-Source YAML Configuration ([`configs/classes.yaml`](configs/classes.yaml)):** Centralizes all 15 classes, sorting bins, servo angles, and data-collection queries.
- **Leakage-Free Dataset Split ([`labeler.py`](src/agrisort/data/labeler.py)):** Splits raw images into `train`/`val` *before* 4× data augmentation, with bounding boxes bootstrapped via Otsu thresholding so validation metrics reflect real generalization.
- **Representative Dataset INT8 Calibration ([`tflite_int8.py`](src/agrisort/export/tflite_int8.py)):** Forces both `inference_input_type` and `inference_output_type` to `tf.int8` using `[0, 1]` normalized RGB calibration frames.
- **Modular C++ Firmware & Pruned TFLite Micro ([`firmware/`](firmware/)):** Separates OV2640 RGB888 capture ([`camera_driver.h`](firmware/include/camera_driver.h)), `MALLOC_CAP_SPIRAM` tensor arena + `MicroMutableOpResolver<12>` + layout-agnostic `[1, 4+C, N]` / `[1, N, 4+C]` INT8 output decoding & on-device NMS ([`yolo_detector.h`](firmware/include/yolo_detector.h)), GPIO pin mapping ([`board_pins.h`](firmware/include/board_pins.h)), and servo actuation ([`sorting_rules.h`](firmware/include/sorting_rules.h)).

> [!NOTE]
> **Development Status:** Software pipeline, INT8 model quantization, and PlatformIO C++ firmware are implemented; hardware-in-the-loop latency (`out_ms`), PSRAM `arena_used_bytes`, and FP32-vs-INT8 validation ablation benchmarks are currently under active testing for ViSEF 2027.

---

## 3. Class Taxonomy & Sorting Rules

| Class IDs | Classes | Chute Bin | Servo Angle |
|---|---|---|---|
| `0, 2, 5, 11, 13` | `mango_unripe`, `dragonfruit_unripe`, `tomato_unripe`, `guava_unripe`, `banana_unripe` | `unripe` | **45°** |
| `1, 3, 4, 6, 12, 14` | `mango_ripe`, `dragonfruit_ripe`, `durian_ripe`, `tomato_ripe`, `guava_ripe`, `banana_ripe` | `ripe` | **90°** |
| `7–10` | `disease_anthracnose`, `disease_algal_spot`, `disease_pink_fungus`, `disease_powdery_mildew` | `diseased` | **135°** |

---

## 4. Repository Structure

```
KHKT-PhanLoaiNongSan-ESP32S3/
├── configs/
│   ├── classes.yaml               # 15-class taxonomy, bins, servo angles & search queries
│   └── train.yaml                 # Training & INT8 calibration defaults
├── data/
│   └── sample_yolo/               # Ready-to-run sample dataset (75 train / 30 val)
├── docs/
│   ├── HARDWARE_BOM.md            # Hardware BOM, GPIO pinout & wiring (English)
│   ├── HARDWARE_BOM.vi.md         # Hardware BOM & wiring (Tiếng Việt)
│   ├── PIPELINE_GUIDE.md          # End-to-end CLI reference (English)
│   └── PIPELINE_GUIDE.vi.md       # End-to-end CLI reference (Tiếng Việt)
├── firmware/
│   ├── platformio.ini             # PlatformIO config (ESP32-S3 OPI PSRAM)
│   ├── include/                   # board_pins.h, camera_driver.h, sorting_rules.h, yolo_detector.h, model_data.h
│   └── src/main.cpp               # Capture -> Detect -> Actuate loop
├── models/
│   ├── yolov8n_agri_192.pt        # Pretrained YOLOv8n PyTorch checkpoint
│   └── yolov8n_agri_192_int8.tflite
├── src/agrisort/                  # Modular Python package & unified CLI
├── CONTRIBUTING.md
├── LICENSE
├── THIRD_PARTY_NOTICES.md
├── pyproject.toml
├── requirements.txt
└── requirements-train.txt
```

---

## 5. End-to-End Workflow on a Single PC

All stages—from image collection and training to firmware flashing—run through one unified environment on a standard PC.

### Step 1: Install Python Environment

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate

pip install -e .
pip install -r requirements-train.txt
```

### Step 2: Collect, Clean & Build YOLO Dataset

```bash
# 1. Collect raw images for all 15 classes defined in configs/classes.yaml
python -m agrisort collect --out data/raw --engine bing

# 2. Remove corrupt/small files, normalize to RGB JPEG, and deduplicate
python -m agrisort clean --raw-dir data/raw

# 3. Split train/val, estimate bounding boxes via Otsu, and apply 4x augmentation
python -m agrisort label --raw-dir data/raw --out-dir data/processed
```

### Step 3: Train YOLOv8n & Export INT8 TFLite + C++ Header

```bash
# Train YOLOv8n (automatically uses GPU if available, otherwise CPU)
python -m agrisort train --data data/processed/dataset.yaml --epochs 80 --device auto

# Quantize to full INT8 TFLite and regenerate firmware/include/model_data.h
python -m agrisort export \
  --weights runs/yolov8n_agri_192/weights/best.pt \
  --data data/processed/dataset.yaml \
  --out-tflite models/yolov8n_agri_192_int8.tflite \
  --out-header firmware/include/model_data.h
```

### Step 4: Quick Evaluation & Visual Simulation (Optional)

*(A balanced 15-class sample dataset `data/sample_yolo/` and pretrained models in `models/` are included for immediate testing.)*

```bash
# Evaluate INT8 TFLite accuracy & PC latency
python -m agrisort eval-tflite \
  --model models/yolov8n_agri_192_int8.tflite \
  --images data/sample_yolo/images/val \
  --out outputs/tflite_eval

# Run visual conveyor/servo simulator (batch images or live webcam)
python -m agrisort simulate --weights models/yolov8n_agri_192.pt
python -m agrisort simulate --weights models/yolov8n_agri_192.pt --webcam
```

### Step 5: Build & Flash ESP32-S3 Firmware (PlatformIO)

```bash
cd firmware
pio run --target upload
pio device monitor
```

---

## 6. Documentation & Licensing

- **English Guides:** [Pipeline Guide](docs/PIPELINE_GUIDE.md) · [Hardware BOM & Wiring](docs/HARDWARE_BOM.md)
- **Tài liệu Tiếng Việt:** [README Tiếng Việt](README.vi.md) · [Hướng dẫn Pipeline](docs/PIPELINE_GUIDE.vi.md) · [Linh kiện & Đấu nối](docs/HARDWARE_BOM.vi.md)
- **Contributing & Legal:** [Contributing](CONTRIBUTING.md) · [MIT License](LICENSE) · [Third-Party Notices](THIRD_PARTY_NOTICES.md)
