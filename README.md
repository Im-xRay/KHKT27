<div align="center">

# KHKT27: Zero-Cloud YOLOv8n INT8 on ESP32-S3

**Edge-AI Agricultural Ripeness & Disease Sorting System** · *ViSEF 2027 → Regeneron ISEF*  
*Author: **Lê Hải Thiên Phúc** ([Im-xRay](https://github.com/Im-xRay), born 2010) · Trường THPT Bà Rịa*

[**English**](README.md) · [Tiếng Việt](README.vi.md) · [Live Project Site](https://im-xray.github.io/KHKT27/) · [Pipeline Guide](docs/PIPELINE_GUIDE.md) · [Hardware BOM](docs/HARDWARE_BOM.md)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![MCU: ESP32-S3](https://img.shields.io/badge/MCU-ESP32--S3%208MB%20OPI%20PSRAM-10b981.svg)](docs/HARDWARE_BOM.md)
[![Model: YOLOv8n INT8](https://img.shields.io/badge/Model-YOLOv8n%20INT8%20(3.20%20MiB)-f59e0b.svg)](models/yolov8n_agri_192_int8.tflite)
[![Build: PlatformIO](https://img.shields.io/badge/Firmware-PlatformIO%20ESP--NN-6366f1.svg)](firmware/platformio.ini)

<br/>

<img src="docs/assets/demo_sorter.gif" alt="KHKT27 YOLOv8n INT8 Sorter Live Simulation Demo" width="760"/>

*Live INT8 TFLite inference (`33.8 ms` / `29.6 FPS` on PC CPU) driving the 3-bin servo sorting controller on real produce images.*

</div>

---

## Overview

**KHKT27** runs a 15-class **full-integer INT8 YOLOv8n (`192×192` RGB)** object detector directly on an **ESP32-S3** microcontroller—with **zero cloud, PC, or Raspberry Pi dependency** at runtime:

- **Capture:** `OV2640` acquires QVGA (`320×240`) RGB565 frames and resizes to `192×192` RGB888 in PSRAM.
- **Detect:** TensorFlow Lite Micro executes the `3.20 MiB` INT8 graph with `-DESP_NN` SIMD acceleration and on-device Greedy NMS.
- **Actuate:** Drives a 50 Hz PWM servo (`GPIO 2`) into **Unripe (`45°`)**, **Ripe (`90°`)**, or **Diseased (`135°`)** chutes.

<p align="center">
  <img src="docs/assets/architecture.png" alt="KHKT27 Edge-AI System Architecture" width="840"/>
</p>

---

## Model, Size & RAM Specs

| Component | Specification | Notes |
|---|---|---|
| **Detector** | `YOLOv8n` (`192×192×3` RGB, 15 classes) | `3.14M` params · `0.79 GFLOPs` (`11.0×` less compute vs `640×640`) |
| **Model Compression** | `6.17 MiB` `.pt` → **`3.20 MiB` INT8 `.tflite`** | **`-48.1%` size** (`3,356,200 B`) · `325` INT8 + `88` INT32 tensors (`257` ops) |
| **OPI PSRAM Budget** | **`2.90 MiB` / `8.00 MiB` (`36.2%` used)** | `2.50 MiB` Tensor Arena + `0.29 MiB` QVGA double FB + `0.11 MiB` RGB888 |
| **Internal SRAM** | `512 KB` preserved for system stack | Camera DMA, FreeRTOS, servo PWM & Serial remain in SRAM |
| **MCU & Firmware** | `ESP32-S3` (`240 MHz`, `qio_opi`, `-DESP_NN`) | Embedded Flash C-array [`model_data.h`](firmware/include/model_data.h) · PlatformIO C++ |

<details>
<summary><strong>15-Class Taxonomy & 3-Bin Servo Routing Rules</strong></summary>

| Chute Bin | Servo Angle | Classes (`configs/classes.yaml`) |
|---|---|---|
| **Unripe** (`unripe`) | **45°** | `mango_unripe`, `dragonfruit_unripe`, `tomato_unripe`, `guava_unripe`, `banana_unripe` |
| **Ripe** (`ripe`) | **90°** | `mango_ripe`, `dragonfruit_ripe`, `durian_ripe`, `tomato_ripe`, `guava_ripe`, `banana_ripe` |
| **Diseased** (`diseased`) | **135°** | `disease_anthracnose`, `disease_algal_spot`, `disease_pink_fungus`, `disease_powdery_mildew` |

</details>

---

## Performance & Benchmarks

| Benchmark | Measured Result | Scope & Environment |
|---|---|---|
| **Training Checkpoint** | **`39.5%` mAP@50** · `27.0%` mAP@50-95 · `56.1%` Recall | Best Epoch 27/47 (`yolov8n_agri_192.pt`, preliminary Otsu auto-labeled set) |
| **Sample Val (`30` imgs)** | **`66.1%` mAP@50** · `45.6%` mAP@50-95 · `70.9%` Recall | `data/sample_yolo/images/val` (PyTorch FP32, `192×192`) |
| **3-Bin Chute Routing** | **80.0% FP32** (`16/20`) · **86.7% INT8** (`13/15`) | Top-1 bin accuracy on detected val frames (`conf ≥ 0.35`); **`100%` (`14/14`) FP32–INT8 agreement** |
| **PC CPU Throughput** | **PyTorch:** `100.0 ms` (`10.0 FPS`) → **INT8 1T:** **`33.8 ms` (`29.6 FPS`)** · **4T:** **`25.5 ms` (`39.2 FPS`)** | `Intel Core i3-4030U @ 1.90 GHz` (`ai-edge-litert` XNNPACK, steady-state median) |
| **ESP32-S3 HIL Latency** | **Pending hardware capture** (`out_ms`, `arena_used_bytes`) | Serial benchmark instrumented in [`main.cpp`](firmware/src/main.cpp) for ViSEF 2027 |

<p align="center">
  <img src="docs/assets/performance_charts.png" alt="Training Convergence, Model Compression, Memory Budget and Throughput Charts" width="840"/>
</p>

---

## Visual Detection Showcase

Side-by-side bounding boxes from **INT8 TFLite** (solid amber/green, `conf ≥ 0.35`) and **PyTorch FP32** (dashed cyan) on real produce images in `data/sample_yolo/`:

<p align="center">
  <img src="docs/assets/detections_grid.png" alt="Verified PyTorch FP32 vs INT8 TFLite Detections on Real Produce" width="840"/>
</p>

> [!NOTE]
> The current weights (`yolov8n_agri_192.pt`) are an initial baseline trained on web-crawled Otsu auto-labels (`47` CPU epochs). Curated dataset re-annotation and ESP32-S3 hardware-in-the-loop timing (`out_ms`) are actively underway for ViSEF 2027.

---

## Quick Start

```bash
# 1. Install package & run offline evaluation / visual simulator on included sample data
pip install -e .
python -m agrisort eval-tflite --model models/yolov8n_agri_192_int8.tflite --images data/sample_yolo/images/val
python -m agrisort simulate --weights models/yolov8n_agri_192.pt

# 2. Build & flash ESP32-S3 firmware (PlatformIO)
cd firmware && pio run --target upload && pio device monitor
```

Full CLI stages (`collect` → `clean` → `label` → `train` → `export` → `header`) and wiring diagrams:
- **English:** [Pipeline Guide](docs/PIPELINE_GUIDE.md) · [Hardware BOM & Wiring](docs/HARDWARE_BOM.md)
- **Tiếng Việt:** [README Tiếng Việt](README.vi.md) · [Hướng dẫn Pipeline](docs/PIPELINE_GUIDE.vi.md) · [Linh kiện & Đấu nối](docs/HARDWARE_BOM.vi.md)
- **Legal & Citation:** [Citation](CITATION.cff) · [Contributing](CONTRIBUTING.md) · [MIT License](LICENSE) · [Third-Party Notices](THIRD_PARTY_NOTICES.md)
