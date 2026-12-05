<div align="center">

# KHKT27: YOLOv8n INT8 Không Cloud trên ESP32-S3

**Hệ thống TinyML Phân loại Độ chín & Bệnh hại Nông sản tại Biên** · *ViSEF 2027 → Regeneron ISEF*  
*Tác giả: **Lê Hải Thiên Phúc** ([Im-xRay](https://github.com/Im-xRay), sinh năm 2010) · Trường THPT Bà Rịa*

[English](README.md) · **Tiếng Việt** · [Trang giới thiệu](https://im-xray.github.io/KHKT27/) · [Hướng dẫn Pipeline](docs/PIPELINE_GUIDE.vi.md) · [Linh kiện & Đấu nối](docs/HARDWARE_BOM.vi.md)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![MCU: ESP32-S3](https://img.shields.io/badge/MCU-ESP32--S3%208MB%20OPI%20PSRAM-10b981.svg)](docs/HARDWARE_BOM.vi.md)
[![Model: YOLOv8n INT8](https://img.shields.io/badge/Model-YOLOv8n%20INT8%20(3.20%20MiB)-f59e0b.svg)](models/yolov8n_agri_192_int8.tflite)
[![Build: PlatformIO](https://img.shields.io/badge/Firmware-PlatformIO%20ESP--NN-6366f1.svg)](firmware/platformio.ini)

<br/>

<img src="docs/assets/demo_sorter.gif" alt="Demo Mô phỏng Phân loại YOLOv8n INT8 KHKT27" width="760"/>

*Nhận diện nông sản & bệnh lá theo thời gian thực (`2.73 ms` INT8 1T trên CPU PC) điều khiển bộ gạt servo 3 luồng.*

</div>

---

## Tổng quan (Overview)

**KHKT27** chạy trực tiếp mô hình phát hiện vật thể **YOLOv8n INT8 (`192×192` RGB, 15 lớp)** trên vi điều khiển **ESP32-S3** — **không cần máy tính chủ, Raspberry Pi hay Internet** khi vận hành:

- **Thu ảnh:** Camera `OV2640` chụp QVGA (`320×240`) RGB565 và resize về `192×192` RGB888 trong PSRAM (`108 KB`).
- **Suy luận tại biên:** TensorFlow Lite Micro chạy đồ thị INT8 `3.20 MiB` với tăng tốc `-DESP_NN` SIMD và Greedy NMS trên chip.
- **Điều hướng 3 luồng:** Điều khiển Servo PWM 50 Hz (`GPIO 2`) phân vào **Chưa chín (`45°`)**, **Chín chuẩn (`90°`)** hoặc **Nhiễm bệnh (`135°`)**.

<p align="center">
  <img src="docs/assets/architecture.png" alt="Kiến trúc Hệ thống Edge-AI KHKT27" width="840"/>
</p>

---

## Thông số Mô hình, Kích thước & RAM

| Thành phần | Thông số đo thực tế | Ghi chú kỹ thuật |
|---|---|---|
| **Mô hình** | `YOLOv8n` (`192×192×3` RGB, 15 lớp) | `3,141,405` tham số (`130` layer) · `0.79 GFLOPs` (giảm `11.1×` so với `8.77` @ `640px`) |
| **Nén INT8** | `6.17 MiB` `.pt` → **`3.20 MiB` INT8 `.tflite`** | **Giảm `48.1%` dung lượng** (`3,356,200 B`) · `325` INT8 + `88` INT32 (`413` tensor, `261` ops) |
| **OPI PSRAM** | **`2.90 MiB` / `8.00 MiB` (`36.2%` sử dụng)** | `2.50 MiB` Tensor Arena + `0.29 MiB` double FB QVGA + `0.11 MiB` RGB888 |
| **SRAM nội bộ** | Giữ trống `512 KB` cho hệ thống | Dành cho Camera DMA, FreeRTOS, PWM Servo & Serial |
| **Vi điều khiển** | `ESP32-S3` (`240 MHz`, `qio_opi`, `-DESP_NN`) | Nhúng mảng C [`model_data.h`](firmware/include/model_data.h) trong Flash · PlatformIO C++ |

<details>
<summary><strong>15 Lớp Phân loại & Luật Điều hướng Servo</strong></summary>

| Luồng phân loại | Góc Servo | Danh sách lớp ([`configs/classes.yaml`](configs/classes.yaml)) |
|---|---|---|
| **Chưa chín** (`unripe`) | **45°** | `mango_unripe`, `dragonfruit_unripe`, `tomato_unripe`, `guava_unripe`, `banana_unripe` |
| **Chín chuẩn** (`ripe`) | **90°** | `mango_ripe`, `dragonfruit_ripe`, `durian_ripe`, `tomato_ripe`, `guava_ripe`, `banana_ripe` |
| **Nhiễm bệnh** (`diseased`) | **135°** | `disease_anthracnose`, `disease_algal_spot`, `disease_pink_fungus`, `disease_powdery_mildew` |

</details>

---

## Hiệu năng & Kết quả Đo đạc (Performance)

| Hạng mục đo | Kết quả ghi nhận | Phạm vi & Môi trường |
|---|---|---|
| **Baseline Checkpoint** | **`39.5%` mAP@50** · `27.0%` mAP@50-95 · `56.1%` Recall | Epoch tốt nhất 27/47 (`models/yolov8n_agri_192.pt`, bản nền Otsu CPU) |
| **Tập CLIP (`506` ảnh sạch)** | **`39.6%` mAP@50** · `22.8%` mAP@50-95 · `56.7%` Precision | Epoch tốt nhất 47/67 (`dataset_builder`, lọc `ViT-H-14-378 dfn5b`, `1604` train / `420` val) |
| **Tập mẫu Val (`30` ảnh)** | **`66.1%` mAP@50** · `80.0%` FP32 (`16/20`) · `86.7%` INT8 (`13/15`) | `data/sample_yolo/images/val` · **trùng khớp `100%` (`14/14`)** giữa FP32 & INT8 |
| **Tốc độ PC (Steady-State)** | **PyTorch CPU:** `6.64 ms` (`150.5 FPS`) · **GPU:** `3.27 ms` (`306.0 FPS`)<br/>**INT8 1T:** **`2.73 ms` (`365.7 FPS`)** · **4T:** **`2.00 ms` (`500.3 FPS`)** | `Intel Core i5-14600KF` (`ai-edge-litert` XNNPACK) & `NVIDIA RTX 5060 Ti` (`192×192`, warmup 20 lượt) |
| **Độ trễ ESP32-S3 thật** | **Pending HIL (Chờ đo thực tế)** (`out_ms`, `arena_used_bytes`) | Đã gắn timer Serial trong [`main.cpp`](firmware/src/main.cpp) phục vụ ViSEF 2027 |

<p align="center">
  <img src="docs/assets/performance_charts.png" alt="Biểu đồ Hội tụ Huấn luyện, Nén Mô hình, Bộ nhớ và Tốc độ" width="840"/>
</p>

---

## Ảnh Kết quả Nhận diện Thực tế

Kết quả suy luận thực tế trên 6 mẫu nông sản & bệnh lá đã kiểm tra trực quan từ bộ ảnh lọc bằng **CLIP (`ViT-H-14-378 dfn5b`)** kèm góc điều khiển Servo tương ứng (`45°` Chưa chín, `90°` Chín chuẩn, `135°` Nhiễm bệnh):

<p align="center">
  <img src="docs/assets/detections_grid.png" alt="Kết quả Nhận diện Thực tế trên Mẫu Nông sản và Bệnh lá" width="840"/>
</p>

> [!NOTE]
> Cả trọng số nhúng hiện tại (`models/yolov8n_agri_192_int8.tflite`) và đợt huấn luyện mới trên tập lọc CLIP (`dataset_builder/`) đều đang dùng gán nhãn tự động Otsu một khung. Nhóm đang nâng cấp bước gán nhãn hộp (zero-shot box detection) và đo thực nghiệm trên phần cứng ESP32-S3 thật (`out_ms`) cho hồ sơ ViSEF 2027.

---

## Chạy nhanh (Quick Start)

```bash
# 1. Cài đặt và chạy đánh giá / mô phỏng trên tập mẫu có sẵn
pip install -e .
python -m agrisort eval-tflite --model models/yolov8n_agri_192_int8.tflite --images data/sample_yolo/images/val
python -m agrisort simulate --weights models/yolov8n_agri_192.pt

# 2. Tùy chọn: chạy pipeline cào và lọc ảnh sạch bằng CLIP ViT-H-14-378
python -u dataset_builder/pipeline.py

# 3. Biên dịch & nạp Firmware ESP32-S3 (PlatformIO)
cd firmware && pio run --target upload && pio device monitor
```

Xem chi tiết toàn bộ quy trình CLI (`collect` → `clean` → `label` → `train` → `export` → `header`) và sơ đồ mạch:
- **Tiếng Việt:** [Hướng dẫn Pipeline](docs/PIPELINE_GUIDE.vi.md) · [Linh kiện & Đấu nối](docs/HARDWARE_BOM.vi.md)
- **English:** [English README](README.md) · [Pipeline Guide](docs/PIPELINE_GUIDE.md) · [Hardware BOM](docs/HARDWARE_BOM.md)
- **Bản quyền & Trích dẫn:** [CITATION.cff](CITATION.cff) · [Contributing](CONTRIBUTING.md) · [MIT License](LICENSE) · [Third-Party Notices](THIRD_PARTY_NOTICES.md)
