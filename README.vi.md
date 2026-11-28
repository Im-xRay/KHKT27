<div align="center">

# Dự án KHKT: Hệ thống AI Thị giác Phân loại Độ chín & Nhận diện Bệnh Nông sản trên ESP32-S3

**Tên đề tài:** Nghiên cứu và chế tạo hệ thống AI thị giác biên (Edge AI) tự động phân loại độ chín và phát hiện bệnh hại nông sản ứng dụng vi điều khiển ESP32-S3.

[English](README.md) | **Tiếng Việt**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Hardware: ESP32-S3](https://img.shields.io/badge/Hardware-ESP32--S3%20OPI%20PSRAM-green.svg)](docs/HARDWARE_BOM.vi.md)
[![Model: YOLOv8n INT8](https://img.shields.io/badge/Model-YOLOv8n%20INT8%20TFLite-orange.svg)](models/yolov8n_agri_192_int8.tflite)
[![Build: PlatformIO](https://img.shields.io/badge/Firmware-PlatformIO-purple.svg)](firmware/platformio.ini)

</div>

---

## 1. Giới thiệu & Mục tiêu Nghiên cứu

Trong khâu thu hoạch và sơ chế nông sản quy mô nhỏ và vừa, việc phân loại thủ công tốn nhiều nhân công và dễ sai sót do cảm tính. Đề tài xây dựng một hệ thống **xử lý trực tiếp tại biên (Edge Computing)** không cần máy tính chủ hay kết nối Internet khi vận hành:

- **Nhận diện 15 lớp nông sản & bệnh hại** từ ảnh camera `OV2640` bằng mô hình `YOLOv8n` kích thước `192×192`.
- **Lượng tử hóa toàn phần INT8 (Full-Integer TFLite)** để thu gọn mô hình xuống `~3.3 MB`, chạy trực tiếp trong PSRAM 8 MB của **ESP32-S3**.
- **Điều khiển cơ cấu Servo 3 luồng** tự động phân tách nông sản thành 3 nhóm: **Chưa chín (45°)**, **Chín đạt chuẩn (90°)** và **Nhiễm bệnh (135°)**.

---

## 2. Kiến trúc Hệ thống

```
┌──────────────────────────┐     ┌──────────────────────────┐     ┌──────────────────────────┐
│  Pipeline Dữ liệu (PC)   │ ──► │  Huấn luyện & Lượng tử   │ ──► │   Firmware ESP32-S3      │
│  - agrisort collect      │     │  - agrisort train        │     │  - camera_driver.h       │
│  - agrisort clean        │     │  - agrisort export       │     │  - yolo_detector.h       │
│  - agrisort label (Otsu) │     │  - agrisort header       │     │  - sorting_rules.h       │
└──────────────────────────┘     └──────────────────────────┘     └──────────────────────────┘
                                                                               │
                                                                               ▼
                                                                  Servo gạt 3 luồng (45/90/135°)
```

### Điểm nổi bật về Kỹ thuật
- **Cấu hình YAML thống nhất ([`configs/classes.yaml`](configs/classes.yaml)):** Tập trung toàn bộ 15 lớp, luật gán luồng servo và từ khóa thu thập ảnh tại một nơi duy nhất.
- **Chống rò rỉ dữ liệu ([`labeler.py`](src/agrisort/data/labeler.py)):** Chia tập `train`/`val` trên ảnh gốc *trước khi* thực hiện tăng cường dữ liệu 4×.
- **Firmware C++ tách lớp rõ ràng ([`firmware/`](firmware/)):** Tách riêng driver camera (`camera_driver.h`), bộ suy luận TFLite Micro + NMS (`yolo_detector.h`), cấu hình chân GPIO (`board_pins.h`) và quy tắc phân loại (`sorting_rules.h`).

---

## 3. Bộ 15 Lớp Phân loại & Quy tắc Điều hướng Servo

| Nhóm ID | Phân loại chi tiết | Luồng phân loại | Góc Servo |
|---|---|---|---|
| `0, 2, 5, 11, 13` | `mango_unripe`, `dragonfruit_unripe`, `tomato_unripe`, `guava_unripe`, `banana_unripe` | Chưa chín (`unripe`) | **45°** |
| `1, 3, 4, 6, 12, 14` | `mango_ripe`, `dragonfruit_ripe`, `durian_ripe`, `tomato_ripe`, `guava_ripe`, `banana_ripe` | Chín chuẩn (`ripe`) | **90°** |
| `7–10` | `disease_anthracnose`, `disease_algal_spot`, `disease_pink_fungus`, `disease_powdery_mildew` | Bệnh hại (`diseased`) | **135°** |

---

## 4. Quy trình Thực hiện trên 1 Máy tính (PC)

Toàn bộ các bước từ thu thập ảnh, tiền xử lý, huấn luyện đến nạp firmware đều chạy thống nhất trên một máy tính thông thường.

### Bước 1: Cài đặt môi trường Python

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate

pip install -e .
pip install -r requirements-train.txt
```

### Bước 2: Thu thập, làm sạch & tạo dữ liệu YOLO

```bash
# 1. Thu thập ảnh thô theo 15 lớp trong configs/classes.yaml
python -m agrisort collect --out data/raw --engine bing

# 2. Lọc ảnh lỗi, chuẩn hóa RGB JPEG và khử trùng lặp
python -m agrisort clean --raw-dir data/raw

# 3. Chia train/val, tự động gán nhãn Otsu và tăng cường dữ liệu 4x
python -m agrisort label --raw-dir data/raw --out-dir data/processed
```

### Bước 3: Huấn luyện & Xuất mô hình INT8 cho ESP32-S3

```bash
# Huấn luyện YOLOv8n (tự chọn GPU nếu có, hoặc chạy CPU)
python -m agrisort train --data data/processed/dataset.yaml --epochs 80 --device auto

# Lượng tử hóa sang INT8 TFLite và sinh lại firmware/include/model_data.h
python -m agrisort export \
  --weights runs/yolov8n_agri_192/weights/best.pt \
  --data data/processed/dataset.yaml \
  --out-tflite models/yolov8n_agri_192_int8.tflite \
  --out-header firmware/include/model_data.h
```

### Bước 4: Kiểm thử & Mô phỏng nhanh trên PC (tùy chọn)

*(Repo đã kèm sẵn bộ dữ liệu mẫu `data/sample_yolo/` và mô hình huấn luyện sẵn trong `models/` để test ngay.)*

```bash
# Kiểm thử độ chính xác & tốc độ suy luận TFLite INT8
python -m agrisort eval-tflite \
  --model models/yolov8n_agri_192_int8.tflite \
  --images data/sample_yolo/images/val \
  --out outputs/tflite_eval

# Chạy mô phỏng trực quan trên tập ảnh mẫu hoặc Webcam
python -m agrisort simulate --weights models/yolov8n_agri_192.pt
python -m agrisort simulate --weights models/yolov8n_agri_192.pt --webcam
```

### Bước 5: Biên dịch & Nạp Firmware lên ESP32-S3 (PlatformIO)

```bash
cd firmware
pio run --target upload
pio device monitor
```

---

## 5. Tài liệu Mở rộng & Bản quyền

- [Hướng dẫn Pipeline chi tiết](docs/PIPELINE_GUIDE.vi.md) · [Danh mục Linh kiện & Sơ đồ đấu nối](docs/HARDWARE_BOM.vi.md)
- [English README](README.md) · [Contributing](CONTRIBUTING.md) · [MIT License](LICENSE) · [Thông tin Bản quyền Bên thứ ba](THIRD_PARTY_NOTICES.md)
