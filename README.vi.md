<div align="center">

# KHKT27 (KHKT Quốc gia 2027 - Hướng tới Regeneron ISEF): Hệ thống TinyML Computer Vision Phân loại Nông sản trên ESP32-S3

**Tên đề tài:** Nghiên cứu và chế tạo hệ thống AI thị giác biên (Edge-AI / TinyML Computer Vision) chạy trực tiếp mô hình **YOLOv8n INT8** trên vi điều khiển **ESP32-S3** tự động phân loại độ chín và phát hiện bệnh hại nông sản — Dự án tham dự **Khoa học Kỹ thuật Quốc gia 2027 (ViSEF 2027)** hướng tới **Regeneron ISEF**.

[English](README.md) | **Tiếng Việt** | [Trang giới thiệu (GitHub Pages)](https://im-xray.github.io/KHKT27/) | [Trích dẫn (CITATION.cff)](CITATION.cff)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Hardware: ESP32-S3](https://img.shields.io/badge/Hardware-ESP32--S3%20OPI%20PSRAM-green.svg)](docs/HARDWARE_BOM.vi.md)
[![Model: YOLOv8n INT8](https://img.shields.io/badge/Model-YOLOv8n%20INT8%20TFLite-orange.svg)](models/yolov8n_agri_192_int8.tflite)
[![Build: PlatformIO](https://img.shields.io/badge/Firmware-PlatformIO-purple.svg)](firmware/platformio.ini)

</div>

---

## 1. Giới thiệu & Mục tiêu Nghiên cứu (ViSEF 2027 → Regeneron ISEF)

Trong khâu thu hoạch và sơ chế nông sản quy mô nhỏ và vừa, việc phân loại thủ công tốn nhiều nhân công và dễ sai sót do cảm tính. **KHKT27** (`Im-xRay/KHKT27`) xây dựng một hệ thống **xử lý hoàn toàn tại biên (Zero-Cloud Edge AI / TinyML Computer Vision)** không cần máy tính chủ, Raspberry Pi hay kết nối Internet khi vận hành:

- **Nhận diện 15 lớp nông sản & bệnh hại (`192×192` RGB):** Phát hiện độ chín của 6 loại quả nhiệt đới (xoài, thanh long, sầu riêng, cà chua, ổi, chuối) và 4 bệnh hại phổ biến từ camera `OV2640` bằng `YOLOv8n`.
- **Lượng tử hóa toàn phần INT8 (`TFLITE_BUILTINS_INT8`):** Thu gọn mô hình từ `6.17 MiB` (`6,464,547` bytes `.pt`) xuống `3.20 MiB` (`3,356,200` bytes `.tflite`), nhúng trực tiếp thành mảng C++ trong `firmware/include/model_data.h`.
- **Tối ưu TFLite Micro & OPI PSRAM trên ESP32-S3:** Cấp phát `TensorArena` dung lượng `2560 KB` (`2,621,440` bytes) trong 8 MB OPI PSRAM bằng `heap_caps_malloc(..., MALLOC_CAP_SPIRAM)`, cấu hình `qio_opi`, bật tăng tốc phần cứng `-DESP_NN` (SIMD) và rút gọn xuống `MicroMutableOpResolver<12>`.
- **Giải mã Tensor & Servo 3 luồng trên chip:** Thực thi Non-Maximum Suppression (NMS) trực tiếp trên ESP32-S3 và điều khiển cơ cấu gạt 3 luồng: **Chưa chín (45°)**, **Chín đạt chuẩn (90°)** và **Nhiễm bệnh (135°)**.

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

### Điểm nổi bật về Kỹ thuật (Chuẩn phản biện KHKT / ISEF)
- **Cấu hình YAML thống nhất ([`configs/classes.yaml`](configs/classes.yaml)):** Tập trung toàn bộ 15 lớp, luật gán luồng servo và từ khóa thu thập ảnh tại một nơi duy nhất.
- **Chống rò rỉ dữ liệu ([`labeler.py`](src/agrisort/data/labeler.py)):** Chia tập `train`/`val` trên ảnh gốc *trước khi* thực hiện tăng cường dữ liệu 4× kết hợp khởi tạo nhãn Otsu thresholding, đảm bảo chỉ số đánh giá phản ánh đúng khả năng tổng quát hóa.
- **Hiệu chuẩn INT8 toàn phần ([`tflite_int8.py`](src/agrisort/export/tflite_int8.py)):** Ép cứng cả `inference_input_type` và `inference_output_type` về `tf.int8` thông qua tập hiệu chuẩn `representative_dataset`.
- **Firmware C++ tách lớp ([`firmware/`](firmware/)):** Tách riêng driver camera OV2640 ([`camera_driver.h`](firmware/include/camera_driver.h)), bộ suy luận TFLite Micro trong PSRAM + tự nhận diện layout `[1, 4+C, N]`/`[1, N, 4+C]` + NMS ([`yolo_detector.h`](firmware/include/yolo_detector.h)), chân GPIO ([`board_pins.h`](firmware/include/board_pins.h)) và quy tắc phân loại ([`sorting_rules.h`](firmware/include/sorting_rules.h)).

> [!NOTE]
> **Trạng thái phát triển:** Hệ thống đã hoàn thiện pipeline phần mềm, mô hình lượng tử hóa INT8 và firmware PlatformIO; quá trình đo đạc thực nghiệm trên phần cứng thật (`out_ms`, `arena_used_bytes` và đối chiếu độ chính xác FP32 vs INT8) đang được triển khai phục vụ hồ sơ ViSEF 2027.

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
