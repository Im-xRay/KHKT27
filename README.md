# Dự án KHKT: Hệ thống AI Thị giác Phân loại Độ chín & Nhận diện Bệnh Nông sản trên ESP32-S3

**Tên đề tài:** Nghiên cứu và chế tạo hệ thống AI thị giác biên (Edge AI) tự động phân loại độ chín và phát hiện bệnh hại nông sản ứng dụng vi điều khiển ESP32-S3.

---

## 1. Giới thiệu & Mục tiêu Nghiên cứu

Trong khâu thu hoạch và sơ chế nông sản quy mô nhỏ và vừa, việc phân loại thủ công tốn nhiều nhân công và dễ sai sót do cảm tính. Đề tài xây dựng một hệ thống **xử lý trực tiếp tại biên (Edge Computing)** không cần máy tính chủ hay kết nối Internet khi vận hành:

- **Nhận diện 15 lớp nông sản & bệnh hại** từ ảnh camera `OV2640` bằng mô hình `YOLOv8n` kích thước `192×192`.
- **Lượng tử hóa toàn phần INT8 (Full-Integer TFLite)** để thu gọn mô hình xuống ~3.3 MB, chạy trực tiếp trong PSRAM 8 MB của **ESP32-S3**.
- **Điều khiển cơ cấu Servo 3 luồng** tự động phân tách nông sản thành 3 nhóm: **Chưa chín (45°)**, **Chín đạt chuẩn (90°)** và **Nhiễm bệnh (135°)**.

---

## 2. Kiến trúc Hệ thống

```
┌──────────────────────────┐     ┌──────────────────────────┐     ┌──────────────────────────┐
│  Pipeline Dữ liệu (PC)   │ ──► │  Huấn luyện & Lượng tử   │ ──► │   Firmware ESP32-S3      │
│  - collector.py          │     │  - trainer.py (YOLOv8n)  │     │  - camera_driver.h       │
│  - cleaner.py            │     │  - tflite_int8.py        │     │  - yolo_detector.h       │
│  - labeler.py (Otsu)     │     │  - header_gen.py         │     │  - sorting_rules.h       │
└──────────────────────────┘     └──────────────────────────┘     └──────────────────────────┘
                                                                               │
                                                                               ▼
                                                                  Servo gạt 3 luồng (45/90/135°)
```

### Điểm cải tiến kỹ thuật của mã nguồn
- **Cấu hình YAML thống nhất (`configs/classes.yaml`):** Tập trung toàn bộ 15 lớp, luật gán luồng servo và từ khóa thu thập ảnh tại một nơi duy nhất.
- **Chống rò rỉ dữ liệu (Anti-Data Leakage):** Chia tập `train`/`val` trên ảnh gốc *trước khi* thực hiện tăng cường dữ liệu 4× (`labeler.py`).
- **Firmware tách lớp rõ ràng:** Tách riêng driver camera (`camera_driver.h`), bộ suy luận TFLite Micro + NMS (`yolo_detector.h`), cấu hình chân GPIO (`board_pins.h`) và quy tắc phân loại (`sorting_rules.h`).

---

## 3. Bộ 15 Lớp Phân loại & Quy tắc Điều hướng Servo

| Nhóm ID | Phân loại chi tiết | Luồng phân loại | Góc Servo |
|---|---|---|---|
| `0, 2, 5, 11, 13` | `mango_unripe`, `dragonfruit_unripe`, `tomato_unripe`, `guava_unripe`, `banana_unripe` | Chưa chín (`unripe`) | **45°** |
| `1, 3, 4, 6, 12, 14` | `mango_ripe`, `dragonfruit_ripe`, `durian_ripe`, `tomato_ripe`, `guava_ripe`, `banana_ripe` | Chín chuẩn (`ripe`) | **90°** |
| `7–10` | `disease_anthracnose`, `disease_algal_spot`, `disease_pink_fungus`, `disease_powdery_mildew` | Bệnh hại (`diseased`) | **135°** |

---

## 4. Cấu trúc Thư mục Dự án

```
KHKT-PhanLoaiNongSan-ESP32S3/
├── configs/
│   ├── classes.yaml               # Danh mục 15 lớp, luồng phân loại & góc servo
│   └── train.yaml                 # Tham số huấn luyện & calibration INT8
├── data/
│   └── sample_yolo/               # Bộ dữ liệu mẫu cân bằng (75 train / 30 val)
├── docs/
│   ├── HARDWARE_BOM.md            # Danh mục linh kiện, sơ đồ nối dây & lưu ý nguồn
│   └── PIPELINE_GUIDE.md          # Hướng dẫn chạy từng bước từ dữ liệu đến nạp mạch
├── firmware/
│   ├── platformio.ini             # Cấu hình PlatformIO (ESP32-S3 OPI PSRAM)
│   ├── include/
│   │   ├── board_pins.h           # Định nghĩa chân GPIO Camera, Servo, LED
│   │   ├── camera_driver.h        # Khởi tạo OV2640 & chuyển đổi RGB565 -> RGB888
│   │   ├── model_data.h           # Mảng C-array mô hình INT8 nhúng flash
│   │   ├── sorting_rules.h        # Ánh xạ class ID -> góc gạt servo
│   │   └── yolo_detector.h        # TFLite Micro INT8 interpreter & hậu xử lý NMS
│   └── src/
│       └── main.cpp               # Vòng lặp Thu ảnh -> Nhận diện -> Điều khiển Servo
├── models/
│   ├── yolov8n_agri_192.pt        # Trọng số YOLOv8n PyTorch huấn luyện sẵn
│   └── yolov8n_agri_192_int8.tflite
├── src/agrisort/                  # Gói Python xử lý dữ liệu, train, export & mô phỏng
├── pyproject.toml
├── requirements.txt
└── requirements-train.txt
```

---

## 5. Quy trình Thực hiện trên 1 Máy tính (PC)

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

*(Repo đã kèm sẵn bộ dữ liệu mẫu `data/sample_yolo` và mô hình huấn luyện sẵn trong `models/` để test ngay.)*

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

## 6. Tài liệu Mở rộng

- [Hướng dẫn Pipeline Thu thập dữ liệu – Huấn luyện – Export – Nạp mạch](docs/PIPELINE_GUIDE.md)
- [Danh mục Linh kiện Phần cứng & Sơ đồ Kết nối](docs/HARDWARE_BOM.md)
- [Thông tin Bản quyền Bên thứ ba](THIRD_PARTY_NOTICES.md)

---

## Giấy phép

Dự án phát hành theo giấy phép [MIT License](LICENSE).
