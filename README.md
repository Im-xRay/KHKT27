# Hệ thống AI Thị giác Phân loại Nông sản ESP32-S3

**Dự án Khoa học Kỹ thuật (KHKT):**  
*Hệ thống AI Thị giác tự động phân loại độ chín và nhận diện bệnh nông sản bằng Camera vi điều khiển ESP32-S3*

---

## Tổng quan

Hệ thống sử dụng mô hình YOLOv8n lượng tử hóa INT8 chạy trực tiếp trên vi điều khiển ESP32-S3 để:
- Phân loại độ chín của nông sản (xanh / chín chuẩn / quá chín)
- Nhận diện 4 loại bệnh hại phổ biến (thán thư, đốm rong, nấm hồng, sương mai)
- Điều khiển Servo gạt tự động phân loại sản phẩm theo 3 luồng

---

## Cấu trúc Dự án

```
F:\pickhkt\
├── 01_raw_images\              # Ảnh thô tải từ Internet
│   ├── xoai_xanh\             # 35 ảnh
│   ├── xoai_chin\             # 33 ảnh
│   ├── thanh_long_xanh\       # 26 ảnh
│   ├── thanh_long_chin\       # 7 ảnh
│   ├── ca_chua_xanh\          # 26 ảnh
│   ├── ca_chua_chin\          # 7 ảnh
│   ├── benh_dom_rong\         # 20 ảnh
│   ├── benh_nam_hong\         # 22 ảnh
│   ├── benh_suong_mai\        # 20 ảnh
│   ├── oi_xanh\               # 34 ảnh
│   ├── oi_chin\               # 36 ảnh
│   ├── chuoi_xanh\            # 35 ảnh
│   └── chuoi_chin\            # 39 ảnh
│
├── 02_dataset_yolo\            # Dataset YOLO chuẩn
│   ├── images\
│   │   ├── train\             # 1088 ảnh (192x192)
│   │   └── val\               # 272 ảnh (192x192)
│   ├── labels\
│   │   ├── train\             # 1088 nhãn YOLO (.txt)
│   │   └── val\               # 272 nhãn YOLO (.txt)
│   ├── data_local_pc.yaml     # Config train máy local
│   └── data_colab.yaml        # Config train Google Colab
│
├── 03_scripts_data_pipeline\   # Scripts tiền xử lý
│   ├── requirements_light.txt
│   ├── step1_scrape_images.py
│   ├── step1b_additional_scrape.py
│   ├── step1c_fill_missing.py
│   ├── step2_clean_and_dedup.py
│   └── step3_autolabel_augment.py
│
├── 04_training_and_export\     # Script huấn luyện & export
│   ├── train_rtx5060ti.py     # Train YOLOv8n (cần GPU)
│   ├── Train_Colab_Backup.ipynb
│   └── export_int8_tflite.py  # Export TFLite INT8 + C-Array
│
└── 05_esp32s3_firmware\        # Firmware PlatformIO
    ├── platformio.ini
    ├── include\
    │   ├── config_pins.h      # Chân GPIO ESP32-S3
    │   ├── class_mapping.h    # Map class -> góc Servo
    │   └── model_data.h       # C-Array TFLite (auto-gen)
    └── src\
        └── main.cpp           # Firmware hoàn chỉnh
```

---

## 15 Class Phân loại

| ID | Class | Nhóm | Servo |
|----|-------|------|-------|
| 0 | xoai_xanh | Xanh | 45° |
| 1 | xoai_chin | Chín | 90° |
| 2 | thanh_long_xanh | Xanh | 45° |
| 3 | thanh_long_chin | Chín | 90° |
| 4 | sau_rieng_chin | Chín | 90° |
| 5 | ca_chua_xanh | Xanh | 45° |
| 6 | ca_chua_chin | Chín | 90° |
| 7 | benh_than_thu | Bệnh | 135° |
| 8 | benh_dom_rong | Bệnh | 135° |
| 9 | benh_nam_hong | Bệnh | 135° |
| 10 | benh_suong_mai | Bệnh | 135° |
| 11 | oi_xanh | Xanh | 45° |
| 12 | oi_chin | Chín | 90° |
| 13 | chuoi_xanh | Xanh | 45° |
| 14 | chuoi_chin | Chín | 90° |

---

## Thông số Dataset

| Chỉ số | Giá trị |
|--------|---------|
| Tổng ảnh thô | ~340 ảnh |
| Ảnh sau làm sạch | 320 ảnh |
| Augmentation | 4× (Original, Flip-H, Bright+, Dark+Flip-V) |
| Tổng mẫu train | **1088** |
| Tổng mẫu val | **272** |
| Kích thước input | 192 × 192 × 3 |
| Format nhãn | YOLO (class x_c y_c w h) |

---

## Quy trình Thực hiện

### Bước 1 — Thu thập dữ liệu (máy yếu ✅)
```powershell
cd F:\pickhkt\03_scripts_data_pipeline
pip install -r requirements_light.txt
python step1_scrape_images.py
python step1c_fill_missing.py
```

### Bước 2 — Làm sạch & Khử trùng (máy yếu ✅)
```powershell
python step2_clean_and_dedup.py
```

### Bước 3 — Gán nhãn & Augmentation (máy yếu ✅)
```powershell
python step3_autolabel_augment.py
```
> Auto-bbox bằng Otsu contour → resize 192×192 → augment 4× → chia 80/20

### Bước 4 — Huấn luyện (máy RTX 5060 Ti hoặc Colab 🚀)
```bash
# Option A: Local GPU
python 04_training_and_export/train_rtx5060ti.py

# Option B: Google Colab
# Upload 02_dataset_yolo.zip lên Drive rồi mở Train_Colab_Backup.ipynb
```

### Bước 5 — Export INT8 TFLite (máy GPU 🚀)
```bash
python 04_training_and_export/export_int8_tflite.py
```
> Xuất `best.pt` → `best_int8.tflite` → `model_data.h`  
> **Cập nhật** `input_scale`, `input_zero_point`, `output_scale`, `output_zero_point` vào `model_data.h`

### Bước 6 — Build & Flash ESP32-S3 (PlatformIO)
```bash
cd 05_esp32s3_firmware
pio run --target upload
pio device monitor
```

---

## Phần cứng ESP32-S3

| Thành phần | Mô tả |
|-----------|-------|
| MCU | ESP32-S3-DevKitC-1 (PSRAM OPI 8MB) |
| Camera | OV2640 (RGB565, QVGA 320×240) |
| Servo | SG90 / MG996R trên GPIO 2 |
| Clock | 240 MHz, Flash QIO 80 MHz |
| Tensor Arena | 2.5 MB từ PSRAM |

**Phân luồng Servo:**
- **45°** → Xanh / Quá chín
- **90°** → Chín chuẩn ✅
- **135°** → Bệnh hại ⚠️

---

## Yêu cầu Thư viện Python (máy yếu)

```
icrawler
opencv-python
pillow
numpy
imagehash
```

Thư viện cho máy GPU (cài khi train):
```
ultralytics
torch
tensorflow
```

---

## Ghi chú

- 2 class còn thiếu dữ liệu (`sau_rieng_chin`, `benh_than_thu`) do Bing chặn — cần bổ sung ảnh thủ công hoặc từ Kaggle/Roboflow trước khi train.
- Auto-bbox bằng Otsu là phương pháp fallback; chất lượng nhãn sẽ tốt hơn nếu dùng Roboflow hoặc LabelImg để annotate thủ công sau khi tải ảnh.
- Firmware `main.cpp` xử lý cả output tensor dạng `[1, 4+nc, N]` và `[1, N, 4+nc]`.

---

*Ngày tạo: 11/11/2026*
