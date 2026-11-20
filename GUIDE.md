# Hướng dẫn Thực hiện Chi tiết

Tài liệu này mô tả đầy đủ các bước để hoàn thành dự án từ đầu đến cuối.

---

## I. Chuẩn bị Môi trường

### 1.1 Máy tính yếu (chỉ có CPU)
**Vai trò:** Thu thập, làm sạch, augment dữ liệu

**Yêu cầu:**
- Python 3.8+
- RAM ≥ 4GB
- Kết nối Internet

**Cài đặt:**
```powershell
cd D:\pickhkt\03_scripts_data_pipeline
pip install -r requirements_light.txt
```

### 1.2 Máy trạm GPU (RTX 5060 Ti 12GB) hoặc Google Colab
**Vai trò:** Huấn luyện YOLOv8, export TFLite

**Yêu cầu:**
- Python 3.8+
- CUDA 11.8+ / cuDNN (nếu local)
- RAM ≥ 16GB
- VRAM ≥ 8GB

**Cài đặt:**
```bash
pip install ultralytics torch torchvision tensorflow
```

### 1.3 PlatformIO (cho ESP32-S3)
**Cài đặt:**
- VSCode + PlatformIO Extension
- Hoặc PlatformIO CLI: `pip install platformio`

---

## II. Quy trình Chi tiết

### BƯỚC 1: Thu thập ảnh (Máy yếu ✅)

**Mục tiêu:** Tải 60-80 ảnh cho mỗi class từ Bing/Google

**Script:**
```powershell
cd D:\pickhkt\03_scripts_data_pipeline
python step1_scrape_images.py
```

**Thời gian:** ~20-30 phút (tùy tốc độ mạng)

**Kết quả mong đợi:**
- Thư mục `D:\pickhkt\01_raw_images\<class_name>\` chứa ảnh thô
- In ra số lượng ảnh tải được mỗi class

**Xử lý lỗi:**
- Nếu Bing chặn → dùng `step1b_additional_scrape.py` với từ khóa tiếng Anh khác
- Nếu class còn 0 ảnh → download thủ công từ Google Images, Kaggle, Roboflow

---

### BƯỚC 2: Làm sạch & Khử trùng (Máy yếu ✅)

**Mục tiêu:** 
- Xóa ảnh hỏng, nhỏ < 80×80px
- Khử trùng lặp bằng Average Hash
- Chuẩn hóa RGB 3 kênh

**Script:**
```powershell
python step2_clean_and_dedup.py
```

**Thời gian:** ~3-5 phút

**Kết quả:**
- In bảng thống kê số ảnh sạch từng class
- File bị xóa: ảnh bị corrupt, duplicate, quá nhỏ

**Kiểm tra:**
```powershell
Get-ChildItem D:\pickhkt\01_raw_images\* -Recurse -File | Measure-Object
```

---

### BƯỚC 3: Gán nhãn & Augmentation (Máy yếu ✅)

**Mục tiêu:**
- Auto-bbox bằng OpenCV Otsu contour
- Resize toàn bộ về 192×192
- Augment 4× (Original, Flip-H, Bright+, Dark+Flip-V)
- Chia 80% train / 20% val

**Script:**
```powershell
python step3_autolabel_augment.py
```

**Thời gian:** ~5-10 phút

**Kết quả:**
- `D:\pickhkt\02_dataset_yolo\images\train\` → 1476 ảnh .jpg
- `D:\pickhkt\02_dataset_yolo\labels\train\` → 1476 file .txt
- `D:\pickhkt\02_dataset_yolo\images\val\` → 388 ảnh .jpg
- `D:\pickhkt\02_dataset_yolo\labels\val\` → 388 file .txt
- `data_local_pc.yaml`, `data_colab.yaml`

**Kiểm tra:**
```powershell
python 03_scripts_data_pipeline/audit_dataset.py
```

**⚠️ Quan trọng:**  
Nếu cần nhãn chính xác hơn, dùng LabelImg / Roboflow để annotate lại thủ công sau bước này.

---

### BƯỚC 4: Nén & Upload Dataset (cho Colab)

**Nén dataset:**
```powershell
cd D:\pickhkt
Compress-Archive -Path 02_dataset_yolo -DestinationPath pickhkt_dataset.zip
```

**Upload:**
- Tải `pickhkt_dataset.zip` lên Google Drive `MyDrive/`
- Hoặc copy sang máy RTX qua USB/mạng LAN

---

### BƯỚC 5: Huấn luyện YOLOv8n (Máy GPU 🚀)

#### Option A: Local RTX 5060 Ti
```bash
cd D:\pickhkt\04_training_and_export
python train_rtx5060ti.py
```

**Thời gian:** ~30-45 phút (120 epochs)

#### Option B: Google Colab
1. Mở `Train_Colab_Backup.ipynb` trong Colab
2. Runtime → Change runtime type → GPU (T4 / L4)
3. Chạy từng cell theo thứ tự
4. Download `best.pt` về máy

**Kết quả:**
- `04_training_and_export/runs/yolov8n_agri_192/weights/best.pt`
- `results.csv`, `confusion_matrix.png`, ...

**Metrics quan trọng:**
- mAP50 > 0.85 → tốt
- mAP50-95 > 0.60 → tốt

---

### BƯỚC 6: Export INT8 TFLite (Máy GPU 🚀)

**Script:**
```bash
python 04_training_and_export/export_int8_tflite.py
```

**Thời gian:** ~2-5 phút

**Output:**
1. File `.tflite` (INT8 quantized)
2. Print ra màn hình:
   ```
   INPUT TENSOR:
     Shape : [1, 192, 192, 3]
     Dtype : <class 'numpy.int8'>
     Scale : 0.003921568859368563
     Zero  : -128
   
   OUTPUT TENSOR:
     Shape : [1, 84, 2016]  # Hoặc [1, 2016, 84]
     Dtype : <class 'numpy.int8'>
     Scale : 0.04567890...
     Zero  : 15
   ```
3. File `D:\pickhkt\05_esp32s3_firmware\include\model_data.h`

**⚠️ CỰC KỲ QUAN TRỌNG:**
Copy các giá trị `Scale` và `Zero` từ console → paste vào `model_data.h`:

```cpp
// Trong model_data.h, thay thế comment bằng giá trị thực:
const float INPUT_SCALE = 0.003921568859368563f;
const int INPUT_ZERO = -128;
const float OUTPUT_SCALE = 0.04567890f;  // <-- SỬA LẠI
const int OUTPUT_ZERO = 15;              // <-- SỬA LẠI
```

Nếu không cập nhật đúng → model sẽ cho kết quả sai hoàn toàn!

---

### BƯỚC 7: Kiểm tra model_data.h

```powershell
# Xem kích thước model
$f = "D:\pickhkt\05_esp32s3_firmware\include\model_data.h"
$c = Get-Content $f -Raw
$c -match 'g_yolo_model_len = (\d+)'
$size = [int]$Matches[1]
Write-Host "Model size: $($size/1KB) KB"
```

Kích thước lý tưởng: 300-800 KB

---

### BƯỚC 8: Kết nối Phần cứng ESP32-S3

**Sơ đồ kết nối:**
```
ESP32-S3-CAM Module
├─ Camera OV2640 (tích hợp)
├─ SERVO_PIN (GPIO 2) → Servo SG90 (VCC=5V, GND, Signal)
└─ LED_PIN (GPIO 4) → LED chỉ thị (+ 330Ω resistor)
```

**Lưu ý:**
- Servo cần nguồn 5V riêng (không dùng chung 3.3V của ESP)
- Kiểm tra chân GPIO trong `config_pins.h` khớp với module của bạn

---

### BƯỚC 9: Build & Flash Firmware

**PlatformIO CLI:**
```bash
cd D:\pickhkt\05_esp32s3_firmware
pio run --target upload
pio device monitor --baud 115200
```

**PlatformIO GUI (VSCode):**
1. Mở thư mục `05_esp32s3_firmware` trong VSCode
2. PlatformIO sidebar → Build (✓)
3. Upload (→)
4. Serial Monitor

**Thời gian build:** ~5-10 phút lần đầu (download thư viện)

**Serial Monitor sẽ hiển thị:**
```
=== ESP32-S3 Agri Sorter ===
[SYS] PSRAM free: 7890 KB
[SYS] servo at 90
[CAM] OK
[TFL] arena 2560 KB @ 0x3c000000
[TFL] input  dims=4 [1,192,192,3] type=9 scale=0.003922 zp=-128
[TFL] output dims=3 [1,84,2016] type=9 scale=0.045679 zp=15
[TFL] used 2123456 / 2621440 bytes
=== READY ===

--- Running inference ---
[TFL] invoke 287 ms
[DET] 8 raw -> 3 kept
[DET] best=xoai_chin conf=0.87
[ACT] cls=1 (xoai_chin) -> 90 deg
```

---

### BƯỚC 10: Test & Debug

**Scenario 1: Không phát hiện được đối tượng**
- Kiểm tra độ sáng môi trường
- Điều chỉnh `kConfThresh` trong `main.cpp` (thử 0.30 thay vì 0.35)
- Kiểm tra camera focus

**Scenario 2: Phát hiện sai class**
- Kiểm tra lại quantization params trong `model_data.h`
- Tăng epochs khi train (180-200)
- Thêm ảnh vào dataset cho class bị nhầm

**Scenario 3: Servo không quay**
- Kiểm tra nguồn 5V cho servo
- Kiểm tra `SERVO_PIN` trong `config_pins.h`
- Thử `g_servo.write(90)` trong setup() trước

**Scenario 4: Model quá chậm (>500ms)**
- Giảm `kTensorArenaSize` xuống 2MB
- Thử YOLOv8n với imgsz=160

---

## III. Tối ưu hóa (Optional)

### 3.1 Cải thiện Accuracy
- Bổ sung dataset lên 100-150 ảnh/class
- Annotate thủ công bằng Roboflow
- Train 200 epochs với early stopping patience=50
- Thử YOLOv8s (nếu PSRAM đủ)

### 3.2 Tăng tốc Inference
- Giảm `imgsz=160`
- Dùng ESP-NN optimization
- Over-clock ESP32-S3 lên 240 MHz (đã mặc định)
- Sử dụng JPEG capture thay RGB565

### 3.3 Triển khai Production
- Thêm WiFi để log dữ liệu lên server
- Lưu ảnh vào SD card kèm timestamp
- LCD hiển thị kết quả
- Multi-servo cho nhiều luồng phân loại

---

## IV. Troubleshooting

| Lỗi | Nguyên nhân | Giải pháp |
|-----|-------------|-----------|
| `Camera init FAILED` | Chân GPIO sai | Sửa `config_pins.h` |
| `PSRAM NOT FOUND` | Module không có PSRAM | Dùng ESP32-S3 DevKit có PSRAM OPI |
| `AllocateTensors failed` | Arena quá nhỏ | Tăng `kTensorArenaSize` |
| `Invoke failed` | Model corrupted | Export lại TFLite |
| Servo giật | Nguồn yếu | Dùng nguồn 5V/2A riêng |

---

## V. Checklist Hoàn thành

- [ ] Step 1: Tải ảnh xong (≥300 ảnh)
- [ ] Step 2: Làm sạch xong
- [ ] Step 3: Augment xong (1088 train + 272 val)
- [ ] Step 4: Upload dataset lên Drive / máy GPU
- [ ] Step 5: Train xong (mAP50 > 0.8)
- [ ] Step 6: Export TFLite xong
- [ ] Step 7: Cập nhật quantization params vào model_data.h
- [ ] Step 8: Kết nối phần cứng ESP32-S3 + Servo
- [ ] Step 9: Flash firmware thành công
- [ ] Step 10: Test thực tế OK

---

*Chúc bạn thành công! Nếu gặp lỗi, xem lại phần Troubleshooting hoặc kiểm tra Serial Monitor.*
