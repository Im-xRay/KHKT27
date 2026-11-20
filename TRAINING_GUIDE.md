# 📘 HƯỚNG DẪN CHI TIẾT HUẤN LUYỆN YOLOV8N VÀ XUẤT MODEL CHO ESP32-S3

Tài liệu kỹ thuật chuẩn dành cho Kỹ sư Thị giác máy tính (Computer Vision Engineer) để thực hiện huấn luyện mô hình YOLOv8n, lượng tử hóa INT8 (TFLite) và tích hợp vào vi điều khiển **ESP32-S3**.

---

## 📑 MỤC LỤC
1. [Tổng Quan Kiến Trúc & Cấu Hình Kỹ Thuật](#1-tổng-quan-kiến-trúc--cấu-hình-kỹ-thuật)
2. [Chuẩn Bị Môi Trường Huấn Luyện](#2-chuẩn-bị-môi-trường-huấn-luyện)
3. [Quy Trình Huấn Luyện Mô Hình](#3-quy-trình-huấn-luyện-mô-hình)
   - [Cách A: Huấn luyện Local trên GPU RTX 5060 Ti](#cách-a-huấn-luyện-local-trên-gpu-rtx-5060-ti)
   - [Cách B: Huấn luyện Cloud trên Google Colab](#cách-b-huấn-luyện-cloud-trên-google-colab-miễn-phí)
4. [Lượng Tử Hóa INT8 & Xuất C-Array (TFLite Export)](#4-lượng-tử-hóa-int8--xuất-c-array-tflite-export)
5. [Kiểm Thử Inference Trên PC Trước Khi Nạp ESP32-S3](#5-kiểm-thử-inference-trên-pc-trước-khi-nạp-esp32-s3)
6. [Xử Lý Sự Cố Thường Gặp (Troubleshooting)](#6-xử-lý-sự-cố-thường-gặp-troubleshooting)

---

## 1. TỔNG QUAN KIẾN TRÚC & CẤU HÌNH KỸ THUẬT

### 1.1. Thông số Phần cứng & Mô hình
| Hạng mục | Thông số kỹ thuật | Ghi chú thiết kế |
| :--- | :--- | :--- |
| **Phần cứng đích** | ESP32-S3 (N16R8) | Dual-core Xtensa LX7 @ 240MHz, 8MB PSRAM, 16MB Flash |
| **Cảm biến Camera** | OV2640 (DVP 8-bit) | Độ phân giải chụp: RGB565 / JPEG |
| **Kiến trúc AI** | YOLOv8n (Nano Detection) | Phiên bản nhỏ nhất của Ultralytics, tối ưu Edge AI |
| **Input Resolution** | **192 × 192 × 3** | Kích thước cân bằng hoàn hảo giữa FPS (5-7 FPS) và mAP |
| **Định dạng triển khai** | TFLite INT8 Fully Quantized | Tiết kiệm 75% RAM, tăng tốc tính toán trên ESP-NN |

### 1.2. Danh sách 15 Lớp Nông Sản & Bệnh Hại (Class Map)
```yaml
Class  0: xoai_xanh           Class  5: ca_chua_xanh        Class 10: benh_suong_mai
Class  1: xoai_chin           Class  6: ca_chua_chin        Class 11: oi_xanh
Class  2: thanh_long_xanh     Class  7: benh_than_thu       Class 12: oi_chin
Class  3: thanh_long_chin     Class  8: benh_dom_rong       Class 13: chuoi_xanh
Class  4: sau_rieng_chin      Class  9: benh_nam_hong       Class 14: chuoi_chin
```

### 1.3. Trạng thái Dataset sau khi làm sạch
* **Tập Train:** 1476 ảnh và 1476 nhãn YOLO.
* **Tập Val:** 388 ảnh và 388 nhãn YOLO.
* **Tỷ lệ phân chia:** 79.2% / 20.8% (Chuẩn 80/20).
* **Độc lập dữ liệu (No Leakage):** Tập Train và Val được chia từ ảnh gốc trước khi augment, đảm bảo đánh giá khách quan, không bị overfit.

---

## 2. CHUẨN BỊ MÔI TRƯỜNG HUẤN LUYỆN

### 2.1. Yêu cầu Cấu hình
* **Tùy chọn A (Local GPU):**
  * NVIDIA GPU: RTX 3060, RTX 4060, RTX 5060 Ti trở lên (VRAM $\ge 8\text{GB}$).
  * CUDA Toolkit: 11.8 hoặc 12.x.
  * Python: 3.10 hoặc 3.11 64-bit.
* **Tùy chọn B (Google Colab):**
  * Chỉ cần trình duyệt web và tài khoản Google (Dùng GPU T4 miễn phí).

### 2.2. Cài đặt Dependencies trên Local PC
Mở PowerShell hoặc CMD tại thư mục gốc dự án (`D:\pickhkt`):
```powershell
# Di chuyển vào thư mục training
cd D:\pickhkt\04_training_and_export

# Cài đặt các thư viện Deep Learning chính thức
pip install ultralytics torch torchvision tensorflow opencv-python pillow matplotlib
```

Kiểm tra xem PyTorch đã nhận GPU NVIDIA chưa:
```powershell
python -c "import torch; print('CUDA Available:', torch.cuda.is_available(), '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None')"
```
> Nếu output in ra: `CUDA Available: True | GPU: NVIDIA GeForce RTX...` nghĩa là môi trường đã sẵn sàng!

---

## 3. QUY TRÌNH HUẤN LUYỆN MÔ HÌNH

### CÁCH A: HUẤN LUYỆN LOCAL TRÊN GPU RTX 5060 TI

File cấu hình script: [04_training_and_export/train_rtx5060ti.py](file:///d:/pickhkt/04_training_and_export/train_rtx5060ti.py)

#### Bước 1: Khởi chạy lệnh huấn luyện
```powershell
cd D:\pickhkt\04_training_and_export
python train_rtx5060ti.py
```

#### Bước 2: Ý nghĩa các Hyperparameter được cấu hình tối ưu:
```python
results = model.train(
    data=data_yaml,        # Đường dẫn file data_local_pc.yaml
    epochs=120,            # 120 epochs đủ để mô hình hội tụ tốt mà không quá lâu
    imgsz=192,             # Kích thước chuẩn 192x192 cho ESP32-S3
    batch=64,              # Batch size 64 tối ưu cho GPU 12GB VRAM (nếu VRAM nhỏ hơn, đổi thành 32)
    cache='ram',           # Cache dataset trực tiếp vào RAM để GPU không phải chờ ổ cứng
    workers=8,             # Số luồng nạp dữ liệu CPU song song
    amp=True,              # Tự động dùng Mixed Precision (FP16) để tăng tốc 2x
    device=0,              # Chỉ định GPU 0
    patience=30,           # Early stopping: Dừng sớm nếu sau 30 epochs không cải thiện
    save=True,             # Tự động lưu checkpoint tốt nhất
    project="runs",        # Thư mục lưu kết quả
    name="yolov8n_agri_192"# Tên phiên chạy
)
```

#### Bước 3: Theo dõi quá trình huấn luyện
* Quá trình chạy mất khoảng **25 - 40 phút** trên RTX 5060 Ti.
* Mô hình tốt nhất sẽ được lưu tại:
  `D:\pickhkt\04_training_and_export\runs\yolov8n_agri_192\weights\best.pt`
* Các biểu đồ đánh giá:
  * `results.png`: Biểu đồ hàm mất mát (loss) và độ chính xác theo epoch.
  * `confusion_matrix.png`: Ma trận nhầm lẫn giữa 15 lớp.

---

### CÁCH B: HUẤN LUYỆN CLOUD TRÊN GOOGLE COLAB (MIỄN PHÍ)

> 💡 **Xem cẩm nang chi tiết từ A-Z dành riêng cho Colab tại:** [COLAB_TRAINING_GUIDE.md](file:///d:/pickhkt/COLAB_TRAINING_GUIDE.md)

Nếu máy tính của bạn không có card đồ họa NVIDIA hoặc bạn muốn huấn luyện trên đám mây:

#### Bước 1: Chuẩn bị file nén Dataset
Hệ thống đã tự động đóng gói sẵn file nén dataset:
* Đường dẫn: [D:\pickhkt\pickhkt_dataset.zip](file:///d:/pickhkt/pickhkt_dataset.zip) (29.21 MB).
* Tải file này lên thư mục gốc **My Drive** (Google Drive của bạn).

#### Bước 2: Mở Jupyter Notebook trên Google Colab
* Mở trình duyệt và truy cập: [https://colab.research.google.com/](https://colab.research.google.com/)
* Chọn thẻ **Upload** và tải lên file:
  `D:\pickhkt\04_training_and_export\Train_Colab_Backup.ipynb`
* Trên thanh menu Colab, chọn: **Runtime** $\rightarrow$ **Change runtime type** $\rightarrow$ Chọn **T4 GPU** $\rightarrow$ Bấm **Save**.

#### Bước 3: Chạy các Cell trong Colab tuần tự
1. **Mount Google Drive:**
   ```python
   from google.colab import drive
   drive.mount('/content/drive')
   ```
2. **Giải nén Dataset:**
   ```bash
   !unzip -q /content/drive/MyDrive/pickhkt_dataset.zip -d /content/dataset
   ```
3. **Cài đặt Ultralytics & Huấn luyện:**
   ```python
   !pip install ultralytics
   from ultralytics import YOLO

   model = YOLO("yolov8n.pt")
   model.train(
       data="/content/dataset/data_colab.yaml",
       epochs=120,
       imgsz=192,
       batch=32,
       device=0,
       project="/content/runs",
       name="yolov8n_agri_192"
   )
   ```
4. **Tải file weights về máy:**
   Sau khi hoàn tất, tải file `best.pt` từ `/content/runs/yolov8n_agri_192/weights/best.pt` về máy và lưu vào thư mục:
   `D:\pickhkt\04_training_and_export\runs\yolov8n_agri_192\weights\best.pt`

---

## 4. LƯỢNG TỬ HÓA INT8 & XUẤT C-ARRAY (TFLITE EXPORT)

Sau khi có file trọng số tốt nhất `best.pt`, bước này sẽ chuyển đổi mạng nơ-ron từ số thực FP32 sang số nguyên 8-bit INT8 để chạy trên phần cứng ESP32-S3.

### 4.1. Thực thi Script Export
Chạy lệnh sau trên terminal:
```powershell
cd D:\pickhkt\04_training_and_export
python export_int8_tflite.py
```

### 4.2. Quá trình Lượng tử hóa thực hiện những gì?
1. **Tạo Representative Dataset:** Lấy 100 ảnh mẫu ngẫu nhiên trong `02_dataset_yolo/images/val` chạy qua mô hình để đo đạc dải phân bố dynamic range của từng lớp layer.
2. **Lượng tử hóa toàn phần (Full Integer INT8):** Ép cả Input Tensor, Output Tensor và toàn bộ Weights về kiểu `int8`.
3. **Tạo C-Array Header:** Tự động ghi mảng byte C++ vào file:
   [05_esp32s3_firmware/include/model_data.h](file:///d:/pickhkt/05_esp32s3_firmware/include/model_data.h)

### 4.3. ⚠️ THAO TÁC CỰC KỲ QUAN TRỌNG: CẬP NHẬT QUANTIZATION PARAMS
Khi script `export_int8_tflite.py` chạy xong, màn hình console sẽ in ra 4 giá trị lượng tử hóa, ví dụ:
```text
======================================================================
QUANTIZATION PARAMETERS (Copy to model_data.h):
======================================================================
INPUT_SCALE  : 0.003921568859368563
INPUT_ZERO   : -128
OUTPUT_SCALE : 0.04567890123456789
OUTPUT_ZERO  : 15
======================================================================
```
Hãy mở file [05_esp32s3_firmware/include/model_data.h](file:///d:/pickhkt/05_esp32s3_firmware/include/model_data.h) và cập nhật 4 thông số trên vào phần khai báo hằng số để firmware giải mã tọa độ và xác suất chính xác 100%:
```cpp
const float INPUT_SCALE  = 0.003921568859368563f;
const int   INPUT_ZERO   = -128;
const float OUTPUT_SCALE = 0.04567890123456789f;
const int   OUTPUT_ZERO  = 15;
```

---

## 5. KIỂM THỬ INFERENCE TRÊN PC TRƯỚC KHI NẠP ESP32-S3

Để chắc chắn mô hình TFLite INT8 hoạt động chính xác và không bị rớt độ chính xác sau lượng tử hóa, chạy script test giả lập:

```powershell
cd D:\pickhkt\04_training_and_export
python test_tflite_inference.py
```

### Tiêu chí Đánh giá Mô hình Thành Công:
1. **Inference Latency (Giả lập CPU PC):** $< 30\text{ ms/ảnh}$.
2. **mAP drop:** Độ tụt mAP giữa file gốc `.pt` và file `.tflite INT8` phải $< 2\%$.
3. **Dung lượng file `.tflite`:** Khoảng **$2.5\text{MB} - 3.2\text{MB}$** (Vừa vặn trong 8MB PSRAM của ESP32-S3).

---

## 6. XỬ LÝ SỰ CỐ THƯỜNG GẶP (TROUBLESHOOTING)

### ❌ Lỗi 1: `RuntimeError: CUDA out of memory`
* **Nguyên nhân:** GPU của bạn có VRAM $< 8\text{GB}$ hoặc đang mở ứng dụng nặng khác chạy ngầm.
* **Khắc phục:** Mở file `train_rtx5060ti.py`, giảm `batch=64` xuống `batch=32` hoặc `batch=16`.

### ❌ Lỗi 2: `Dataset not found`
* **Nguyên nhân:** Đường dẫn trong file `data_local_pc.yaml` không đúng với thư mục hiện tại.
* **Khắc phục:** Kiểm tra lại file [02_dataset_yolo/data_local_pc.yaml](file:///d:/pickhkt/02_dataset_yolo/data_local_pc.yaml), đảm bảo dòng đầu tiên là:
  ```yaml
  path: D:/pickhkt/02_dataset_yolo
  ```

### ❌ Lỗi 3: Mô hình trên ESP32-S3 nhận diện sai toàn bộ nhãn
* **Nguyên nhân:** Quên không copy giá trị `INPUT_SCALE`, `INPUT_ZERO`, `OUTPUT_SCALE`, `OUTPUT_ZERO` từ kết quả của `export_int8_tflite.py` vào file `model_data.h`.
* **Khắc phục:** Xem lại Bước 4.3 và cập nhật đúng 4 thông số thực tế vào header file của firmware.

---

> 🎉 **CHÚC MỪNG BẠN:** Toàn bộ dữ liệu và script đã được chuẩn hóa đạt chuẩn công nghiệp. Bạn có thể bắt đầu huấn luyện ngay lập tức!
