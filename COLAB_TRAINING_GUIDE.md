# 🚀 HƯỚNG DẪN CHI TIẾT HUẤN LUYỆN YOLOV8N TRÊN GOOGLE COLAB (GPU MIỄN PHÍ)

Tài liệu này hướng dẫn chi tiết từng bước từ A đến Z để huấn luyện mô hình **YOLOv8n ($192 \times 192$)**, tự động lượng tử hóa **TFLite INT8**, và xuất ra file C-Array **`model_data.h`** cho **ESP32-S3** hoàn toàn trên nền tảng **Google Colab** (sử dụng GPU NVIDIA T4 miễn phí).

---

## 📑 MỤC LỤC
1. [Tại Sao Nên Huấn Luyện Trên Google Colab?](#1-tại-sao-nên-huấn-luyện-trên-google-colab)
2. [Chuẩn Bị File Dataset Trước Khi Bắt Đầu](#2-chuẩn-bị-file-dataset-trước-khi-bắt-đầu)
3. [Thiết Lập Google Colab & Kích Hoạt GPU T4](#3-thiết-lập-google-colab--kích-hoạt-gpu-t4)
4. [Toàn Bộ Code Từng Cell (Chỉ Cần Copy - Paste Vào Colab)](#4-toàn-bộ-code-từng-cell-chỉ-cần-copy---paste-vào-colab)
   - [Cell 1: Cài đặt thư viện & Kiểm tra GPU](#cell-1-cài-đặt-thư-viện--kiểm-tra-gpu)
   - [Cell 2: Nạp & Giải nén Dataset](#cell-2-nạp--giải-nén-dataset)
   - [Cell 3: Bắt đầu Huấn luyện YOLOv8n](#cell-3-bắt-đầu-huấn-luyện-yolov8n-120-epochs)
   - [Cell 4: Xem biểu đồ Loss & Độ chính xác](#cell-4-xem-biểu-đồ-loss--độ-chính-xác)
   - [Cell 5: Lượng tử hóa INT8 (Full Integer Quantization)](#cell-5-lượng-tử-hóa-int8-full-integer-quantization)
   - [Cell 6: Tự động tạo file `model_data.h` cho ESP32-S3](#cell-6-tự-động-tạo-file-model_datah-cho-esp32-s3)
   - [Cell 7: Tải toàn bộ sản phẩm về máy tính](#cell-7-tải-toàn-bộ-sản-phẩm-về-máy-tính)
5. [Cách Tích Hợp File Kết Quả Vào Dự Án ESP32-S3](#5-cách-tích-hợp-file-kết-quả-vào-dự-án-esp32-s3)
6. [Mẹo Giữ Colab Không Bị Ngắt Kết Nối & Xử Lý Sự Cố](#6-mẹo-giữ-colab-không-bị-ngắt-kết-nối--xử-lý-sự-cố)

---

## 1. TẠI SAO NÊN HUẤN LUYỆN TRÊN GOOGLE COLAB?
* **GPU NVIDIA T4 16GB VRAM Miễn Phí:** Huấn luyện cực nhanh (khoảng **15 - 20 phút** cho 120 epochs).
* **Không làm nóng hay treo máy tính cá nhân:** Toàn bộ tác vụ nặng diễn ra trên máy chủ đám mây của Google.
* **Tích hợp sẵn TensorFlow & TFLite Converter:** Bạn không cần phải cài đặt môi trường TensorFlow phức tạp trên máy tính Windows.

---

## 2. CHUẨN BỊ FILE DATASET TRƯỚC KHI BẮT ĐẦU

Dự án của bạn đã được kiểm tra, làm sạch và nén sẵn thành file:
* **Tên file:** `pickhkt_dataset.zip`
* **Vị trí trên máy:** [D:\pickhkt\pickhkt_dataset.zip](file:///d:/pickhkt/pickhkt_dataset.zip)
* **Dung lượng:** 29.21 MB (Bao gồm đầy đủ 15 lớp, 1476 ảnh train, 388 ảnh val, nhãn `.txt` và file cấu hình `data_colab.yaml`).

> 👉 **Bạn có 2 lựa chọn để đưa dataset lên Colab:**
> * **Cách 1 (Nhanh nhất):** Upload trực tiếp file `pickhkt_dataset.zip` từ máy tính lên Colab thông qua mã lệnh ở Cell 2.
> * **Cách 2 (Khuyên dùng nếu mạng chập chờn):** Tải file `pickhkt_dataset.zip` lên thư mục gốc **My Drive** của Google Drive của bạn trước.

---

## 3. THIẾT LẬP GOOGLE COLAB & KÍCH HOẠT GPU T4

1. Mở trình duyệt web và truy cập vào: [https://colab.research.google.com/](https://colab.research.google.com/)
2. Bấm vào nút **Sổ tay mới (New Notebook)** ở góc dưới bên phải.
3. Đổi tên sổ tay (ở góc trên bên trái) thành: `Train_YOLOv8n_ESP32S3.ipynb`.
4. Bật card đồ họa GPU:
   * Trên thanh menu trên cùng, chọn: **Thời gian chạy (Runtime)** $\rightarrow$ **Thay đổi loại thời gian chạy (Change runtime type)**.
   * Tại mục **Bộ tăng tốc phần cứng (Hardware accelerator)**: Chọn **T4 GPU**.
   * Bấm **Lưu (Save)**.

---

## 4. TOÀN BỘ CODE TỪNG CELL (CHỈ CẦN COPY - PASTE VÀO COLAB)

Hãy tạo từng ô mã (Code Cell) trên Colab và dán đoạn mã tương ứng bên dưới vào:

### CELL 1: Cài đặt thư viện & Kiểm tra GPU
```python
# ==========================================
# CELL 1: CÀI ĐẶT ULTRALYTICS & KIỂM TRA GPU
# ==========================================
!pip install -q ultralytics

import torch
print("=" * 60)
print(f"PyTorch Version: {torch.__version__}")
print(f"CUDA Khả dụng  : {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"Card Đồ Họa    : {torch.cuda.get_device_name(0)}")
    print(f"Bộ Nhớ VRAM    : {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
print("=" * 60)
```
> *Khi chạy xong, nếu thấy `CUDA Khả dụng: True` và tên card là `Tesla T4` là hoàn toàn chính xác.*

---

### CELL 2: Nạp & Giải nén Dataset
*(Chọn 1 trong 2 phương án bên dưới)*

#### 👉 Phương án 2A: Tải trực tiếp file `pickhkt_dataset.zip` từ máy tính lên Colab
```python
# ==========================================
# CELL 2 (Cách A): UPLOAD TRỰC TIẾP TỪ MÁY
# ==========================================
from google.colab import files
import os

print("👉 Hãy bấm nút 'Choose Files' bên dưới và chọn file D:\\pickhkt\\pickhkt_dataset.zip:")
uploaded = files.upload()

for fn in uploaded.keys():
    print(f"Đã tải lên: {fn} ({len(uploaded[fn]) / (1024*1024):.2f} MB)")
    !unzip -q "{fn}" -d /content/dataset

# Kiểm tra thư mục giải nén
!ls -lh /content/dataset
print(f"Ảnh train: {len(os.listdir('/content/dataset/images/train'))}")
print(f"Ảnh val  : {len(os.listdir('/content/dataset/images/val'))}")
```

#### 👉 Phương án 2B: Mount Google Drive (Nếu bạn đã upload file lên Drive trước)
```python
# ==========================================
# CELL 2 (Cách B): LẤY TỪ GOOGLE DRIVE
# ==========================================
from google.colab import drive
import os

drive.mount('/content/drive')

# Giải nén từ Google Drive vào ổ SSD tốc độ cao của Colab
!unzip -q '/content/drive/MyDrive/pickhkt_dataset.zip' -d /content/dataset

# Kiểm tra thư mục giải nén
!ls -lh /content/dataset
print(f"Ảnh train: {len(os.listdir('/content/dataset/images/train'))}")
print(f"Ảnh val  : {len(os.listdir('/content/dataset/images/val'))}")
```

---

### CELL 3: Bắt đầu Huấn luyện YOLOv8n (120 Epochs)
```python
# ==========================================
# CELL 3: HUẤN LUYỆN YOLOV8N VỚI CẤU HÌNH TỐI ƯU
# ==========================================
from ultralytics import YOLO

# Khởi tạo mô hình pretrained nano nhẹ nhất
model = YOLO("yolov8n.pt")

results = model.train(
    data="/content/dataset/data_colab.yaml", # Cấu hình dataset 15 lớp
    epochs=120,                             # 120 epochs để tối đa hóa mAP
    imgsz=192,                              # Kích thước chuẩn ESP32-S3: 192x192
    batch=64,                               # Batch size 64 tận dụng 16GB VRAM T4
    cache='ram',                            # Cache ảnh trên RAM Colab để tăng tốc
    workers=4,                              # Số luồng CPU nạp dữ liệu
    amp=True,                               # Mixed Precision FP16
    device=0,                               # GPU 0
    patience=30,                            # Dừng sớm nếu không cải thiện sau 30 epochs
    project="/content/runs",
    name="yolov8n_agri_192",
    exist_ok=True,
    optimizer="AdamW",
    lr0=0.001,
    lrf=0.01,
    verbose=True
)

print("\n🎉 HUẤN LUYỆN HOÀN TẤT!")
print(f"Weights lưu tại: /content/runs/yolov8n_agri_192/weights/best.pt")
```

---

### CELL 4: Xem biểu đồ Loss & Độ chính xác
```python
# ==========================================
# CELL 4: HIỂN THỊ KẾT QUẢ & BIỂU ĐỒ ĐÁNH GIÁ
# ==========================================
import matplotlib.pyplot as plt
import matplotlib.image as mpimg

fig, axes = plt.subplots(1, 2, figsize=(18, 8))

# 1. Biểu đồ Loss & Metrics
res_img = mpimg.imread('/content/runs/yolov8n_agri_192/results.png')
axes[0].imshow(res_img)
axes[0].set_title("Training Loss & Metrics over Epochs", fontsize=14)
axes[0].axis('off')

# 2. Ma trận nhầm lẫn (Confusion Matrix)
try:
    cm_img = mpimg.imread('/content/runs/yolov8n_agri_192/confusion_matrix.png')
    axes[1].imshow(cm_img)
    axes[1].set_title("Confusion Matrix (15 Classes)", fontsize=14)
    axes[1].axis('off')
except Exception:
    pass

plt.tight_layout()
plt.show()

# Đánh giá trên tập Validation
metrics = model.val()
print("\n" + "=" * 60)
print(f"📊 CHỈ SỐ CHÍNH XÁC MÔ HÌNH (VALIDATION):")
print(f"   • mAP@0.50     : {metrics.box.map50 * 100:.2f}%")
print(f"   • mAP@0.50:0.95: {metrics.box.map * 100:.2f}%")
print("=" * 60)
```

---

### CELL 5: Lượng tử hóa INT8 (Full Integer Quantization)
```python
# ==========================================
# CELL 5: EXPORT SANG TFLITE INT8 (FULL QUANTIZED)
# ==========================================
# Sử dụng trực tiếp Ultralytics TFLite INT8 Export Engine
tflite_path = model.export(
    format="tflite",
    imgsz=192,
    int8=True,
    data="/content/dataset/data_colab.yaml"
)

print(f"\n✅ Đã xuất TFLite INT8 thành công: {tflite_path}")

# Kiểm tra kích thước và cấu trúc tensor
import tensorflow as tf
import os

file_size_kb = os.path.getsize(tflite_path) / 1024
print(f"Dung lượng Model: {file_size_kb:.2f} KB (Chuẩn ESP32: < 4000 KB)")

interpreter = tf.lite.Interpreter(model_path=str(tflite_path))
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

print("\n" + "=" * 60)
print("THÔNG SỐ LƯỢNG TỬ HÓA (QUANTIZATION PARAMETERS):")
print("=" * 60)
for idx, inp in enumerate(input_details):
    print(f"INPUT TENSOR [{idx}]:")
    print(f"  Shape: {inp['shape']}")
    print(f"  Dtype: {inp['dtype']}")
    print(f"  Scale: {inp['quantization_parameters']['scales']}")
    print(f"  Zero : {inp['quantization_parameters']['zero_points']}")

for idx, out in enumerate(output_details):
    print(f"\nOUTPUT TENSOR [{idx}]:")
    print(f"  Shape: {out['shape']}")
    print(f"  Dtype: {out['dtype']}")
    print(f"  Scale: {out['quantization_parameters']['scales']}")
    print(f"  Zero : {out['quantization_parameters']['zero_points']}")
print("=" * 60)
```

---

### CELL 6: Tự động tạo file `model_data.h` cho ESP32-S3
```python
# ==========================================
# CELL 6: SINH FILE C-ARRAY HEADER (MODEL_DATA.H)
# ==========================================
import os
import datetime

with open(tflite_path, 'rb') as f:
    model_bytes = f.read()

model_len = len(model_bytes)
header_path = "/content/model_data.h"

inp_scale = input_details[0]['quantization_parameters']['scales'][0]
inp_zero  = input_details[0]['quantization_parameters']['zero_points'][0]
out_scale = output_details[0]['quantization_parameters']['scales'][0]
out_zero  = output_details[0]['quantization_parameters']['zero_points'][0]

with open(header_path, 'w', encoding='utf-8') as hf:
    hf.write(f"""// Auto-generated by Google Colab on {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
// Target Hardware: ESP32-S3 (Xtensa LX7 @ 240MHz, 8MB PSRAM)
// Model: YOLOv8n INT8 Quantized (192x192x3)
// Model Size: {model_len} bytes ({model_len / 1024:.2f} KB)

#ifndef MODEL_DATA_H
#define MODEL_DATA_H

#include <cstdint>

// Quantization Constants
const float INPUT_SCALE  = {inp_scale:.16f}f;
const int   INPUT_ZERO   = {inp_zero};
const float OUTPUT_SCALE = {out_scale:.16f}f;
const int   OUTPUT_ZERO  = {out_zero};

const int INPUT_WIDTH    = 192;
const int INPUT_HEIGHT   = 192;
const int INPUT_CHANNELS = 3;
const int NUM_CLASSES    = 15;

// Total model size in bytes
const unsigned int g_yolo_model_len = {model_len};

// Align 16-byte for ESP32-S3 SIMD vector instructions
alignas(16) const unsigned char g_yolo_model_data[] = {{
""")
    for i in range(0, model_len, 16):
        chunk = model_bytes[i:i+16]
        hex_str = ', '.join(f'0x{b:02x}' for b in chunk)
        hf.write(f"  {hex_str},\n")
    hf.write("""};

#endif // MODEL_DATA_H
""")

print(f"🎉 Đã sinh thành công file header nhúng C++:")
print(f"   Đường dẫn: {header_path} ({os.path.getsize(header_path) / (1024*1024):.2f} MB)")
```

---

### CELL 7: Tải toàn bộ sản phẩm về máy tính
```python
# ==========================================
# CELL 7: ĐÓNG GÓI VÀ DOWNLOAD TOÀN BỘ KẾT QUẢ VỀ MÁY
# ==========================================
from google.colab import files
import shutil

# Nén các file trọng yếu thành 1 gói zip duy nhất
shutil.copy('/content/runs/yolov8n_agri_192/weights/best.pt', '/content/best.pt')
shutil.copy(tflite_path, '/content/best_int8.tflite')

!zip -j /content/yolov8_esp32s3_outputs.zip /content/best.pt /content/best_int8.tflite /content/model_data.h

print("⬇️ Đang bắt đầu tải gói kết quả 'yolov8_esp32s3_outputs.zip' về máy của bạn...")
files.download('/content/yolov8_esp32s3_outputs.zip')
```

---

## 5. CÁCH TÍCH HỢP FILE KẾT QUẢ VÀO DỰ ÁN ESP32-S3

Sau khi giải nén file `yolov8_esp32s3_outputs.zip` vừa tải từ Google Colab về, bạn chỉ cần sao chép các file vào vị trí tương ứng trong thư mục dự án `D:\pickhkt`:

| File tải về từ Colab | Sao chép đè vào đường dẫn trên máy tính | Mục đích sử dụng |
| :--- | :--- | :--- |
| **`model_data.h`** | [D:\pickhkt\05_esp32s3_firmware\include\model_data.h](file:///d:/pickhkt/05_esp32s3_firmware/include/model_data.h) | **Trực tiếp biên dịch vào ESP32-S3 firmware** (Đã có sẵn scale, zero point và mảng hex). |
| **`best_int8.tflite`** | [D:\pickhkt\04_training_and_export\best_int8.tflite](file:///d:/pickhkt/04_training_and_export/best_int8.tflite) | Chạy mô phỏng kiểm thử độ trễ bằng `test_tflite_inference.py`. |
| **`best.pt`** | [D:\pickhkt\04_training_and_export\runs\yolov8n_agri_192\weights\best.pt](file:///d:/pickhkt/04_training_and_export/runs/yolov8n_agri_192/weights/best.pt) | Lưu trữ checkpoint gốc phòng khi cần fine-tune thêm. |

---

## 6. MẸO GIỮ COLAB KHÔNG BỊ NGẮT KẾT NỐI & XỬ LÝ SỰ CỐ

### 💡 Mẹo chống treo / đứt kết nối Colab khi đang train:
1. Nhấn phím `F12` (hoặc chuột phải chọn **Inspect / Kiểm tra**) trên trình duyệt Colab.
2. Chuyển sang thẻ **Console**.
3. Dán đoạn mã JavaScript bên dưới vào và nhấn `Enter`:
   ```javascript
   function ClickConnect(){
     console.log("Giữ kết nối Colab..."); 
     document.querySelector("colab-connect-button").shadowRoot.getElementById('connect').click()
   }
   setInterval(ClickConnect, 60000)
   ```
   > *Đoạn mã này sẽ tự động tương tác mỗi phút 1 lần để Google Colab không bao giờ rơi vào trạng thái Sleep/Timeout.*

### ⚠️ Xử lý sự cố thường gặp trên Colab:
* **Hết hạn mức GPU (GPU quota exceeded):** Nếu tài khoản Google của bạn tạm thời hết hạn mức GPU T4, bạn chỉ cần chuyển sang một tài khoản Google khác hoặc chuyển runtime sang CPU (chạy lâu hơn khoảng 2-3 tiếng).
* **Mất kết nối giữa chừng:** Nhờ có `save=True`, mỗi epoch Colab đều lưu tạm trọng số tại `/content/runs/yolov8n_agri_192/weights/last.pt`, bạn có thể tiếp tục train bằng cách truyền tham số `resume=True`.

---

> ✅ **HOÀN TOÀN TỰ ĐỘNG:** Quy trình trên đã được chuẩn hóa để bạn chỉ cần mở Colab, chạy từ Cell 1 đến Cell 7 là có ngay file firmware C++ hoàn chỉnh nạp vào ESP32-S3!
