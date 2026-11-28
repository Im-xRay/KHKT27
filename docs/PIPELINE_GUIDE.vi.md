# Hướng dẫn Quy trình Thực hiện (Pipeline Guide)

Toàn bộ các bước từ thu thập ảnh đến xuất file cho vi điều khiển đều chạy qua CLI thống nhất trên một máy tính: `python -m agrisort <command>`.

---

## 1. Thu thập Ảnh thô

Tải ảnh theo danh sách 15 lớp và từ khóa cấu hình trong `configs/classes.yaml`:

```bash
python -m agrisort collect --out data/raw --engine bing --min-side 120
```

Có thể thu thập bổ sung riêng một số lớp hoặc đổi sang Google:

```bash
python -m agrisort collect --engine google --classes durian_ripe disease_anthracnose
```

---

## 2. Làm sạch & Khử trùng lặp

Loại bỏ file hỏng hoặc kích thước nhỏ hơn `80px`, chuyển 100% ảnh về định dạng RGB JPEG và lọc trùng bằng perceptual hash:

```bash
python -m agrisort clean --raw-dir data/raw --min-side 80
```

---

## 3. Gán nhãn Tự động, Chia Tập & Tăng cường Dữ liệu

Chia tập `train`/`val` (mặc định 80/20) **trước khi** augment để chống rò rỉ dữ liệu, tạo bounding box bằng ngưỡng Otsu, resize `192×192` và sinh 4 biến thể cho mỗi ảnh:

```bash
python -m agrisort label --raw-dir data/raw --out-dir data/processed --train-ratio 0.8
```

> **Ghi chú thực nghiệm:** Phương pháp Otsu phù hợp khi vật thể nằm trên nền đơn giản. Để đạt độ chính xác cao hơn khi đưa vào mô hình băng tải thực tế, nên hiệu chỉnh lại nhãn bằng LabelImg hoặc Roboflow trước khi huấn luyện.

Xuất biểu đồ phân bố và lưới ảnh minh họa:

```bash
python -m agrisort visualize --dataset data/processed --out-dir outputs/visualizations
```

---

## 4. Huấn luyện Mô hình YOLOv8n

Sử dụng cấu hình mặc định trong `configs/train.yaml` (`--device auto` tự dùng GPU nếu có, hoặc chạy CPU):

```bash
python -m agrisort train --data data/processed/dataset.yaml --epochs 80 --device auto
```

Hoặc chạy thử nghiệm nhanh trên bộ dữ liệu mẫu đi kèm:

```bash
python -m agrisort train --data data/sample_yolo/dataset.yaml --epochs 5 --device auto
```

---

## 5. Lượng tử hóa INT8 TFLite & Sinh Header C++

Chuyển đổi mô hình `.pt` (hoặc `--saved-model`) sang TFLite INT8 và tự động cập nhật `firmware/include/model_data.h`:

```bash
python -m agrisort export \
  --weights runs/yolov8n_agri_192/weights/best.pt \
  --data data/processed/dataset.yaml \
  --out-tflite models/yolov8n_agri_192_int8.tflite \
  --out-header firmware/include/model_data.h
```

Nếu chỉ cần sinh lại `model_data.h` từ file `.tflite` có sẵn:

```bash
python -m agrisort header \
  --tflite models/yolov8n_agri_192_int8.tflite \
  --out firmware/include/model_data.h
```

---

## 6. Nạp Firmware lên ESP32-S3

```bash
cd firmware
pio run --target upload
pio device monitor
```
