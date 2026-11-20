# CHANGELOG

## [2026-11-11] - Initial Release

### ✅ Hoàn thành
- [x] Tạo cấu trúc thư mục dự án
- [x] Script thu thập ảnh (icrawler Bing, 340 ảnh thô)
- [x] Script làm sạch & khử trùng (320 ảnh sạch)
- [x] Script auto-label + augmentation (1360 mẫu YOLO)
- [x] Script huấn luyện YOLOv8n (train_rtx5060ti.py)
- [x] Colab notebook backup (Train_Colab_Backup.ipynb)
- [x] Script export INT8 TFLite (export_int8_tflite.py)
- [x] Firmware ESP32-S3 PlatformIO hoàn chỉnh (main.cpp)
- [x] Cấu hình chân GPIO (config_pins.h)
- [x] Map class → góc servo (class_mapping.h)
- [x] Tài liệu README.md, GUIDE.md, HARDWARE.md
- [x] Script đóng gói dataset (package_dataset.py)

### 📊 Dataset Statistics
- Tổng class: 15 (13 có dữ liệu, 2 thiếu)
- Ảnh thô: 340 → 320 sạch
- Mẫu train: 1088
- Mẫu val: 272
- Kích thước: 192×192×3
- Augmentation: 4× (Original, Flip-H, Bright+, Dark+Flip-V)

### ⚠️ Known Issues
- Class `sau_rieng_chin` và `benh_than_thu` chưa có dữ liệu (Bing chặn)
- Auto-bbox bằng Otsu có thể không chính xác 100% → khuyến nghị re-annotate bằng Roboflow
- Model chưa train thực tế (cần máy GPU)

---

## [TODO] - Kế hoạch phát triển

### 🔥 Ưu tiên cao
- [ ] Bổ sung ảnh cho 2 class còn thiếu (thủ công hoặc từ Kaggle)
- [ ] Train model trên RTX 5060 Ti hoặc Colab
- [ ] Export TFLite INT8 và cập nhật quantization params
- [ ] Test firmware trên ESP32-S3 thực tế
- [ ] Đo latency inference (mục tiêu <300ms)
- [ ] Đo accuracy trên tập test (mục tiêu mAP50 >0.85)

### 🚀 Cải thiện
- [ ] Tăng dataset lên 100-150 ảnh/class
- [ ] Re-annotate toàn bộ dataset bằng Roboflow
- [ ] Thử YOLOv8s (nếu PSRAM đủ)
- [ ] Thêm TTA (Test-Time Augmentation)
- [ ] Thêm NMS IoU threshold tuning
- [ ] Thử giảm imgsz xuống 160 để tăng tốc

### 🔧 Tính năng mới
- [ ] Thêm WiFi logging (gửi kết quả lên server MQTT)
- [ ] Lưu ảnh vào SD card kèm timestamp
- [ ] Thêm LCD I2C hiển thị kết quả
- [ ] Multi-servo cho 4-5 luồng phân loại chi tiết hơn
- [ ] Tích hợp cân điện tử (phân loại theo trọng lượng)
- [ ] Web dashboard real-time (ESP32 làm server)

### 📚 Tài liệu
- [ ] Quay video demo hoạt động
- [ ] Viết báo cáo KHKT đầy đủ (giới thiệu, phương pháp, kết quả, kết luận)
- [ ] Vẽ sơ đồ mạch Fritzing
- [ ] Chụp ảnh sản phẩm hoàn chỉnh

### 🧪 Testing
- [ ] Test 100 mẫu thực tế từng class
- [ ] Đo confusion matrix trên ESP32-S3
- [ ] Test độ bền băng tải (10,000 chu kỳ)
- [ ] Test nhiệt độ hoạt động (25-40°C)

---

## Phiên bản kế tiếp

### v2.0 - Edge AI Plus
- [ ] Thêm phát hiện khuyết tật bề mặt (vết nứt, vết sâu)
- [ ] Multi-task model (phân loại + segmentation)
- [ ] Tích hợp Bluetooth để điều khiển từ smartphone
- [ ] OTA firmware update qua WiFi
- [ ] Power management (chế độ sleep khi không dùng)

### v3.0 - Production Ready
- [ ] PCB tùy chỉnh thay breadboard
- [ ] Vỏ hộp nhựa in 3D chuyên dụng
- [ ] Băng tải 1m với 3 servo
- [ ] Hệ thống chiếu sáng LED ổn định
- [ ] Touchscreen HMI cho operator

