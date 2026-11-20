# 04_training_and_export

Thư mục chứa toàn bộ script huấn luyện YOLOv8n, lượng tử hóa INT8 TFLite, và kiểm thử mô hình.

👉 **Vui lòng đọc tài liệu hướng dẫn chi tiết tại:**
* [TRAINING_GUIDE.md](../TRAINING_GUIDE.md) (Hướng dẫn huấn luyện tổng thể & Local GPU)
* [COLAB_TRAINING_GUIDE.md](../COLAB_TRAINING_GUIDE.md) (Cẩm nang từng bước chạy trên Google Colab miễn phí)

### Các script chính:
1. `train_rtx5060ti.py`: Huấn luyện YOLOv8n trên GPU local.
2. `Train_Colab_Backup.ipynb`: Notebook huấn luyện trên Google Colab GPU.
3. `export_int8_tflite.py`: Lượng tử hóa mô hình sang INT8 TFLite và xuất C-Array cho ESP32-S3.
4. `test_tflite_inference.py`: Kiểm thử độ chính xác và độ trễ mô hình TFLite trên PC.
