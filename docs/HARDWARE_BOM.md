# Danh mục Linh kiện Phần cứng & Sơ đồ Đấu nối (Dự án KHKT)

## 1. Linh kiện Bắt buộc

| STT | Linh kiện | Thông số kỹ thuật | Ghi chú |
|---|---|---|---|
| 1 | **ESP32-S3-DevKitC-1** (hoặc `ESP32-S3-CAM`) | **Bắt buộc có 8 MB OPI PSRAM** | ESP32 thường / ESP32-C3 không đủ RAM cho Tensor Arena 2.5 MB |
| 2 | **Camera OV2640** | RGB565, QVGA (`320×240`) | Tích hợp sẵn trên bo ESP32-S3-CAM |
| 3 | **Động cơ Servo** | `SG90` (mẫu nhẹ) hoặc `MG996R` (cần gạt lớn) | Điều khiển PWM 50 Hz qua `GPIO 2` |
| 4 | **Nguồn rời 5V / 2A** | Cấp riêng cho Servo | Tránh sụt áp làm ESP32-S3 tự khởi động lại |
| 5 | **LED chỉ thị + Điện trở 330 Ω** | LED 5 mm | Nối qua `GPIO 4` |
| 6 | **Tụ điện 1000 µF / 16V** | Lọc nhiễu nguồn Servo | Hàn song song vào đường 5V – GND của Servo |

---

## 2. Bảng Chân GPIO (`firmware/include/board_pins.h`)

| Tín hiệu | GPIO | Tín hiệu | GPIO |
|---|---|---|---|
| `XCLK` | `10` | `D0` (Y2) | `15` |
| `SIOD` (SDA) | `40` | `D1` (Y3) | `17` |
| `SIOC` (SCL) | `39` | `D2` (Y4) | `18` |
| `VSYNC` | `38` | `D3` (Y5) | `16` |
| `HREF` | `47` | `D4` (Y6) | `14` |
| `PCLK` | `13` | `D5` (Y7) | `12` |
| `SERVO_PWM` | `2` | `D6` (Y8) | `11` |
| `STATUS_LED` | `4` | `D7` (Y9) | `48` |

---

## 3. Sơ đồ Đấu nối Nguồn & Tín hiệu

```
Nguồn 5V/2A (+) ──┬──────────────────────────► Servo VCC
                  ├── [Tụ 1000µF] ───┐
                  └──────────────────|───────► ESP32-S3 5V (nếu không cấp qua USB)
Nguồn 5V/2A (-) ──┴──────────────────┴───────► GND chung (ESP32-S3 GND + Servo GND)

ESP32-S3 GPIO 2  ────────────────────────────► Tín hiệu PWM Servo
ESP32-S3 GPIO 4  ──► 330 Ω ──► LED (+) ──────► GND
```

### Lưu ý kỹ thuật khi lắp ráp mô hình KHKT
- **Tuyệt đối không** lấy nguồn từ chân 3.3V hoặc chân 5V của ESP32-S3 để nuôi trực tiếp Servo.
- Luôn nối **chung GND** giữa mạch ESP32-S3 và bộ nguồn 5V cấp cho Servo.
- Khi nạp code qua PlatformIO, kiểm tra cấu hình `board_build.memory_type = qio_opi` phù hợp với loại Flash/PSRAM trên bo mạch thực tế.
