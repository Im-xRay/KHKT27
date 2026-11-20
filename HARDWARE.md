# Danh sách Linh kiện Phần cứng

## 1. Vi điều khiển & Camera

| STT | Linh kiện | Số lượng | Giá tham khảo | Ghi chú |
|-----|-----------|----------|---------------|---------|
| 1 | **ESP32-S3-DevKitC-1** (hoặc ESP32-S3-WROOM-1-N8R8) | 1 | 150,000 VNĐ | **BẮT BUỘC** có PSRAM OPI 8MB |
| 2 | **Module Camera OV2640** cho ESP32-S3 | 1 | 80,000 VNĐ | RGB565, 2MP, tích hợp sẵn vào ESP32-S3-CAM |
| 3 | Cáp USB Type-C | 1 | 20,000 VNĐ | Để nạp code + cấp nguồn |

**⚠️ Chú ý:**
- Phải dùng ESP32-**S3** (có PSRAM), không dùng ESP32-WROOM hoặc ESP32-C3
- Nếu mua module ESP32-S3-CAM → camera đã tích hợp sẵn, chỉ cần mua thêm Servo

---

## 2. Servo Motor

| STT | Linh kiện | Số lượng | Giá | Ghi chú |
|-----|-----------|----------|-----|---------|
| 4 | **Servo SG90** (9g, 180°) | 1 | 25,000 VNĐ | Nhẹ, đủ cho phân loại nhỏ |
| 5 | Hoặc **Servo MG996R** (55g, 180°, kim loại) | 1 | 70,000 VNĐ | Mạnh hơn, cho băng tải nặng |

**Lựa chọn:**
- Dùng **SG90** nếu chỉ gạt trái cây nhẹ
- Dùng **MG996R** nếu cần mô men xoắn lớn (gạt hộp, băng tải)

---

## 3. Nguồn

| STT | Linh kiện | Số lượng | Giá | Ghi chú |
|-----|-----------|----------|-----|---------|
| 6 | Adapter nguồn **5V/2A** (USB hoặc DC jack) | 1 | 35,000 VNĐ | Cho Servo (SG90 cần ~500mA stall) |
| 7 | Module buck DC-DC (nếu dùng nguồn 12V) | 1 | 15,000 VNĐ | Chuyển 12V → 5V cho ESP và Servo |
| 8 | Breadboard 830 lỗ | 1 | 20,000 VNĐ | Để đấu nối |
| 9 | Dây cắm Dupont (đực-cái, cái-cái) | 10 | 10,000 VNĐ | |

---

## 4. Phụ kiện

| STT | Linh kiện | Số lượng | Giá | Ghi chú |
|-----|-----------|----------|-----|---------|
| 10 | LED 5mm (đỏ hoặc xanh) | 1 | 1,000 VNĐ | Chỉ thị hoạt động |
| 11 | Điện trở 330Ω | 1 | 500 VNĐ | Hạn dòng cho LED |
| 12 | Tụ điện 1000µF / 16V | 1 | 3,000 VNĐ | Lọc nhiễu nguồn Servo |
| 13 | Hộp nhựa (10×15cm) | 1 | 25,000 VNĐ | Vỏ hộp dự án |

---

## 5. Băng tải / Cơ cấu gạt (tùy chọn)

| STT | Linh kiện | Số lượng | Giá |
|-----|-----------|----------|-----|
| 14 | Băng tải mini 30cm (motor DC 12V) | 1 | 150,000 VNĐ |
| 15 | Driver động cơ L298N | 1 | 30,000 VNĐ |
| 16 | Nguồn 12V/3A | 1 | 80,000 VNĐ |
| 17 | Tấm acrylic / gỗ 5mm (làm máng dẫn) | 1 tấm | 50,000 VNĐ |

---

## 6. Tổng chi phí

### Cấu hình Tối thiểu (Test trên bàn)
```
ESP32-S3-CAM      : 150,000 VNĐ
Servo SG90        :  25,000 VNĐ
Nguồn 5V/2A       :  35,000 VNĐ
Breadboard + dây  :  30,000 VNĐ
LED + điện trở    :   5,000 VNĐ
─────────────────────────────
Tổng              : 245,000 VNĐ (~$10 USD)
```

### Cấu hình Hoàn chỉnh (Có băng tải)
```
Cấu hình tối thiểu: 245,000 VNĐ
Băng tải mini     : 150,000 VNĐ
L298N             :  30,000 VNĐ
Nguồn 12V/3A      :  80,000 VNĐ
Acrylic / gỗ      :  50,000 VNĐ
Hộp nhựa          :  25,000 VNĐ
─────────────────────────────
Tổng              : 580,000 VNĐ (~$24 USD)
```

---

## Sơ đồ Kết nối

```
┌─────────────────────────────────────────┐
│         ESP32-S3-DevKitC-1              │
│  [Camera OV2640 tích hợp]               │
│                                         │
│  GPIO 2  ────────────► Servo Signal    │
│  GND     ────────────► Servo GND       │
│  (External 5V) ───────► Servo VCC      │
│                                         │
│  GPIO 4  ───┬─ 330Ω ──► LED ───► GND  │
│             │                           │
│  3.3V ──────┘ (hoặc dùng chân GPIO)    │
│                                         │
│  GND ─────────────────► Nguồn 5V GND  │
│  5V  ─────────────────► Nguồn 5V +    │
└─────────────────────────────────────────┘

Adapter 5V/2A
   (+) ──► Breadboard (+)  ──► ESP32-S3 5V + Servo VCC
   (-) ──► Breadboard GND  ──► ESP32-S3 GND + Servo GND

Tụ 1000µF: hàn song song với nguồn Servo (+ và GND)
```

---

## Lưu ý Quan trọng

### ⚠️ Nguồn Servo
- **KHÔNG** cấp Servo từ chân 3.3V hoặc 5V của ESP32-S3 → sẽ làm ESP reset khi Servo quay
- **BẮT BUỘC** dùng nguồn 5V riêng (adapter hoặc pin 18650 x2)
- Nối chung GND giữa ESP32-S3 và nguồn Servo

### ⚠️ PSRAM
- Nếu mua ESP32-S3 không có PSRAM → **KHÔNG** chạy được TFLite (thiếu RAM)
- Kiểm tra: Serial monitor phải hiện `PSRAM free: 7xxx KB`

### ⚠️ Camera
- Module ESP32-S3-CAM thường đi kèm OV2640, không cần mua rời
- Nếu mua ESP32-S3 DevKit rời → phải mua thêm module camera FPC riêng

---

## Nơi mua (Việt Nam)

- **Nhanh Vô Điện Tử:** nhanh.vn
- **Linh kiện điện tử Sài Gòn:** dientusg.com
- **Hồ Chí Minh:** Phố Trần Quang Khải, Quận 1 (chợ linh kiện)
- **Hà Nội:** Ngõ Láng Hạ (chợ Nhà Thờ)
- **Shopee / Lazada:** Search "ESP32-S3 PSRAM camera"

---

*File này là checklist mua sắm — in ra mang đi chợ linh kiện!*
