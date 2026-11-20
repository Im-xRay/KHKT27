#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
BƯỚC 3: GÁN NHÃN TỰ ĐỘNG & DATA AUGMENTATION (CHUẨN HÓA ESP32-S3 YOLOv8)
- Đảm bảo 100% 15 lớp đều được xử lý đầy đủ.
- KHẮC PHỤC TRIỆT ĐỂ LỖI DATA LEAKAGE: Chia Train / Val trên cấp độ ảnh gốc trước, sau đó mới augment.
- Chuẩn kích thước: 192x192.
- Chuẩn tọa độ YOLO: [0.0..1.0].
"""

import sys
import io
import os
import cv2
import random
import shutil
import numpy as np
from pathlib import Path

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "01_raw_images"
OUT_DIR = PROJECT_ROOT / "02_dataset_yolo"

TARGET_SIZE = 192
TRAIN_RATIO = 0.8

CLASS_MAP = {
    "xoai_xanh": 0, "xoai_chin": 1, "thanh_long_xanh": 2, "thanh_long_chin": 3,
    "sau_rieng_chin": 4, "ca_chua_xanh": 5, "ca_chua_chin": 6, "benh_than_thu": 7,
    "benh_dom_rong": 8, "benh_nam_hong": 9, "benh_suong_mai": 10, "oi_xanh": 11,
    "oi_chin": 12, "chuoi_xanh": 13, "chuoi_chin": 14
}

CLASS_NAMES = [
    "xoai_xanh", "xoai_chin", "thanh_long_xanh", "thanh_long_chin", "sau_rieng_chin",
    "ca_chua_xanh", "ca_chua_chin", "benh_than_thu", "benh_dom_rong", "benh_nam_hong",
    "benh_suong_mai", "oi_xanh", "oi_chin", "chuoi_xanh", "chuoi_chin"
]


def auto_bbox(img):
    """Tự động phát hiện Bounding Box vật thể chính bằng Otsu threshold"""
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        c = max(contours, key=cv2.contourArea)
        x, y, bw, bh = cv2.boundingRect(c)
        xc = (x + bw / 2.0) / w
        yc = (y + bh / 2.0) / h
        bw_norm = bw / w
        bh_norm = bh / h
        return (
            max(0.05, min(0.95, xc)),
            max(0.05, min(0.95, yc)),
            max(0.10, min(0.90, bw_norm)),
            max(0.10, min(0.90, bh_norm))
        )
    else:
        return (0.5, 0.5, 0.82, 0.82)


def augment_image(img, bbox):
    """Tạo 4 biến thể tăng cường dữ liệu giữ đúng tương quan tọa độ nhãn"""
    variants = []
    # 1. Gốc
    variants.append((img.copy(), bbox))

    # 2. Lật ngang (Horizontal Flip)
    img_flip_h = cv2.flip(img, 1)
    xc_flip = 1.0 - bbox[0]
    variants.append((img_flip_h, (xc_flip, bbox[1], bbox[2], bbox[3])))

    # 3. Tăng sáng nhẹ (Bright+)
    img_bright = cv2.convertScaleAbs(img, alpha=1.2, beta=0)
    variants.append((img_bright, bbox))

    # 4. Giảm sáng & Lật dọc (Dark + Vertical Flip)
    img_dark = cv2.convertScaleAbs(img, alpha=0.85, beta=0)
    img_dark_flip = cv2.flip(img_dark, 0)
    yc_flip = 1.0 - bbox[1]
    variants.append((img_dark_flip, (bbox[0], yc_flip, bbox[2], bbox[3])))

    return variants


def process_dataset():
    print("=" * 70)
    print("🚀 BẮT ĐẦU QUY TRÌNH GÁN NHÃN & AUGMENTATION (CHỐNG DATA LEAKAGE)")
    print("=" * 70)

    # Đảm bảo thư mục tồn tại và sạch sẽ
    for split in ['train', 'val']:
        img_s = OUT_DIR / 'images' / split
        lbl_s = OUT_DIR / 'labels' / split
        img_s.mkdir(exist_ok=True, parents=True)
        lbl_s.mkdir(exist_ok=True, parents=True)
        # Xóa file cũ
        for f in img_s.glob("*.*"):
            f.unlink()
        for f in lbl_s.glob("*.*"):
            f.unlink()

    train_samples = []
    val_samples = []

    # Cố định random seed để kết quả tái lập 100%
    random.seed(42)

    for class_name in sorted(CLASS_MAP.keys()):
        class_id = CLASS_MAP[class_name]
        class_dir = RAW_DIR / class_name

        if not class_dir.exists():
            print(f"⚠️ Bỏ qua {class_name}: không tìm thấy thư mục")
            continue

        images = sorted(list(class_dir.glob("*.jpg")))
        if len(images) == 0:
            print(f"⚠️ Bỏ qua {class_name}: 0 ảnh")
            continue

        print(f"\n📂 Đang xử lý [{class_id:2d}] {class_name:<20} ({len(images)} ảnh thô)")

        # 1. BẢO VỆ CHỐNG DATA LEAKAGE: Chia Train / Val trên danh sách ảnh gốc trước
        class_images = images.copy()
        random.shuffle(class_images)

        n_train_raw = int(len(class_images) * TRAIN_RATIO)
        if n_train_raw == len(class_images) and len(class_images) > 1:
            n_train_raw -= 1

        train_raw = class_images[:n_train_raw]
        val_raw = class_images[n_train_raw:]

        print(f"   • Phân chia gốc: {len(train_raw)} ảnh Train | {len(val_raw)} ảnh Val")

        # 2. Xử lý tập TRAIN: Augment 4 biến thể
        for img_path in train_raw:
            try:
                img = cv2.imread(str(img_path))
                if img is None:
                    continue
                img_resized = cv2.resize(img, (TARGET_SIZE, TARGET_SIZE), interpolation=cv2.INTER_AREA)
                bbox = auto_bbox(img_resized)
                aug_variants = augment_image(img_resized, bbox)

                for idx, (aug_img, aug_bbox) in enumerate(aug_variants):
                    train_samples.append({
                        'image': aug_img,
                        'bbox': aug_bbox,
                        'class_id': class_id,
                        'source': f"{class_name}_{img_path.stem}_train_aug{idx}"
                    })
            except Exception as e:
                print(f"   ⚠️ Lỗi train {img_path.name}: {e}")

        # 3. Xử lý tập VAL: Giữ độc lập hoàn toàn với tập Train
        for img_path in val_raw:
            try:
                img = cv2.imread(str(img_path))
                if img is None:
                    continue
                img_resized = cv2.resize(img, (TARGET_SIZE, TARGET_SIZE), interpolation=cv2.INTER_AREA)
                bbox = auto_bbox(img_resized)
                # Augment val giữ nguyên phân bố kích thước 4x độc lập
                aug_variants = augment_image(img_resized, bbox)

                for idx, (aug_img, aug_bbox) in enumerate(aug_variants):
                    val_samples.append({
                        'image': aug_img,
                        'bbox': aug_bbox,
                        'class_id': class_id,
                        'source': f"{class_name}_{img_path.stem}_val_aug{idx}"
                    })
            except Exception as e:
                print(f"   ⚠️ Lỗi val {img_path.name}: {e}")

    # Xáo trộn nội bộ trong từng tập sau khi đã cô lập hoàn toàn Train và Val
    random.shuffle(train_samples)
    random.shuffle(val_samples)

    print("\n" + "=" * 70)
    print(f"📊 KẾT QUẢ PHÂN CHIA TẬP DỮ LIỆU CUỐI CÙNG:")
    print(f"   • Tổng Train: {len(train_samples)} mẫu")
    print(f"   • Tổng Val  : {len(val_samples)} mẫu")
    print(f"   • Tỷ lệ     : {len(train_samples)/(len(train_samples)+len(val_samples))*100:.1f}% / {len(val_samples)/(len(train_samples)+len(val_samples))*100:.1f}%")
    print("=" * 70)

    # Ghi file ảnh và file nhãn .txt
    for split_name, samples in [('train', train_samples), ('val', val_samples)]:
        print(f"💾 Đang ghi {len(samples)} file vào images/{split_name} và labels/{split_name}...")
        for i, sample in enumerate(samples):
            img_file = OUT_DIR / 'images' / split_name / f"{i:05d}.jpg"
            label_file = OUT_DIR / 'labels' / split_name / f"{i:05d}.txt"

            cv2.imwrite(str(img_file), sample['image'])

            cls_id = sample['class_id']
            xc, yc, w, h = sample['bbox']
            label_file.write_text(f"{cls_id} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}\n", encoding='utf-8')

    # Cập nhật YAML configs
    yaml_local = OUT_DIR / "data_local_pc.yaml"
    with open(yaml_local, 'w', encoding='utf-8') as f:
        f.write(f"""path: {OUT_DIR.as_posix()}
train: images/train
val: images/val

nc: 15
names: {CLASS_NAMES}
""")

    yaml_colab = OUT_DIR / "data_colab.yaml"
    with open(yaml_colab, 'w', encoding='utf-8') as f:
        f.write(f"""path: /content/dataset
train: images/train
val: images/val

nc: 15
names: {CLASS_NAMES}
""")

    print("✅ Đã cập nhật thành công data_local_pc.yaml và data_colab.yaml.")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    process_dataset()
