#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
BƯỚC 2: LÀM SẠCH, CHUẨN HÓA ĐỊNH DẠNG RGB & KHỬ TRÙNG LẶP DỮ LIỆU
"""

import sys
import io
import os
import hashlib
from pathlib import Path
from PIL import Image

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

BASE_DIR = Path(__file__).resolve().parent.parent / "01_raw_images"

try:
    import imagehash
    HAS_IMAGEHASH = True
except ImportError:
    HAS_IMAGEHASH = False


def compute_hash(img):
    """Tính toán perceptual hash để phát hiện ảnh trùng lặp"""
    if HAS_IMAGEHASH:
        return imagehash.average_hash(img)
    # Fallback: aHash đơn giản bằng PIL (resize 8x8 -> grayscale -> compare với mean)
    img_thumb = img.convert('L').resize((8, 8), Image.Resampling.LANCZOS)
    pixels = list(img_thumb.getdata())
    avg = sum(pixels) / len(pixels)
    bits = "".join(['1' if p > avg else '0' for p in pixels])
    return bits


def clean_and_dedup():
    total_before = 0
    total_after = 0
    stats = {}

    print("=" * 70)
    print("🚀 BẮT ĐẦU QUY TRÌNH LÀM SẠCH VÀ CHUẨN HÓA DỮ LIỆU THÔ")
    print("=" * 70)

    for class_dir in sorted(BASE_DIR.iterdir()):
        if not class_dir.is_dir():
            continue

        class_name = class_dir.name
        files = [f for f in class_dir.iterdir() if f.is_file() and not f.name.startswith(".")]
        count_before = len(files)
        total_before += count_before

        print(f"\n📂 Class: {class_name:<20} (Ban đầu: {count_before} file)")

        # 1. Xóa file lỗi, rỗng hoặc quá nhỏ (< 80x80)
        valid_files = []
        removed_invalid = 0
        for fpath in files:
            try:
                if fpath.stat().st_size == 0:
                    fpath.unlink()
                    removed_invalid += 1
                    continue
                with Image.open(fpath) as img:
                    w, h = img.size
                    if w < 80 or h < 80:
                        fpath.unlink()
                        removed_invalid += 1
                        continue
                valid_files.append(fpath)
            except Exception:
                fpath.unlink(missing_ok=True)
                removed_invalid += 1

        print(f"   • Đã xóa {removed_invalid} file hỏng / kích thước quá nhỏ (< 80px)")

        # 2. Ép chuẩn hóa 100% file sang RGB 3-kênh JPEG
        converted = 0
        normalized_files = []
        for idx, fpath in enumerate(valid_files):
            try:
                with Image.open(fpath) as img:
                    img_rgb = img.convert("RGB")
                    new_path = class_dir / f"{idx:06d}.jpg"
                    temp_path = class_dir / f"tmp_{idx:06d}.jpg"
                    img_rgb.save(temp_path, "JPEG", quality=95)

                fpath.unlink(missing_ok=True)
                if temp_path.exists():
                    temp_path.rename(new_path)
                    normalized_files.append(new_path)
                    converted += 1
            except Exception as e:
                print(f"   ⚠️ Lỗi chuyển đổi {fpath.name}: {e}")

        print(f"   • Đã chuẩn hóa {converted} file sang chuẩn 3-kênh RGB JPEG")

        # 3. Khử trùng lặp (Deduplication)
        seen_hashes = set()
        removed_dup = 0
        for fpath in list(class_dir.glob("*.jpg")):
            try:
                with Image.open(fpath) as img:
                    h = compute_hash(img)
                if h in seen_hashes:
                    fpath.unlink()
                    removed_dup += 1
                else:
                    seen_hashes.add(h)
            except Exception:
                pass

        print(f"   • Đã loại bỏ {removed_dup} file trùng lặp (Duplicate)")

        count_after = len(list(class_dir.glob("*.jpg")))
        total_after += count_after
        stats[class_name] = count_after
        print(f"   -> Kết quả: {count_after} ảnh sạch đạt tiêu chuẩn.")

    print("\n" + "=" * 70)
    print(f"🎉 TỔNG KẾT: Trước làm sạch: {total_before} ảnh | Sau làm sạch: {total_after} ảnh")
    print("=" * 70)


if __name__ == "__main__":
    clean_and_dedup()
