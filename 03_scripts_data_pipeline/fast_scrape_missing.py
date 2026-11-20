#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
FAST DIRECT SCRAPER FOR MISSING CLASSES
Thu thập ảnh chất lượng cao trực tiếp cho các lớp còn thiếu:
- sau_rieng_chin
- benh_than_thu
- ca_chua_chin
- thanh_long_chin
"""

import os
import re
import sys
import time
import requests
from pathlib import Path
from PIL import Image
from io import BytesIO

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
}

BASE_DIR = Path(__file__).resolve().parent.parent / "01_raw_images"

TARGETS = {
    "benh_than_thu": [
        "anthracnose mango fruit disease",
        "fruit anthracnose fungal spots",
        "colletotrichum fruit rot disease",
        "benh than thu trai cay",
        "anthracnose papaya fruit lesion"
    ],
    "sau_rieng_chin": [
        "durian fruit ripe yellow flesh",
        "ripe durian fruit open",
        "durian fruit on tree ripe",
        "sau rieng chin com vang",
        "harvested ripe durian"
    ],
    "ca_chua_chin": [
        "fresh ripe red tomato single",
        "ripe red tomatoes on vine",
        "harvested ripe tomatoes",
        "ca chua chin do"
    ],
    "thanh_long_chin": [
        "ripe red dragon fruit pitaya",
        "red dragon fruit harvested",
        "thanh long chin do",
        "pitaya ripe open red fruit"
    ]
}

TARGET_MIN = 35  # Tối thiểu 35 ảnh cho mỗi class


def get_bing_image_urls(query, max_urls=40):
    urls = []
    first = 0
    while len(urls) < max_urls and first < 100:
        url = f"https://www.bing.com/images/async?q={requests.utils.quote(query)}&first={first}&count=35"
        try:
            r = requests.get(url, headers=HEADERS, timeout=10)
            if r.status_code != 200:
                break
            found = [m.group(1) for m in re.finditer(r'murl&quot;:&quot;(http[^&]+)&quot;', r.text)]
            if not found:
                break
            for u in found:
                if u not in urls:
                    urls.append(u)
            first += len(found)
            time.sleep(0.5)
        except Exception as e:
            print(f"    Lỗi query {query}: {e}")
            break
    return urls[:max_urls]


def download_and_validate(url, save_path):
    try:
        r = requests.get(url, headers=HEADERS, timeout=8)
        if r.status_code != 200:
            return False
        img = Image.open(BytesIO(r.content))
        img.verify()
        # Mở lại để decode và convert
        img = Image.open(BytesIO(r.content))
        w, h = img.size
        if w < 100 or h < 100:
            return False
        img_rgb = img.convert("RGB")
        img_rgb.save(save_path, "JPEG", quality=92)
        return True
    except Exception:
        return False


def main():
    print("=" * 70)
    print("🚀 BẮT ĐẦU THU THẬP TỰ ĐỘNG CÁC LỚP THIẾU DỮ LIỆU THÔ")
    print("=" * 70)

    for class_name, queries in TARGETS.items():
        save_dir = BASE_DIR / class_name
        save_dir.mkdir(parents=True, exist_ok=True)

        existing_files = list(save_dir.glob("*.jpg"))
        existing_count = len(existing_files)
        print(f"\n📂 Lớp: {class_name:<20} | Hiện có: {existing_count}/{TARGET_MIN} ảnh")

        if existing_count >= TARGET_MIN:
            print(f"   ✅ Đã đạt mục tiêu tối thiểu ({existing_count} ảnh).")
            continue

        needed = TARGET_MIN - existing_count
        downloaded = 0
        img_idx = existing_count + 1

        for query in queries:
            if existing_count + downloaded >= TARGET_MIN:
                break

            print(f"   🔍 Tìm kiếm: '{query}'...")
            urls = get_bing_image_urls(query, max_urls=needed * 2)
            print(f"      -> Tìm thấy {len(urls)} link ảnh. Đang tải và xác thực...")

            for u in urls:
                if existing_count + downloaded >= TARGET_MIN:
                    break
                out_file = save_dir / f"dl_{img_idx:04d}.jpg"
                if download_and_validate(u, out_file):
                    downloaded += 1
                    img_idx += 1
                    print(f"      [+] Lưu thành công: {out_file.name} (Đã có: {existing_count + downloaded}/{TARGET_MIN})")
                time.sleep(0.2)

        total_now = len(list(save_dir.glob("*.jpg")))
        print(f"   🎉 Hoàn tất lớp {class_name}: Hiện có {total_now} ảnh sạch.")

    print("\n" + "=" * 70)
    print("✅ HOÀN TẤT BỔ SUNG TOÀN BỘ CÁC LỚP THIẾU DỮ LIỆU!")
    print("=" * 70)


if __name__ == "__main__":
    main()
