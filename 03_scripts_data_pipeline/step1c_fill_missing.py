#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Script thu thập bổ sung ảnh cho các class thiếu hoặc chưa có:
- sau_rieng_chin (hiện có 0 ảnh)
- benh_than_thu  (hiện có 0 ảnh)
- ca_chua_chin   (hiện có 7 ảnh)
- thanh_long_chin(hiện có 7 ảnh)
"""

import sys
import io
import os
import time
from pathlib import Path

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

BASE_DIR = Path(__file__).resolve().parent.parent / "01_raw_images"

JOBS = {
    "sau_rieng_chin": [
        "durian fruit ripe whole",
        "durian fruit open yellow flesh",
        "durian on tree ripe",
        "trai sau rieng chin",
        "sau rieng com vang",
        "ripe durian fruit harvest"
    ],
    "benh_than_thu": [
        "anthracnose mango fruit lesion",
        "colletotrichum fruit rot disease",
        "mango fruit anthracnose black spots",
        "fruit anthracnose fungal disease",
        "benh than thu tren trai cay"
    ],
    "ca_chua_chin": [
        "ripe red tomato fresh fruit",
        "ripe tomato on vine",
        "single red tomato fruit",
        "ca chua chin do",
        "harvested red tomatoes"
    ],
    "thanh_long_chin": [
        "ripe dragon fruit pitaya",
        "red dragon fruit harvest",
        "thanh long chin do",
        "pitahaya ripe fruit",
        "dragon fruit on vine ripe"
    ]
}

TARGET_COUNT = 35  # Tối thiểu 35 ảnh thô chất lượng cho mỗi class

def crawl_missing():
    try:
        from icrawler.builtin import BingImageCrawler
    except ImportError:
        print("❌ Chưa cài đặt thư viện icrawler! Hãy chạy: pip install icrawler")
        return

    for cls, kws in JOBS.items():
        save_dir = BASE_DIR / cls
        save_dir.mkdir(parents=True, exist_ok=True)

        existing = len([f for f in save_dir.iterdir() if f.suffix.lower() in ('.jpg', '.jpeg', '.png', '.webp')])
        print(f"\n{'='*70}")
        print(f"🚀 Thu thập dữ liệu cho class: '{cls}' (Hiện có: {existing}/{TARGET_COUNT} ảnh)")
        print(f"{'='*70}")

        for kw in kws:
            if existing >= TARGET_COUNT:
                print(f"✅ Đã đủ số lượng tối thiểu cho {cls} ({existing} ảnh).")
                break

            needed = TARGET_COUNT - existing
            print(f"🔍 Crawling Bing với từ khóa: '{kw}' (Cần thêm: {needed} ảnh)...")
            try:
                crawler = BingImageCrawler(
                    downloader_threads=4,
                    storage={'root_dir': str(save_dir)}
                )
                crawler.crawl(
                    keyword=kw,
                    max_num=needed + 5,
                    min_size=(150, 150),
                    file_idx_offset='auto'
                )
            except Exception as e:
                print(f"  ⚠️ Lỗi crawl từ khóa '{kw}': {e}")

            time.sleep(1)
            existing = len([f for f in save_dir.iterdir() if f.suffix.lower() in ('.jpg', '.jpeg', '.png', '.webp')])
            print(f"  -> Tổng ảnh hiện tại của {cls}: {existing}")

        print(f"🎉 Hoàn thành thu thập {cls}: {existing} ảnh.")

if __name__ == "__main__":
    crawl_missing()
