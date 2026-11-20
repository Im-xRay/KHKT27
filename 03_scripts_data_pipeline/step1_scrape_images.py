#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
step1_scrape_images.py
Tự động tải ảnh nông sản và bệnh hại từ Internet
Lưu vào F:\pickhkt\01_raw_images\<class_name>\
"""

import os
import sys
import time
from icrawler.builtin import BingImageCrawler, GoogleImageCrawler

# Đường dẫn lưu ảnh thô
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE_DIR = os.path.join(PROJECT_ROOT, "01_raw_images")
os.makedirs(BASE_DIR, exist_ok=True)

# Định nghĩa 15 class (ID 0-14): Trái cây + Bệnh hại
CLASSES = {
    0: {
        "name": "xoai_xanh",
        "keywords": ["green mango fruit", "xoài xanh", "raw mango", "unripe mango"],
        "count": 70
    },
    1: {
        "name": "xoai_chin",
        "keywords": ["ripe mango yellow", "xoài chín", "yellow mango fruit", "mature mango"],
        "count": 70
    },
    2: {
        "name": "thanh_long_xanh",
        "keywords": ["dragon fruit unripe", "thanh long xanh", "green dragon fruit", "pitaya green"],
        "count": 65
    },
    3: {
        "name": "thanh_long_chin",
        "keywords": ["ripe dragon fruit red", "thanh long chin", "red dragon fruit", "pitaya ripe"],
        "count": 70
    },
    4: {
        "name": "sau_rieng_chin",
        "keywords": ["durian ripe open", "sầu riêng chín", "durian fruit yellow", "mature durian"],
        "count": 60
    },
    5: {
        "name": "ca_chua_xanh",
        "keywords": ["green tomato", "cà chua xanh", "unripe tomato", "green tomatoes"],
        "count": 65
    },
    6: {
        "name": "ca_chua_chin",
        "keywords": ["ripe red tomato", "cà chua chín đỏ", "red tomatoes", "fresh tomato"],
        "count": 70
    },
    7: {
        "name": "benh_than_thư",
        "keywords": ["anthracnose fruit disease", "bệnh thán thư trái cây", "fruit anthracnose lesion", "colletotrichum disease"],
        "count": 60
    },
    8: {
        "name": "benh_dom_rong",
        "keywords": ["algal leaf spot disease", "bệnh đốm rong lá", "cephaleuros virescens", "algae leaf disease"],
        "count": 55
    },
    9: {
        "name": "benh_nam_hong",
        "keywords": ["pink disease plant", "bệnh nấm hồng cây", "corticium salmonicolor", "pink fungus tree"],
        "count": 55
    },
    10: {
        "name": "benh_suong_mai",
        "keywords": ["powdery mildew plant", "bệnh sương mai lá", "white mildew leaves", "powdery mildew disease"],
        "count": 60
    },
    11: {
        "name": "oi_xanh",
        "keywords": ["guava green unripe", "ổi xanh", "green guava fruit", "unripe guava"],
        "count": 65
    },
    12: {
        "name": "oi_chin",
        "keywords": ["ripe guava yellow", "ổi chín", "yellow guava fruit", "mature guava"],
        "count": 65
    },
    13: {
        "name": "chuoi_xanh",
        "keywords": ["green banana unripe", "chuối xanh", "unripe banana bunch", "green bananas"],
        "count": 65
    },
    14: {
        "name": "chuoi_chin",
        "keywords": ["ripe yellow banana", "chuối chín vàng", "yellow bananas", "ripe banana bunch"],
        "count": 70
    }
}

def crawl_images_bing(class_id, class_info):
    """Tải ảnh bằng Bing Image Crawler"""
    class_name = class_info["name"]
    keywords = class_info["keywords"]
    target_count = class_info["count"]
    
    save_dir = os.path.join(BASE_DIR, class_name)
    os.makedirs(save_dir, exist_ok=True)
    
    print(f"\n{'='*60}")
    print(f"[CLASS {class_id}] Đang tải: {class_name}")
    print(f"Thư mục: {save_dir}")
    print(f"{'='*60}")
    
    downloaded = 0
    for keyword in keywords:
        if downloaded >= target_count:
            break
        
        images_needed = target_count - downloaded
        print(f"\n  🔍 Từ khóa: '{keyword}' (cần {images_needed} ảnh)")
        
        try:
            crawler = BingImageCrawler(
                downloader_threads=2,
                storage={'root_dir': save_dir}
            )
            
            crawler.crawl(
                keyword=keyword,
                max_num=images_needed,
                min_size=(120, 120),
                max_size=None
            )
            
            # Đếm số ảnh hiện có
            current_files = len([f for f in os.listdir(save_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
            new_downloads = current_files - downloaded
            downloaded = current_files
            
            print(f"  ✅ Tải được {new_downloads} ảnh | Tổng: {downloaded}/{target_count}")
            
            time.sleep(2)  # Tránh bị chặn
            
        except Exception as e:
            print(f"  ⚠️ Lỗi với từ khóa '{keyword}': {e}")
            continue
    
    print(f"\n✔️ Hoàn thành class {class_id} '{class_name}': {downloaded} ảnh\n")
    return downloaded

def main():
    """Chạy crawler cho tất cả 15 class"""
    print("\n" + "="*60)
    print(" 🚀 BẮT ĐẦU TẢI ẢNH NÔNG SẢN - DỰ ÁN KHKT")
    print("="*60 + "\n")
    
    total_downloaded = 0
    results = {}
    
    for class_id in sorted(CLASSES.keys()):
        class_info = CLASSES[class_id]
        try:
            count = crawl_images_bing(class_id, class_info)
            results[class_info["name"]] = count
            total_downloaded += count
        except Exception as e:
            print(f"❌ LỖI NGHIÊM TRỌNG ở class {class_id}: {e}")
            results[class_info["name"]] = 0
    
    # Báo cáo tổng kết
    print("\n" + "="*60)
    print(" 📊 TỔNG KẾT TẢI ẢNH")
    print("="*60)
    for idx, (class_name, count) in enumerate(results.items()):
        print(f"  [{idx:2d}] {class_name:25s} : {count:3d} ảnh")
    print("-"*60)
    print(f"  TỔNG CỘNG: {total_downloaded} ảnh")
    print("="*60 + "\n")
    
    return 0

if __name__ == "__main__":
    sys.exit(main())
