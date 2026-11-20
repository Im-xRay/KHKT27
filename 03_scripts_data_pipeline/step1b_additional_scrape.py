#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
step1b_補充_additional_scrape.py
Bổ sung ảnh cho các class bị thiếu
"""

import os
import sys
import time
from icrawler.builtin import GoogleImageCrawler

BASE_DIR = r"F:\pickhkt\01_raw_images"

# Class cần bổ sung
補充_CLASSES = {
    "sau_rieng_chin": {
        "keywords": ["durian fruit open yellow flesh", "durian ripe inside", "mature durian flesh", "sầu riêng ruột vàng chín"],
        "count": 60
    },
    "benh_than_thư": {
        "keywords": ["fruit anthracnose mango", "colletotrichum disease fruit", "anthracnose disease fruit lesion", "mango black spot disease"],
        "count": 55
    },
    "benh_dom_rong": {
        "keywords": ["algae leaf spot plant", "cephaleuros leaf disease", "algal spot plant leaf", "red rust algae plant"],
        "count": 55
    },
    "thanh_long_chin": {
        "keywords": ["red dragon fruit half", "dragon fruit red flesh", "pitaya red inside", "dragon fruit cut open"],
        "count": 50
    },
    "ca_chua_chin": {
        "keywords": ["fresh red tomato single", "ripe tomato isolated", "red tomato white background", "tomato ripe single"],
        "count": 55
    }
}

def crawl_google(class_name, class_info):
    """Dùng Google crawler"""
    keywords = class_info["keywords"]
    target = class_info["count"]
    
    save_dir = os.path.join(BASE_DIR, class_name)
    os.makedirs(save_dir, exist_ok=True)
    
    existing_count = len([f for f in os.listdir(save_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
    
    print(f"\n{'='*60}")
    print(f"Bổ sung: {class_name} (hiện có {existing_count} ảnh)")
    print(f"{'='*60}")
    
    for keyword in keywords:
        if existing_count >= target:
            break
        
        needed = target - existing_count
        print(f"\n  Từ khóa: '{keyword}' (cần {needed} ảnh)")
        
        try:
            crawler = GoogleImageCrawler(
                downloader_threads=2,
                storage={'root_dir': save_dir}
            )
            
            crawler.crawl(
                keyword=keyword,
                max_num=needed,
                min_size=(100, 100)
            )
            
            current = len([f for f in os.listdir(save_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
            new = current - existing_count
            existing_count = current
            
            print(f"  Tải được {new} ảnh | Tổng: {existing_count}/{target}")
            time.sleep(3)
            
        except Exception as e:
            print(f"  Lỗi: {e}")
            continue
    
    print(f"\nHoàn thành '{class_name}': {existing_count} ảnh\n")
    return existing_count

def main():
    print("\n" + "="*60)
    print(" Bổ sung ảnh cho các class thiếu")
    print("="*60 + "\n")
    
    for class_name, class_info in 補充_CLASSES.items():
        try:
            crawl_google(class_name, class_info)
        except Exception as e:
            print(f"Lỗi class {class_name}: {e}")
    
    return 0

if __name__ == "__main__":
    sys.exit(main())
