#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
visualize_dataset.py
Tao grid hinh anh tong hop dataset + bieu do phan bo lop
Chay tren may yeu (chi can cv2, matplotlib)
"""

import sys, io, os, random
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
from collections import Counter

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_ROOT / "02_dataset_yolo"
OUTPUT_DIR = PROJECT_ROOT / "04_training_and_export" / "visualizations"
OUTPUT_DIR.mkdir(exist_ok=True, parents=True)

CLASS_NAMES = [
    'xoai_xanh', 'xoai_chin', 'thanh_long_xanh', 'thanh_long_chin', 'sau_rieng_chin',
    'ca_chua_xanh', 'ca_chua_chin', 'benh_than_thu', 'benh_dom_rong', 'benh_nam_hong',
    'benh_suong_mai', 'oi_xanh', 'oi_chin', 'chuoi_xanh', 'chuoi_chin'
]

# Color per class (BGR)
COLORS = [
    (0,255,0), (0,255,255), (0,165,255), (0,0,255), (255,0,255),
    (255,255,0), (255,0,0), (0,128,128), (128,0,128), (128,128,0),
    (0,128,255), (255,128,0), (128,0,0), (0,64,128), (64,128,0)
]

def draw_yolo_box(img, label_line, color, thickness=2):
    """Ve bounding box tu YOLO label"""
    parts = label_line.strip().split()
    if len(parts) < 5:
        return img
    
    cls_id = int(parts[0])
    xc, yc, w, h = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
    
    h_img, w_img = img.shape[:2]
    
    x1 = int((xc - w/2) * w_img)
    y1 = int((yc - h/2) * h_img)
    x2 = int((xc + w/2) * w_img)
    y2 = int((yc + h/2) * h_img)
    
    cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)
    
    label = CLASS_NAMES[cls_id] if cls_id < len(CLASS_NAMES) else str(cls_id)
    cv2.putText(img, label, (x1, max(y1-3, 10)), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1)
    
    return img

def create_class_grid():
    """Tao grid hinh anh moi class (2 anh/class)"""
    print("[1/3] Creating class grid...")
    
    train_img_dir = DATASET_DIR / "images" / "train"
    train_lbl_dir = DATASET_DIR / "labels" / "train"
    
    # Nhom anh theo class
    class_samples = {i: [] for i in range(15)}
    
    for lbl_file in train_lbl_dir.glob("*.txt"):
        with open(lbl_file, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    cls_id = int(parts[0])
                    img_file = train_img_dir / f"{lbl_file.stem}.jpg"
                    if img_file.exists() and len(class_samples[cls_id]) < 2:
                        class_samples[cls_id].append((img_file, lbl_file, line))
    
    # Tao grid 15 class x 2 anh = 5 cot x 6 hang
    cols = 5
    rows = 6
    cell_size = 96
    gap = 4
    grid_w = cols * (cell_size + gap) + gap
    grid_h = rows * (cell_size + gap) + gap
    
    grid = np.full((grid_h, grid_w, 3), 240, dtype=np.uint8)
    
    for cls_id in range(15):
        samples = class_samples[cls_id]
        row = cls_id // cols
        col = cls_id % cols
        
        for s_idx in range(min(2, len(samples))):
            img_path, lbl_path, lbl_line = samples[s_idx]
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            
            img = draw_yolo_box(img, lbl_line, COLORS[cls_id])
            img = cv2.resize(img, (cell_size, cell_size))
            
            y_off = gap + row * (cell_size + gap)
            x_off = gap + col * (cell_size + gap) + s_idx * 0
            
            grid[y_off:y_off+cell_size, x_off:x_off+cell_size] = img
            
            # Ve ten class
            cv2.putText(grid, f"{cls_id}:{CLASS_NAMES[cls_id][:12]}", 
                        (x_off+2, y_off+12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.3, (0,0,0), 1)
        
        if len(samples) == 0:
            # Ve placeholder
            y_off = gap + row * (cell_size + gap)
            x_off = gap + col * (cell_size + gap)
            cv2.rectangle(grid, (x_off, y_off), 
                          (x_off+cell_size, y_off+cell_size), (200,200,200), 1)
            cv2.putText(grid, "NO DATA", (x_off+10, y_off+cell_size//2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, (100,100,100), 1)
    
    out_path = OUTPUT_DIR / "class_grid.jpg"
    cv2.imwrite(str(out_path), grid)
    print(f"  Saved: {out_path}")

def create_distribution_chart():
    """Bieu do phan bo so luong sample tung class"""
    print("[2/3] Creating distribution chart...")
    
    train_cnt = Counter()
    val_cnt = Counter()
    
    for split_name, counter, sub in [("train", train_cnt, "train"), ("val", val_cnt, "val")]:
        lbl_dir = DATASET_DIR / "labels" / sub
        for lbl_file in lbl_dir.glob("*.txt"):
            with open(lbl_file, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        counter[int(parts[0])] += 1
    
    classes = list(range(15))
    names = [CLASS_NAMES[i][:12] for i in classes]
    train_vals = [train_cnt.get(i, 0) for i in classes]
    val_vals = [val_cnt.get(i, 0) for i in classes]
    
    fig, ax = plt.subplots(figsize=(14, 6))
    
    x = np.arange(len(classes))
    width = 0.35
    
    bars1 = ax.bar(x - width/2, train_vals, width, label='Train', color='#4a90d9', edgecolor='white')
    bars2 = ax.bar(x + width/2, val_vals, width, label='Val', color='#f5a623', edgecolor='white')
    
    ax.set_xlabel('Class', fontsize=11)
    ax.set_ylabel('So luong mau', fontsize=11)
    ax.set_title('Phan bo mau theo Class (Train vs Val)', fontsize=13, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=45, ha='right', fontsize=8)
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    
    # Ghi so len bar
    for bar in bars1:
        h = bar.get_height()
        if h > 0:
            ax.annotate(f'{int(h)}', xy=(bar.get_x() + bar.get_width()/2, h),
                       textcoords="offset points", xytext=(0,3),
                       fontsize=7, ha='center')
    for bar in bars2:
        h = bar.get_height()
        if h > 0:
            ax.annotate(f'{int(h)}', xy=(bar.get_x() + bar.get_width()/2, h),
                       textcoords="offset points", xytext=(0,3),
                       fontsize=7, ha='center')
    
    plt.tight_layout()
    out_path = OUTPUT_DIR / "distribution_chart.png"
    plt.savefig(str(out_path), dpi=150)
    plt.close()
    print(f"  Saved: {out_path}")

def create_augmentation_preview():
    """Hien thi 4 bien the augmentation cua 1 anh mau"""
    print("[3/3] Creating augmentation preview...")
    
    train_img_dir = DATASET_DIR / "images" / "train"
    train_lbl_dir = DATASET_DIR / "labels" / "train"
    
    # Tim 4 anh tu class 0 (xoai_xanh)
    sample_images = []
    for lbl_file in sorted(train_lbl_dir.glob("*.txt")):
        with open(lbl_file, 'r') as f:
            line = f.readline()
            parts = line.strip().split()
            if len(parts) >= 5 and int(parts[0]) == 0:
                img_file = train_img_dir / f"{lbl_file.stem}.jpg"
                if img_file.exists():
                    sample_images.append((img_file, lbl_file))
                    if len(sample_images) >= 4:
                        break
    
    if len(sample_images) < 4:
        print("  Not enough samples for preview")
        return
    
    cell_size = 160
    gap = 8
    grid_w = 4 * (cell_size + gap) + gap
    grid_h = cell_size + gap * 2
    
    grid = np.full((grid_h, grid_w, 3), 240, dtype=np.uint8)
    
    titles = ["Original", "Flip-H", "Bright +20%", "Dark -15% + Flip-V"]
    
    for idx, (img_path, lbl_path) in enumerate(sample_images[:4]):
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        
        with open(lbl_path, 'r') as f:
            line = f.readline()
        img = draw_yolo_box(img, line, COLORS[0], 1)
        img = cv2.resize(img, (cell_size, cell_size))
        
        x_off = gap + idx * (cell_size + gap)
        y_off = gap
        grid[y_off:y_off+cell_size, x_off:x_off+cell_size] = img
        
        cv2.putText(grid, titles[idx], (x_off+5, y_off+14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0,0,0), 1)
    
    out_path = OUTPUT_DIR / "augmentation_preview.jpg"
    cv2.imwrite(str(out_path), grid)
    print(f"  Saved: {out_path}")

def main():
    print("="*60)
    print(" Dataset Visualization Tool")
    print("="*60)
    
    if not DATASET_DIR.exists():
        print(f"ERROR: Dataset not found at {DATASET_DIR}")
        return
    
    create_class_grid()
    create_distribution_chart()
    create_augmentation_preview()
    
    print(f"\n{'='*60}")
    print(" DONE! Output files:")
    print(f"{'='*60}")
    for f in sorted(OUTPUT_DIR.glob("*")):
        size_kb = f.stat().st_size / 1024
        print(f"  {f.name:30s} {size_kb:8.1f} KB")
    print(f"\nLocation: {OUTPUT_DIR}")
    print("="*60)

if __name__ == "__main__":
    main()
