#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
package_dataset.py
Nen dataset thanh .zip de upload len Colab hoac may GPU
"""

import os
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_ROOT / "02_dataset_yolo"
OUTPUT_ZIP = PROJECT_ROOT / "pickhkt_dataset.zip"

def zip_dataset():
    print("="*60)
    print("Packaging dataset for Colab / Remote GPU")
    print("="*60)
    
    if not DATASET_DIR.exists():
        print(f"ERROR: Dataset not found at {DATASET_DIR}")
        return
    
    print(f"\nSource: {DATASET_DIR}")
    print(f"Output: {OUTPUT_ZIP}")
    
    # Count files
    train_imgs = list((DATASET_DIR / "images" / "train").glob("*.jpg"))
    val_imgs   = list((DATASET_DIR / "images" / "val").glob("*.jpg"))
    train_lbls = list((DATASET_DIR / "labels" / "train").glob("*.txt"))
    val_lbls   = list((DATASET_DIR / "labels" / "val").glob("*.txt"))
    
    print(f"\nFiles to pack:")
    print(f"  Train images: {len(train_imgs)}")
    print(f"  Train labels: {len(train_lbls)}")
    print(f"  Val images  : {len(val_imgs)}")
    print(f"  Val labels  : {len(val_lbls)}")
    print(f"  YAMLs       : 2")
    
    total = len(train_imgs) + len(val_imgs) + len(train_lbls) + len(val_lbls) + 2
    
    print(f"\nCreating zip ({total} files)...", end=" ", flush=True)
    
    with zipfile.ZipFile(OUTPUT_ZIP, 'w', zipfile.ZIP_DEFLATED) as zf:
        # Images
        for split in ["train", "val"]:
            img_dir = DATASET_DIR / "images" / split
            lbl_dir = DATASET_DIR / "labels" / split
            
            for img in img_dir.glob("*.jpg"):
                arcname = f"02_dataset_yolo/images/{split}/{img.name}"
                zf.write(img, arcname)
            
            for lbl in lbl_dir.glob("*.txt"):
                arcname = f"02_dataset_yolo/labels/{split}/{lbl.name}"
                zf.write(lbl, arcname)
        
        # YAMLs
        for yaml in ["data_local_pc.yaml", "data_colab.yaml"]:
            yaml_path = DATASET_DIR / yaml
            if yaml_path.exists():
                zf.write(yaml_path, f"02_dataset_yolo/{yaml}")
    
    size_mb = OUTPUT_ZIP.stat().st_size / (1024 * 1024)
    print("DONE!")
    print(f"\nZip size: {size_mb:.2f} MB")
    print(f"Location: {OUTPUT_ZIP}")
    
    print("\n" + "="*60)
    print("NEXT STEPS:")
    print("  1. Upload pickhkt_dataset.zip to Google Drive")
    print("  2. Open Train_Colab_Backup.ipynb in Colab")
    print("  3. Run cells sequentially")
    print("="*60)

if __name__ == "__main__":
    zip_dataset()
