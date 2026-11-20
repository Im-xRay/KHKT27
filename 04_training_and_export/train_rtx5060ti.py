#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
train_rtx5060ti.py
YOLOv8n training cho RTX 5060 Ti 12GB VRAM
CHI CHAY TREN MAY CO GPU - KHONG CHAY TREN MAY YEU
"""

from ultralytics import YOLO
import torch
import os

def main():
    print("="*60)
    print(" YOLOv8n TRAINING - Ripe/Disease Classification")
    print("="*60)
    
    # Chon device an toan khi dang choi game
    device = 'cpu'
    print(f"Device: {device} (Chay ngam tren CPU i5-14600KF de khong anh huong FPS game)")
    print("="*60)
    
    # Load model
    model = YOLO("yolov8n.pt")
    
    # Dataset config
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_yaml = os.path.join(project_root, "02_dataset_yolo", "data_local_pc.yaml")
    if not os.path.exists(data_yaml):
        raise FileNotFoundError(f"Khong tim thay: {data_yaml}")
    
    print(f"Dataset: {data_yaml}")
    print("="*60)
    
    # Training
    results = model.train(
        data=data_yaml,
        epochs=80,
        imgsz=192,
        batch=32,
        cache='ram',
        workers=2,
        device=device,
        patience=20,
        save=True,
        project=os.path.join(project_root, "04_training_and_export", "runs"),
        name="yolov8n_agri_192",
        exist_ok=True,
        optimizer='AdamW',
        lr0=0.001,
        lrf=0.01,
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=3.0,
        cos_lr=True,
        close_mosaic=10,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=10.0,
        translate=0.1,
        scale=0.5,
        fliplr=0.5,
        flipud=0.2,
        mosaic=1.0,
        mixup=0.1,
        verbose=True,
    )
    
    print("="*60)
    print(" TRAINING COMPLETED")
    print("="*60)
    
    # Validation
    print("\nRunning validation...")
    metrics = model.val()
    print(f"mAP50    : {metrics.box.map50:.4f}")
    print(f"mAP50-95 : {metrics.box.map:.4f}")
    print(f"Precision: {metrics.box.mp:.4f}")
    print(f"Recall   : {metrics.box.mr:.4f}")
    
    # Export ONNX
    print("\nExporting ONNX...")
    try:
        onnx_path = model.export(format="onnx", imgsz=192, opset=12, simplify=True)
        print(f"ONNX saved: {onnx_path}")
    except Exception as e:
        print(f"ONNX export failed: {e}")
    
    print("\nNext: chay export_int8_tflite.py tren may GPU")
    print("="*60)

if __name__ == "__main__":
    main()
