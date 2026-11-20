#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
export_int8_tflite.py
Luong tu hoa YOLOv8 thanh TFLite INT8 va xuat C-Array
CHI CHAY TREN MAY CO GPU - KHONG CHAY TREN MAY YEU
"""

import os, sys
import numpy as np
from ultralytics import YOLO
import tensorflow as tf

# Paths
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BEST_PT = os.path.join(PROJECT_ROOT, "04_training_and_export", "runs", "yolov8n_agri_192", "weights", "best.pt")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "04_training_and_export")
HEADER_OUTPUT = os.path.join(PROJECT_ROOT, "05_esp32s3_firmware", "include", "model_data.h")

# Dataset representative
VAL_IMAGES_DIR = os.path.join(PROJECT_ROOT, "02_dataset_yolo", "images", "val")

def representative_dataset():
    """Tao representative dataset cho INT8 quantization"""
    import cv2
    from glob import glob
    
    imgs = glob(os.path.join(VAL_IMAGES_DIR, "*.jpg"))[:100]
    
    for img_path in imgs:
        img = cv2.imread(img_path)
        if img is None:
            continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (192, 192), interpolation=cv2.INTER_LINEAR)
        img = img.astype(np.float32) / 255.0
        img = np.expand_dims(img, axis=0)
        yield [img]

def main():
    print("="*70)
    print(" EXPORT YOLO -> TFLite INT8 + Generate C-Array")
    print("="*70)
    
    if not os.path.exists(BEST_PT):
        print(f"ERROR: Khong tim thay {BEST_PT}")
        print("       Chay train_rtx5060ti.py truoc!")
        sys.exit(1)
    
    print(f"Loading model: {BEST_PT}")
    model = YOLO(BEST_PT)
    
    # Export TFLite INT8
    print("\nExporting to TFLite INT8...")
    print("(Using representative dataset from val images)")
    
    # ultralytics YOLO export
    try:
        tflite_path = model.export(
            format="tflite",
            imgsz=192,
            int8=True,
            device='cpu',
            data=os.path.join(PROJECT_ROOT, "02_dataset_yolo", "data_local_pc.yaml"),
        )
        print(f"\nTFLite INT8 saved: {tflite_path}")
    except Exception as e:
        print(f"ERROR export: {e}")
        sys.exit(1)
    
    # Load and inspect TFLite
    print("\n" + "="*70)
    print(" TFLite Model Details")
    print("="*70)
    
    interpreter = tf.lite.Interpreter(model_path=str(tflite_path))
    interpreter.allocate_tensors()
    
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    
    print("\nINPUT TENSOR:")
    for inp in input_details:
        print(f"  Name  : {inp['name']}")
        print(f"  Shape : {inp['shape']}")
        print(f"  Dtype : {inp['dtype']}")
        if 'quantization' in inp and inp['quantization'][0] != 0.0:
            scale, zero = inp['quantization']
            print(f"  Scale : {scale}")
            print(f"  Zero  : {zero}")
        print()
    
    print("OUTPUT TENSOR:")
    for out in output_details:
        print(f"  Name  : {out['name']}")
        print(f"  Shape : {out['shape']}")
        print(f"  Dtype : {out['dtype']}")
        if 'quantization' in out and out['quantization'][0] != 0.0:
            scale, zero = out['quantization']
            print(f"  Scale : {scale}")
            print(f"  Zero  : {zero}")
        print()
    
    # Extract quantization parameters
    def get_quant(tensor):
        if 'quantization_parameters' in tensor and len(tensor['quantization_parameters']['scales']) > 0:
            return float(tensor['quantization_parameters']['scales'][0]), int(tensor['quantization_parameters']['zero_points'][0])
        elif 'quantization' in tensor and tensor['quantization'][0] != 0.0:
            return float(tensor['quantization'][0]), int(tensor['quantization'][1])
        return 0.0, 0

    inp_scale, inp_zero = get_quant(input_details[0])
    out_scale, out_zero = get_quant(output_details[0])

    # Generate C-Array
    print("="*70)
    print(" Generating C-Array Header")
    print(f" INPUT_SCALE : {inp_scale} | INPUT_ZERO : {inp_zero}")
    print(f" OUTPUT_SCALE: {out_scale} | OUTPUT_ZERO: {out_zero}")
    print("="*70)
    
    with open(tflite_path, 'rb') as f:
        model_data = f.read()
    
    model_size = len(model_data)
    print(f"Model size: {model_size} bytes ({model_size/1024:.2f} KB)")
    
    os.makedirs(os.path.dirname(HEADER_OUTPUT), exist_ok=True)
    
    with open(HEADER_OUTPUT, 'w', encoding='utf-8') as hf:
        hf.write(f"""// Auto-generated from {os.path.basename(tflite_path)}
// Model size: {model_size} bytes
// Date: {__import__('datetime').datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

#ifndef MODEL_DATA_H
#define MODEL_DATA_H

#include <cstdint>

// Quantization Constants
const float INPUT_SCALE  = {inp_scale:.16f}f;
const int   INPUT_ZERO   = {inp_zero};
const float OUTPUT_SCALE = {out_scale:.16f}f;
const int   OUTPUT_ZERO  = {out_zero};

// Input/Output dimensions
const int INPUT_HEIGHT   = 192;
const int INPUT_WIDTH    = 192;
const int INPUT_CHANNELS = 3;
const int NUM_CLASSES    = 15;

// Total model size in bytes
const unsigned int g_yolo_model_len = {model_size};

// Model data array (aligned 16 bytes for ESP32-S3 SIMD instructions)
alignas(16) const unsigned char g_yolo_model_data[] = {{
""")
        
        # Write hex data
        for i in range(0, len(model_data), 16):
            chunk = model_data[i:i+16]
            hex_str = ', '.join(f'0x{b:02x}' for b in chunk)
            hf.write(f"  {hex_str},\n")
        
        hf.write("""};

#endif // MODEL_DATA_H
""")
    
    print(f"C-Array header saved: {HEADER_OUTPUT}")
    print("\n" + "="*70)
    print(" DONE! Next steps:")
    print("   1. Update quantization params in model_data.h from print above")
    print("   2. Build ESP32-S3 firmware (PlatformIO)")
    print("="*70)

if __name__ == "__main__":
    main()
