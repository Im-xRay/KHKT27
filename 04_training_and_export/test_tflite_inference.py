#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
test_tflite_inference.py
Test TFLite INT8 model trên PC trước khi deploy lên ESP32-S3
"""

import numpy as np
import cv2
import tensorflow as tf
from pathlib import Path
import time

# ===== CONFIG =====
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "04_training_and_export" / "best_int8.tflite"
TEST_IMAGE_DIR = PROJECT_ROOT / "02_dataset_yolo" / "images" / "val"
CLASS_NAMES = [
    'xoai_xanh', 'xoai_chin', 'thanh_long_xanh', 'thanh_long_chin', 'sau_rieng_chin',
    'ca_chua_xanh', 'ca_chua_chin', 'benh_than_thu', 'benh_dom_rong', 'benh_nam_hong',
    'benh_suong_mai', 'oi_xanh', 'oi_chin', 'chuoi_xanh', 'chuoi_chin'
]
INPUT_SIZE = 192
CONF_THRESHOLD = 0.35
IOU_THRESHOLD = 0.5
NUM_TESTS = 10


class TFLiteYOLOv8:
    def __init__(self, model_path):
        self.interpreter = tf.lite.Interpreter(model_path=str(model_path))
        self.interpreter.allocate_tensors()
        
        self.input_details = self.interpreter.get_input_details()[0]
        self.output_details = self.interpreter.get_output_details()[0]
        
        print("="*70)
        print("MODEL INFO")
        print("="*70)
        print(f"Input shape : {self.input_details['shape']}")
        print(f"Input dtype : {self.input_details['dtype']}")
        print(f"Input scale : {self.input_details['quantization'][0]}")
        print(f"Input zero  : {self.input_details['quantization'][1]}")
        print(f"Output shape: {self.output_details['shape']}")
        print(f"Output dtype: {self.output_details['dtype']}")
        print(f"Output scale: {self.output_details['quantization'][0]}")
        print(f"Output zero : {self.output_details['quantization'][1]}")
        print("="*70)
        
        self.input_scale = self.input_details['quantization'][0]
        self.input_zero = self.input_details['quantization'][1]
        self.output_scale = self.output_details['quantization'][0]
        self.output_zero = self.output_details['quantization'][1]
    
    def preprocess(self, image):
        """Resize và quantize ảnh về INT8"""
        img_resized = cv2.resize(image, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_NEAREST)
        img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
        img_float = img_rgb.astype(np.float32) / 255.0
        img_quantized = (img_float / self.input_scale + self.input_zero).astype(np.int8)
        return np.expand_dims(img_quantized, axis=0)
    
    def postprocess(self, output_tensor):
        """Giải mã output YOLOv8: [1, 84, N] hoặc [1, N, 84]"""
        # Dequantize
        output_float = (output_tensor.astype(np.float32) - self.output_zero) * self.output_scale
        output_float = np.squeeze(output_float)
        
        # Handle both [4+nc, N] and [N, 4+nc]
        stride = 4 + len(CLASS_NAMES)
        if output_float.shape[0] == stride or output_float.shape[0] < output_float.shape[1]:
            output_float = output_float.T  # -> [N, 4+nc]
        
        boxes = output_float[:, :4]  # [N, 4] (x_c, y_c, w, h)
        scores_all = output_float[:, 4:]  # [N, 80]
        
        # Get best class per detection
        class_ids = np.argmax(scores_all, axis=1)
        confidences = np.max(scores_all, axis=1)
        
        # Filter by confidence
        mask = confidences > CONF_THRESHOLD
        boxes = boxes[mask]
        confidences = confidences[mask]
        class_ids = class_ids[mask]
        
        # NMS
        indices = self.nms(boxes, confidences, IOU_THRESHOLD)
        
        detections = []
        for idx in indices:
            x_c, y_c, w, h = boxes[idx]
            x1 = int((x_c - w/2) * INPUT_SIZE)
            y1 = int((y_c - h/2) * INPUT_SIZE)
            x2 = int((x_c + w/2) * INPUT_SIZE)
            y2 = int((y_c + h/2) * INPUT_SIZE)
            
            detections.append({
                'class_id': int(class_ids[idx]),
                'class_name': CLASS_NAMES[int(class_ids[idx])] if int(class_ids[idx]) < len(CLASS_NAMES) else 'unknown',
                'confidence': float(confidences[idx]),
                'bbox': (x1, y1, x2, y2)
            })
        
        return detections
    
    def nms(self, boxes, scores, iou_thresh):
        """Non-Maximum Suppression"""
        x_c, y_c, w, h = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
        x1 = x_c - w/2
        y1 = y_c - h/2
        x2 = x_c + w/2
        y2 = y_c + h/2
        
        areas = w * h
        order = scores.argsort()[::-1]
        
        keep = []
        while order.size > 0:
            i = order[0]
            keep.append(i)
            
            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])
            
            w_inter = np.maximum(0.0, xx2 - xx1)
            h_inter = np.maximum(0.0, yy2 - yy1)
            inter = w_inter * h_inter
            
            iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)
            
            inds = np.where(iou <= iou_thresh)[0]
            order = order[inds + 1]
        
        return keep
    
    def infer(self, image):
        """Chạy inference"""
        input_data = self.preprocess(image)
        
        self.interpreter.set_tensor(self.input_details['index'], input_data)
        
        t0 = time.perf_counter()
        self.interpreter.invoke()
        latency = (time.perf_counter() - t0) * 1000
        
        output_data = self.interpreter.get_tensor(self.output_details['index'])
        
        detections = self.postprocess(output_data)
        
        return detections, latency


def draw_detections(image, detections):
    """Vẽ bounding box lên ảnh"""
    vis = image.copy()
    vis = cv2.resize(vis, (INPUT_SIZE, INPUT_SIZE))
    
    for det in detections:
        x1, y1, x2, y2 = det['bbox']
        label = f"{det['class_name']} {det['confidence']:.2f}"
        
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(vis, label, (x1, y1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    
    return vis


def main():
    print("\n" + "="*70)
    print(" TFLite INT8 Inference Test Tool")
    print("="*70 + "\n")
    
    # Check model
    if not MODEL_PATH.exists():
        print(f"ERROR: Model not found at {MODEL_PATH}")
        print("Please run export_int8_tflite.py first!")
        return
    
    # Load model
    print(f"Loading model from: {MODEL_PATH}\n")
    model = TFLiteYOLOv8(MODEL_PATH)
    
    # Get test images
    test_images = list(TEST_IMAGE_DIR.glob("*.jpg"))[:NUM_TESTS]
    
    if len(test_images) == 0:
        print(f"ERROR: No test images found in {TEST_IMAGE_DIR}")
        return
    
    print(f"\nTesting on {len(test_images)} images...\n")
    print("="*70)
    
    total_latency = 0
    results = []
    
    for i, img_path in enumerate(test_images):
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        
        detections, latency = model.infer(img)
        total_latency += latency
        
        print(f"[{i+1}/{len(test_images)}] {img_path.name}")
        print(f"  Latency: {latency:.1f} ms")
        print(f"  Detected: {len(detections)} objects")
        
        if detections:
            best = max(detections, key=lambda x: x['confidence'])
            print(f"  Best: {best['class_name']} ({best['confidence']:.3f})")
            results.append(best['class_name'])
        else:
            print(f"  Best: None")
            results.append('none')
        
        print()
        
        # Save visualization
        vis = draw_detections(img, detections)
        output_path = (PROJECT_ROOT / "04_training_and_export") / f"test_{i+1}_{img_path.stem}_result.jpg"
        cv2.imwrite(str(output_path), vis)
    
    # Summary
    print("="*70)
    print("SUMMARY")
    print("="*70)
    print(f"Total images : {len(test_images)}")
    print(f"Avg latency  : {total_latency/len(test_images):.1f} ms")
    print(f"Detections   : {sum(1 for r in results if r != 'none')}/{len(results)}")
    print(f"Output saved : {PROJECT_ROOT / '04_training_and_export'}\\test_*_result.jpg")
    print("="*70)
    
    print("\nℹ️  Expected ESP32-S3 latency: ~250-350ms (slower than PC)")
    print("ℹ️  If detections are wrong → check quantization params in model_data.h")


if __name__ == "__main__":
    main()
