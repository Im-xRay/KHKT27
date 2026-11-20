import os, sys, cv2, time
import numpy as np
from ultralytics import YOLO

# Paths
PROJECT_ROOT = r"D:\Pic_KHKT"
MODEL_PATH = os.path.join(PROJECT_ROOT, "04_training_and_export", "runs", "yolov8n_agri_192", "weights", "best.pt")
VAL_DIR = os.path.join(PROJECT_ROOT, "02_dataset_yolo", "images", "val")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "04_training_and_export", "visual_demo")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 15 Classes & Servo Map
CLASS_NAMES = [
    'xoai_xanh', 'xoai_chin', 'thanh_long_xanh', 'thanh_long_chin', 'sau_rieng_chin',
    'ca_chua_xanh', 'ca_chua_chin', 'benh_than_thu', 'benh_dom_rong', 'benh_nam_hong',
    'benh_suong_mai', 'oi_xanh', 'oi_chin', 'chuoi_xanh', 'chuoi_chin'
]

def get_servo_info(cls_id):
    name = CLASS_NAMES[cls_id] if cls_id < len(CLASS_NAMES) else "Unknown"
    # Unripe: 0, 2, 5, 11, 13
    if cls_id in [0, 2, 5, 11, 13]:
        return "XANH / CHUA CHIN", 45, (0, 200, 255) # Yellow/Orange
    # Disease: 7, 8, 9, 10
    elif 7 <= cls_id <= 10:
        return "BENH HAI", 135, (0, 0, 255) # Red
    # Ripe: 1, 3, 4, 6, 12, 14
    else:
        return "CHIN CHUAN", 90, (0, 255, 0) # Green

def draw_simulation(img_orig, boxes_data):
    h, w = img_orig.shape[:2]
    # Resize up for clear visualization
    display_size = 640
    img = cv2.resize(img_orig, (display_size, display_size))
    scale_x = display_size / 192.0
    scale_y = display_size / 192.0
    
    # Overlay Dashboard on bottom
    dashboard_h = 100
    canvas = np.zeros((display_size + dashboard_h, display_size, 3), dtype=np.uint8)
    canvas[:display_size, :] = img
    cv2.rectangle(canvas, (0, display_size), (display_size, display_size + dashboard_h), (30, 30, 30), -1)
    
    servo_action = "KHONG CO VAT THE"
    servo_angle = "--"
    action_color = (150, 150, 150)
    
    for box in boxes_data:
        x1, y1, x2, y2, conf, cls_id = box
        cls_id = int(cls_id)
        group_name, angle, color = get_servo_info(cls_id)
        servo_action = f"GAT SERVO -> {group_name}"
        servo_angle = f"{angle} DEG"
        action_color = color
        
        # Scale coords
        bx1, by1 = int(x1 * scale_x), int(y1 * scale_y)
        bx2, by2 = int(x2 * scale_x), int(y2 * scale_y)
        
        # Draw box
        cv2.rectangle(canvas, (bx1, by1), (bx2, by2), color, 3)
        label = f"{CLASS_NAMES[cls_id]} ({conf*100:.1f}%)"
        
        # Label background
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        cv2.rectangle(canvas, (bx1, by1 - th - 10), (bx1 + tw + 10, by1), color, -1)
        cv2.putText(canvas, label, (bx1 + 5, by1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
        break # Focus on best
        
    # Draw Dashboard text
    cv2.putText(canvas, f"[MO PHONG SERVO ESP32-S3]", (20, display_size + 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)
    cv2.putText(canvas, f"Lenh: {servo_action} ({servo_angle})", (20, display_size + 75), cv2.FONT_HERSHEY_SIMPLEX, 0.8, action_color, 2)
    
    return canvas

def run_batch_demo():
    print(f"Loading YOLO model from: {MODEL_PATH}")
    model = YOLO(MODEL_PATH)
    
    val_images = [f for f in os.listdir(VAL_DIR) if f.endswith('.jpg')][:10]
    print(f"Processing {len(val_images)} test images...")
    
    for idx, fname in enumerate(val_images):
        fpath = os.path.join(VAL_DIR, fname)
        img = cv2.imread(fpath)
        if img is None:
            continue
        
        results = model(img, imgsz=192, device='cpu', verbose=False)
        boxes_data = results[0].boxes.data.cpu().numpy()
        
        canvas = draw_simulation(img, boxes_data)
        out_path = os.path.join(OUTPUT_DIR, f"demo_result_{idx+1}.jpg")
        cv2.imwrite(out_path, canvas)
        print(f"  [OK] Saved: {out_path}")
        
    print(f"\nAll demo images saved to: {OUTPUT_DIR}")

def run_webcam():
    print("="*60)
    print(" KHOI DONG MO PHONG WEBCAM REAL-TIME")
    print(" Nhan phim 'Q' tren cua so video de thoat")
    print("="*60)
    model = YOLO(MODEL_PATH)
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Khong tim thay Webcam hoac Webcam dang ban!")
        return
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        # Crop center to square
        h, w = frame.shape[:2]
        min_dim = min(h, w)
        sy = (h - min_dim) // 2
        sx = (w - min_dim) // 2
        crop = frame[sy:sy+min_dim, sx:sx+min_dim]
        
        results = model(crop, imgsz=192, device='cpu', verbose=False)
        boxes_data = results[0].boxes.data.cpu().numpy()
        
        canvas = draw_simulation(crop, boxes_data)
        cv2.imshow("Mo Phong ESP32-S3 + Servo Simulation", canvas)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--webcam":
        run_webcam()
    else:
        run_batch_demo()
