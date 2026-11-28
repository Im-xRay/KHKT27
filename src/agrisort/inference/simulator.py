"""Visual sorting simulator showing predicted class and servo chute angle."""

from __future__ import annotations

import argparse
from pathlib import Path
import cv2
import numpy as np

from agrisort.config import REPO_ROOT, TaxonomyConfig, load_taxonomy


def render_hud(
    frame_bgr: np.ndarray,
    boxes_xyxy_conf_cls: np.ndarray,
    taxonomy: TaxonomyConfig,
    display_size: int = 640,
) -> np.ndarray:
    """Overlay detection bounding box and servo chute status panel."""
    src_size = float(taxonomy.image_size)
    view = cv2.resize(frame_bgr, (display_size, display_size))
    sx = display_size / src_size
    sy = display_size / src_size

    panel_h = 96
    canvas = np.zeros((display_size + panel_h, display_size, 3), dtype=np.uint8)
    canvas[:display_size] = view
    canvas[display_size:] = (28, 30, 34)

    status_text = "IDLE - NO OBJECT"
    angle_text = "--"
    accent = (160, 160, 160)

    if len(boxes_xyxy_conf_cls) > 0:
        x1, y1, x2, y2, conf, cid_f = boxes_xyxy_conf_cls[0]
        cid = int(cid_f)
        spec = taxonomy.by_id(cid)
        if spec:
            accent = spec.color_bgr
            status_text = f"CHUTE: {spec.bin.upper()} ({spec.name})"
            angle_text = f"{spec.servo_angle} deg"
            label = f"{spec.name} {conf * 100:.1f}%"
        else:
            label = f"class_{cid} {conf * 100:.1f}%"

        bx1, by1, bx2, by2 = int(x1 * sx), int(y1 * sy), int(x2 * sx), int(y2 * sy)
        cv2.rectangle(canvas, (bx1, by1), (bx2, by2), accent, 3)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
        cv2.rectangle(canvas, (bx1, max(0, by1 - th - 10)), (bx1 + tw + 10, by1), accent, -1)
        cv2.putText(canvas, label, (bx1 + 5, max(th + 2, by1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (15, 15, 15), 2)

    cv2.putText(canvas, "agrisort-S3 SORTER SIMULATOR", (20, display_size + 32), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (210, 210, 210), 2)
    cv2.putText(canvas, f"{status_text}  |  SERVO: {angle_text}", (20, display_size + 70), cv2.FONT_HERSHEY_SIMPLEX, 0.72, accent, 2)
    return canvas


def run_batch(weights: Path, images_dir: Path, out_dir: Path, limit: int = 10) -> None:
    from ultralytics import YOLO

    taxonomy = load_taxonomy()
    model = YOLO(str(weights))
    out_dir.mkdir(parents=True, exist_ok=True)

    for idx, path in enumerate(sorted(images_dir.glob("*.jpg"))[:limit], start=1):
        img = cv2.imread(str(path))
        if img is None:
            continue
        res = model(img, imgsz=taxonomy.image_size, device="cpu", verbose=False)
        boxes = res[0].boxes.data.cpu().numpy()
        hud = render_hud(img, boxes, taxonomy)
        out_path = out_dir / f"sim_{idx:02d}_{path.stem}.jpg"
        cv2.imwrite(str(out_path), hud)
        print(f"Saved {out_path}")


def run_webcam(weights: Path, camera_index: int = 0) -> None:
    from ultralytics import YOLO

    taxonomy = load_taxonomy()
    model = YOLO(str(weights))
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open webcam index {camera_index}")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            h, w = frame.shape[:2]
            side = min(h, w)
            crop = frame[(h - side) // 2 : (h + side) // 2, (w - side) // 2 : (w + side) // 2]
            resized = cv2.resize(crop, (taxonomy.image_size, taxonomy.image_size))
            res = model(resized, imgsz=taxonomy.image_size, device="cpu", verbose=False)
            hud = render_hud(resized, res[0].boxes.data.cpu().numpy(), taxonomy)
            cv2.imshow("agrisort-S3 Simulator (press Q to quit)", hud)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run visual sorting simulator (batch or webcam).")
    parser.add_argument("--weights", type=Path, default=REPO_ROOT / "models" / "yolov8n_agri_192.pt")
    parser.add_argument("--images", type=Path, default=REPO_ROOT / "data" / "sample_yolo" / "images" / "val")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "outputs" / "sim")
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--webcam", action="store_true", help="Stream live webcam frames")
    parser.add_argument("--cam-index", type=int, default=0, help="OpenCV webcam index")
    args = parser.parse_args()

    if args.webcam:
        run_webcam(args.weights, camera_index=args.cam_index)
    else:
        run_batch(args.weights, args.images, args.out, limit=args.limit)


if __name__ == "__main__":
    main()
