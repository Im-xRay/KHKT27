"""Evaluate INT8 TFLite object detection and latency on desktop images."""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from pathlib import Path
import cv2
import numpy as np

from agrisort.config import REPO_ROOT, TaxonomyConfig, load_taxonomy


@dataclass(frozen=True)
class Detection:
    class_id: int
    class_name: str
    confidence: float
    bbox_xyxy: tuple[int, int, int, int]


def compute_nms(boxes_xywh: np.ndarray, scores: np.ndarray, iou_thresh: float) -> list[int]:
    """Greedy IoU-based Non-Maximum Suppression on normalized (xc, yc, w, h) boxes."""
    if len(scores) == 0:
        return []
    xc, yc, w, h = boxes_xywh[:, 0], boxes_xywh[:, 1], boxes_xywh[:, 2], boxes_xywh[:, 3]
    x1, y1, x2, y2 = xc - w / 2.0, yc - h / 2.0, xc + w / 2.0, yc + h / 2.0
    areas = w * h
    order = scores.argsort()[::-1]

    keep: list[int] = []
    while order.size > 0:
        idx = int(order[0])
        keep.append(idx)
        xx1 = np.maximum(x1[idx], x1[order[1:]])
        yy1 = np.maximum(y1[idx], y1[order[1:]])
        xx2 = np.minimum(x2[idx], x2[order[1:]])
        yy2 = np.minimum(y2[idx], y2[order[1:]])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        iou = inter / (areas[idx] + areas[order[1:]] - inter + 1e-6)
        order = order[np.where(iou <= iou_thresh)[0] + 1]
    return keep


class TFLiteYoloRunner:
    """Wrapper around TFLite INT8 interpreter matching ESP32-S3 preprocessing."""

    def __init__(self, model_path: Path, taxonomy: TaxonomyConfig | None = None) -> None:
        import tensorflow as tf

        self.taxonomy = taxonomy or load_taxonomy()
        self.interpreter = tf.lite.Interpreter(model_path=str(model_path))
        self.interpreter.allocate_tensors()

        in_det = self.interpreter.get_input_details()[0]
        out_det = self.interpreter.get_output_details()[0]
        self.in_index = in_det["index"]
        self.out_index = out_det["index"]
        self.in_scale, self.in_zp = in_det["quantization"]
        self.out_scale, self.out_zp = out_det["quantization"]

    def preprocess(self, image_bgr: np.ndarray) -> np.ndarray:
        size = self.taxonomy.image_size
        resized = cv2.resize(image_bgr, (size, size), interpolation=cv2.INTER_NEAREST)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        quant = np.clip(np.round(rgb / self.in_scale + self.in_zp), -128, 127).astype(np.int8)
        return np.expand_dims(quant, axis=0)

    def postprocess(
        self, raw_output: np.ndarray, conf_thresh: float = 0.35, iou_thresh: float = 0.50
    ) -> list[Detection]:
        deq = (raw_output.astype(np.float32) - self.out_zp) * self.out_scale
        arr = np.squeeze(deq)
        stride = 4 + len(self.taxonomy.classes)
        if arr.ndim == 2 and arr.shape[0] == stride:
            arr = arr.T

        boxes = arr[:, :4]
        scores_mat = arr[:, 4:]
        cls_ids = np.argmax(scores_mat, axis=1)
        confs = np.max(scores_mat, axis=1)

        mask = confs >= conf_thresh
        boxes, confs, cls_ids = boxes[mask], confs[mask], cls_ids[mask]
        keep = compute_nms(boxes, confs, iou_thresh)

        size = self.taxonomy.image_size
        results: list[Detection] = []
        for k in keep:
            xc, yc, w, h = boxes[k]
            cid = int(cls_ids[k])
            spec = self.taxonomy.by_id(cid)
            results.append(
                Detection(
                    class_id=cid,
                    class_name=spec.name if spec else f"class_{cid}",
                    confidence=float(confs[k]),
                    bbox_xyxy=(
                        int((xc - w / 2.0) * size),
                        int((yc - h / 2.0) * size),
                        int((xc + w / 2.0) * size),
                        int((yc + h / 2.0) * size),
                    ),
                )
            )
        return results

    def predict(
        self, image_bgr: np.ndarray, conf_thresh: float = 0.35, iou_thresh: float = 0.50
    ) -> tuple[list[Detection], float]:
        inp = self.preprocess(image_bgr)
        self.interpreter.set_tensor(self.in_index, inp)
        t0 = time.perf_counter()
        self.interpreter.invoke()
        latency_ms = (time.perf_counter() - t0) * 1000.0
        out = self.interpreter.get_tensor(self.out_index)
        return self.postprocess(out, conf_thresh=conf_thresh, iou_thresh=iou_thresh), latency_ms


def evaluate_folder(
    model_path: Path,
    images_dir: Path,
    out_dir: Path,
    limit: int = 10,
    conf_thresh: float = 0.35,
) -> None:
    taxonomy = load_taxonomy()
    runner = TFLiteYoloRunner(model_path, taxonomy)
    out_dir.mkdir(parents=True, exist_ok=True)

    images = sorted(images_dir.glob("*.jpg"))[:limit]
    if not images:
        raise FileNotFoundError(f"No .jpg images found in {images_dir}")

    latencies: list[float] = []
    detected = 0
    for idx, img_path in enumerate(images, start=1):
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        dets, ms = runner.predict(img, conf_thresh=conf_thresh)
        latencies.append(ms)
        if dets:
            detected += 1
        top = f"{dets[0].class_name} ({dets[0].confidence:.2f})" if dets else "none"
        print(f"[{idx:02d}/{len(images):02d}] {img_path.name} -> {ms:.1f} ms | top={top}")

        canvas = cv2.resize(img, (taxonomy.image_size, taxonomy.image_size))
        for d in dets:
            x1, y1, x2, y2 = d.bbox_xyxy
            spec = taxonomy.by_id(d.class_id)
            color = spec.color_bgr if spec else (0, 255, 0)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
            cv2.putText(canvas, f"{d.class_name} {d.confidence:.2f}", (x1, max(12, y1 - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
        cv2.imwrite(str(out_dir / f"tflite_{idx:02d}_{img_path.stem}.jpg"), canvas)

    avg_ms = sum(latencies) / len(latencies) if latencies else 0.0
    print(f"Summary: {detected}/{len(latencies)} images with detections | avg PC latency: {avg_ms:.1f} ms")


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark INT8 TFLite model on sample images.")
    parser.add_argument("--model", type=Path, default=REPO_ROOT / "models" / "yolov8n_agri_192_int8.tflite")
    parser.add_argument("--images", type=Path, default=REPO_ROOT / "data" / "sample_yolo" / "images" / "val")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "outputs" / "tflite_eval")
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--conf", type=float, default=0.35)
    args = parser.parse_args()

    evaluate_folder(args.model, args.images, args.out, limit=args.limit, conf_thresh=args.conf)


if __name__ == "__main__":
    main()
