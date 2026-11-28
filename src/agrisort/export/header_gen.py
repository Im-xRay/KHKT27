"""Generate an aligned C++ header (model_data.h) from an INT8 TFLite flatbuffer."""

from __future__ import annotations

import argparse
import datetime as dt
from pathlib import Path

from agrisort.config import REPO_ROOT, load_taxonomy


def inspect_tflite_quant(tflite_path: Path) -> tuple[float, int, float, int]:
    """Read input/output quantization scale and zero-point from a TFLite model."""
    import tensorflow as tf

    interpreter = tf.lite.Interpreter(model_path=str(tflite_path))
    interpreter.allocate_tensors()

    def extract(detail: dict) -> tuple[float, int]:
        qp = detail.get("quantization_parameters", {})
        scales = qp.get("scales", [])
        zps = qp.get("zero_points", [])
        if len(scales) > 0 and len(zps) > 0:
            return float(scales[0]), int(zps[0])
        scale, zp = detail.get("quantization", (0.0, 0))
        return float(scale), int(zp)

    in_scale, in_zp = extract(interpreter.get_input_details()[0])
    out_scale, out_zp = extract(interpreter.get_output_details()[0])
    return in_scale, in_zp, out_scale, out_zp


def write_cpp_header(
    tflite_path: Path,
    header_path: Path,
    quant_params: tuple[float, int, float, int] | None = None,
) -> Path:
    """Serialize a .tflite flatbuffer into a 16-byte-aligned C++ header."""
    taxonomy = load_taxonomy()
    raw = tflite_path.read_bytes()
    in_scale, in_zp, out_scale, out_zp = quant_params or inspect_tflite_quant(tflite_path)

    header_path.parent.mkdir(parents=True, exist_ok=True)
    timestamp = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines = [
        f"// Auto-generated from {tflite_path.name} on {timestamp}",
        "// Target: ESP32-S3 (TFLite Micro, 8MB OPI PSRAM)",
        f"// Size: {len(raw)} bytes ({len(raw) / 1024:.2f} KB)",
        "",
        "#ifndef agrisort_MODEL_DATA_H",
        "#define agrisort_MODEL_DATA_H",
        "",
        "#include <cstdint>",
        "",
        f"constexpr float kInputScale  = {in_scale:.16f}f;",
        f"constexpr int   kInputZero   = {in_zp};",
        f"constexpr float kOutputScale = {out_scale:.16f}f;",
        f"constexpr int   kOutputZero  = {out_zp};",
        "",
        f"constexpr int kModelInputW   = {taxonomy.image_size};",
        f"constexpr int kModelInputH   = {taxonomy.image_size};",
        "constexpr int kModelInputC   = 3;",
        f"constexpr int kNumClasses    = {len(taxonomy.classes)};",
        "",
        f"constexpr unsigned int kModelDataLen = {len(raw)};",
        "",
        "alignas(16) const unsigned char kModelData[] = {",
    ]

    for offset in range(0, len(raw), 16):
        chunk = ", ".join(f"0x{b:02x}" for b in raw[offset : offset + 16])
        lines.append(f"  {chunk},")

    lines.extend(["};", "", "#endif  // agrisort_MODEL_DATA_H", ""])
    header_path.write_text("\n".join(lines), encoding="utf-8")
    return header_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert an INT8 .tflite model to firmware/include/model_data.h.")
    parser.add_argument(
        "--tflite",
        type=Path,
        default=REPO_ROOT / "models" / "yolov8n_agri_192_int8.tflite",
        help="Input INT8 TFLite file",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "firmware" / "include" / "model_data.h",
        help="Output C++ header path",
    )
    args = parser.parse_args()

    out = write_cpp_header(args.tflite, args.out)
    print(f"Generated {out}")


if __name__ == "__main__":
    main()
