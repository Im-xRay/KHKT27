"""Validate, normalize to RGB JPEG, and deduplicate raw images."""

from __future__ import annotations

import argparse
from pathlib import Path
from PIL import Image

from agrisort.config import REPO_ROOT

try:
    import imagehash
except ImportError:  # pragma: no cover
    imagehash = None


def perceptual_hash(img: Image.Image) -> str:
    """Compute a compact perceptual hash (uses imagehash if available, else 8x8 aHash)."""
    if imagehash is not None:
        return str(imagehash.average_hash(img))
    thumb = img.convert("L").resize((8, 8), Image.Resampling.LANCZOS)
    pixels = list(thumb.getdata())
    mean_val = sum(pixels) / len(pixels)
    return "".join("1" if p > mean_val else "0" for p in pixels)


def clean_directory(raw_dir: Path, min_side: int = 80, jpeg_quality: int = 95) -> tuple[int, int]:
    """Clean every class subdirectory under raw_dir in place."""
    if not raw_dir.exists():
        raise FileNotFoundError(f"Raw image directory not found: {raw_dir}")

    total_before = 0
    total_after = 0

    for class_dir in sorted(p for p in raw_dir.iterdir() if p.is_dir()):
        files = [f for f in class_dir.iterdir() if f.is_file() and not f.name.startswith(".")]
        total_before += len(files)

        kept: list[Path] = []
        seen_hashes: set[str] = set()
        idx = 0

        for src in sorted(files):
            try:
                if src.stat().st_size == 0:
                    src.unlink()
                    continue
                with Image.open(src) as img:
                    w, h = img.size
                    if w < min_side or h < min_side:
                        src.unlink()
                        continue
                    img_rgb = img.convert("RGB")
                    p_hash = perceptual_hash(img_rgb)
                    if p_hash in seen_hashes:
                        src.unlink()
                        continue
                    seen_hashes.add(p_hash)

                    dst = class_dir / f"tmp_{idx:06d}.jpg"
                    img_rgb.save(dst, "JPEG", quality=jpeg_quality)
                    kept.append(dst)
                    idx += 1
                src.unlink(missing_ok=True)
            except Exception:
                src.unlink(missing_ok=True)

        for final_idx, tmp_path in enumerate(kept):
            tmp_path.rename(class_dir / f"{final_idx:06d}.jpg")

        total_after += len(kept)
        print(f"{class_dir.name:<24s}: {len(files):3d} -> {len(kept):3d} clean JPEGs")

    print(f"Total: {total_before} -> {total_after}")
    return total_before, total_after


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean, convert to RGB JPEG, and deduplicate raw images.")
    parser.add_argument("--raw-dir", type=Path, default=REPO_ROOT / "data" / "raw", help="Raw images folder")
    parser.add_argument("--min-side", type=int, default=80, help="Minimum allowed image dimension")
    args = parser.parse_args()

    clean_directory(args.raw_dir, min_side=args.min_side)


if __name__ == "__main__":
    main()
