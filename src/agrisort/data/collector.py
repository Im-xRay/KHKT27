"""Collect raw produce and leaf-disease images from web search engines."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from agrisort.config import REPO_ROOT, load_taxonomy

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}


def count_images(directory: Path) -> int:
    if not directory.exists():
        return 0
    return sum(1 for p in directory.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)


def build_crawler(engine: str, save_dir: Path, threads: int):
    from icrawler.builtin import BingImageCrawler, GoogleImageCrawler

    storage = {"root_dir": str(save_dir)}
    if engine == "google":
        return GoogleImageCrawler(downloader_threads=threads, storage=storage)
    return BingImageCrawler(downloader_threads=threads, storage=storage)


def collect_images(
    output_dir: Path,
    engine: str = "bing",
    min_side: int = 120,
    threads: int = 2,
    delay_sec: float = 1.5,
    only_classes: set[str] | None = None,
) -> dict[str, int]:
    """Download raw images per class according to configs/classes.yaml."""
    taxonomy = load_taxonomy()
    output_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, int] = {}

    for cls in taxonomy.classes:
        if only_classes and cls.name not in only_classes:
            continue

        class_dir = output_dir / cls.name
        class_dir.mkdir(parents=True, exist_ok=True)
        existing = count_images(class_dir)

        print(f"[{cls.id:02d}] {cls.name} (existing={existing}, target={cls.target_count})")
        for query in cls.queries:
            if existing >= cls.target_count:
                break
            needed = cls.target_count - existing
            try:
                crawler = build_crawler(engine, class_dir, threads)
                crawler.crawl(
                    keyword=query,
                    max_num=needed,
                    min_size=(min_side, min_side),
                    file_idx_offset="auto",
                )
            except Exception as exc:
                print(f"  warn: query '{query}' failed: {exc}")
            existing = count_images(class_dir)
            time.sleep(delay_sec)

        summary[cls.name] = existing
        print(f"  -> total: {existing}")

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Download raw training images by class.")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "data" / "raw", help="Output directory")
    parser.add_argument("--engine", choices=["bing", "google"], default="bing", help="Search backend")
    parser.add_argument("--min-side", type=int, default=120, help="Minimum image width/height")
    parser.add_argument("--threads", type=int, default=2, help="Downloader thread count")
    parser.add_argument("--classes", nargs="*", help="Optional subset of class names")
    args = parser.parse_args()

    only = set(args.classes) if args.classes else None
    collect_images(args.out, engine=args.engine, min_side=args.min_side, threads=args.threads, only_classes=only)


if __name__ == "__main__":
    main()
