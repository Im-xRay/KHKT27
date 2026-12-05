"""Automated multi-source image crawler, deduplicator, and zero-shot CLIP filter for KHKT27."""

from __future__ import annotations

import argparse
import io
import logging
import re
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import imagehash
import requests
import yaml
from PIL import Image, ImageOps

# Ensure Pillow can safely inspect high-resolution web images without silent crashes.
Image.MAX_IMAGE_PIXELS = 50_000_000

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG_PATH = BASE_DIR / "config.yaml"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff", ".tif"}
SKIP_TITLE_KEYWORDS = (
    "vector",
    "illustration",
    "infographic",
    "diagram",
    "clipart",
    "cartoon",
    "drawing",
    "sketch",
    "logo",
    "icon",
    "map of",
    "herbarium",
    "botanical print",
    "lithograph",
)
HTTP_HEADERS = {
    "User-Agent": "KHKT27DatasetBuilder/1.0 (https://github.com/Im-xRay/KHKT27; research-dataset)",
    "Accept": "application/json,image/*;q=0.9,*/*;q=0.8",
}


@dataclass
class ClassStats:
    """Per-class image counts across each pipeline stage."""

    name: str
    raw: int = 0
    unique_valid: int = 0
    clean_kept: int = 0
    trash: int = 0


def load_config(config_path: Path) -> dict[str, Any]:
    """Load and validate pipeline YAML configuration."""
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}
    if not cfg.get("classes"):
        raise ValueError(f"No classes defined in {config_path}")
    return cfg


def resolve_output_dirs(cfg: dict[str, Any], anchor_dir: Path) -> tuple[Path, Path, Path]:
    """Resolve and create output/raw, output/clean, and output/trash directories."""
    paths_cfg = cfg.get("paths", {})
    raw_dir = Path(paths_cfg.get("raw_dir", "output/raw"))
    clean_dir = Path(paths_cfg.get("clean_dir", "output/clean"))
    trash_dir = Path(paths_cfg.get("trash_dir", "output/trash"))

    if not raw_dir.is_absolute():
        raw_dir = anchor_dir / raw_dir
    if not clean_dir.is_absolute():
        clean_dir = anchor_dir / clean_dir
    if not trash_dir.is_absolute():
        trash_dir = anchor_dir / trash_dir

    raw_dir.mkdir(parents=True, exist_ok=True)
    clean_dir.mkdir(parents=True, exist_ok=True)
    trash_dir.mkdir(parents=True, exist_ok=True)
    return raw_dir, clean_dir, trash_dir


def build_search_query(base_query: str, negative_operators: list[str]) -> str:
    """Append missing negative search operators to a base image search query."""
    existing_tokens = set(base_query.split())
    missing = [op for op in negative_operators if op not in existing_tokens]
    if not missing:
        return base_query
    return f"{base_query} {' '.join(missing)}"


def strip_negative_operators(query: str) -> str:
    """Strip search-engine negative operators for REST APIs like Openverse/Wikimedia."""
    tokens = [tok for tok in query.split() if not tok.startswith("-")]
    return " ".join(tokens)


def is_rejected_title(title: str) -> bool:
    """Filter out obvious non-photographic titles before downloading."""
    lowered = title.lower()
    return any(kw in lowered for kw in SKIP_TITLE_KEYWORDS)


def configure_icrawler_logging() -> None:
    """Reduce noisy icrawler/urllib3 info logs so pipeline progress stays readable."""
    for logger_name in ("icrawler", "downloader", "parser", "feeder", "urllib3"):
        logging.getLogger(logger_name).setLevel(logging.WARNING)


def next_file_index(directory: Path) -> int:
    """Return the next 1-based numeric index for file_idx_offset='auto'."""
    max_idx = 0
    if not directory.exists():
        return 1
    for p in directory.iterdir():
        if p.is_file():
            match = re.match(r"^(\d+)", p.stem)
            if match:
                max_idx = max(max_idx, int(match.group(1)))
    return max_idx + 1


def fetch_openverse_urls(query: str, max_num: int, min_size: tuple[int, int]) -> list[str]:
    """Query Openverse API for photographic image URLs matching minimum dimensions."""
    urls: list[str] = []
    clean_q = strip_negative_operators(query)
    try:
        resp = requests.get(
            "https://api.openverse.org/v1/images/",
            params={"q": clean_q, "page_size": min(max_num, 50)},
            headers=HTTP_HEADERS,
            timeout=15,
        )
        if not resp.ok:
            return urls
        for item in resp.json().get("results", []):
            title = str(item.get("title") or "")
            if is_rejected_title(title):
                continue
            w = item.get("width")
            h = item.get("height")
            if w is not None and h is not None and (int(w) < min_size[0] or int(h) < min_size[1]):
                continue
            url = item.get("url")
            if url:
                urls.append(str(url))
    except Exception as exc:
        print(f"    [WARN] Openverse query failed ({clean_q}): {exc}")
    return urls[:max_num]


def fetch_wikimedia_urls(query: str, max_num: int, min_size: tuple[int, int]) -> list[str]:
    """Query Wikimedia Commons API for bitmap photographs meeting min_size."""
    urls: list[str] = []
    clean_q = strip_negative_operators(query)
    try:
        resp = requests.get(
            "https://commons.wikimedia.org/w/api.php",
            params={
                "action": "query",
                "generator": "search",
                "gsrsearch": f"{clean_q} filetype:bitmap",
                "gsrnamespace": 6,
                "gsrlimit": min(max_num, 50),
                "prop": "imageinfo",
                "iiprop": "url|size|mime",
                "iiurlwidth": 1024,
                "format": "json",
            },
            headers=HTTP_HEADERS,
            timeout=15,
        )
        if not resp.ok:
            return urls
        pages = resp.json().get("query", {}).get("pages", {})
        for page in pages.values():
            title = str(page.get("title") or "")
            if is_rejected_title(title):
                continue
            info_list = page.get("imageinfo") or []
            if not info_list:
                continue
            info = info_list[0]
            mime = str(info.get("mime") or "")
            if not mime.startswith("image/") or "svg" in mime or "tiff" in mime:
                continue
            w = int(info.get("width") or 0)
            h = int(info.get("height") or 0)
            if w < min_size[0] or h < min_size[1]:
                continue
            # Prefer 1024px thumbnail when available to avoid multi-MB originals and 429 throttling.
            tw = int(info.get("thumbwidth") or w)
            th = int(info.get("thumbheight") or h)
            url = info.get("thumburl") if (info.get("thumburl") and tw >= min_size[0] and th >= min_size[1]) else info.get("url")
            if url:
                urls.append(str(url))
    except Exception as exc:
        print(f"    [WARN] Wikimedia query failed ({clean_q}): {exc}")
    return urls[:max_num]


def fetch_inaturalist_urls(query: str, max_num: int) -> list[str]:
    """Query iNaturalist observations for verified plant/fruit/fungus photos."""
    urls: list[str] = []
    try:
        resp = requests.get(
            "https://api.inaturalist.org/v1/observations",
            params={
                "q": query,
                "photos": "true",
                "per_page": min(max_num, 50),
                "order_by": "votes",
            },
            headers=HTTP_HEADERS,
            timeout=15,
        )
        if not resp.ok:
            return urls
        for obs in resp.json().get("results", []):
            for photo in obs.get("photos", []):
                url = str(photo.get("url") or "")
                if not url:
                    continue
                large_url = url.replace("/square.", "/large.")
                urls.append(large_url)
                if len(urls) >= max_num:
                    return urls
    except Exception as exc:
        print(f"    [WARN] iNaturalist query failed ({query}): {exc}")
    return urls[:max_num]


def fetch_gbif_urls(query: str, max_num: int) -> list[str]:
    """Query GBIF occurrence media for biodiversity/plant-disease field photographs."""
    urls: list[str] = []
    try:
        resp = requests.get(
            "https://api.gbif.org/v1/occurrence/search",
            params={
                "q": query,
                "mediaType": "StillImage",
                "limit": min(max_num, 50),
            },
            headers=HTTP_HEADERS,
            timeout=15,
        )
        if not resp.ok:
            return urls
        for rec in resp.json().get("results", []):
            for media in rec.get("media", []):
                if media.get("type") != "StillImage":
                    continue
                url = str(media.get("identifier") or "")
                if url.startswith("http") and not is_rejected_title(url):
                    urls.append(url)
                    if len(urls) >= max_num:
                        return urls
    except Exception as exc:
        print(f"    [WARN] GBIF query failed ({query}): {exc}")
    return urls[:max_num]


def download_urls_multithreaded(
    urls: list[str],
    save_dir: Path,
    min_size: tuple[int, int],
    threads: int = 4,
    max_total_in_dir: int | None = None,
) -> int:
    """Download candidate URLs in parallel, enforcing min_size and auto-incremented filenames."""
    if not urls:
        return 0

    save_dir.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    state = {"idx": next_file_index(save_dir), "saved": 0}
    existing_count = sum(1 for p in save_dir.iterdir() if p.is_file())

    def _worker(url: str) -> bool:
        with lock:
            if max_total_in_dir is not None and (existing_count + state["saved"]) >= max_total_in_dir:
                return False
        try:
            resp = None
            for attempt in range(2):
                resp = requests.get(url, headers=HTTP_HEADERS, timeout=20)
                if resp.status_code == 429 and attempt == 0:
                    time.sleep(1.5)
                    continue
                break
            if resp is None or not resp.ok:
                return False
            time.sleep(0.08)
            content_type = resp.headers.get("Content-Type", "").lower()
            if content_type and "image" not in content_type and "octet-stream" not in content_type:
                return False
            data = resp.content
            if len(data) < 4096:
                return False
            with Image.open(io.BytesIO(data)) as img:
                img.load()
                w, h = img.size
                if w < min_size[0] or h < min_size[1]:
                    return False
                ext = ".jpg" if (img.format or "").upper() in ("JPEG", "MPO") else f".{(img.format or 'jpg').lower()}"
                if ext not in IMAGE_EXTENSIONS:
                    ext = ".jpg"

            with lock:
                if max_total_in_dir is not None and (existing_count + state["saved"]) >= max_total_in_dir:
                    return False
                while True:
                    dst = save_dir / f"{state['idx']:06d}{ext}"
                    state["idx"] += 1
                    if not dst.exists():
                        break
                dst.write_bytes(data)
                state["saved"] += 1
                return True
        except Exception:
            return False

    with ThreadPoolExecutor(max_workers=threads) as pool:
        futures = [pool.submit(_worker, u) for u in urls]
        for _ in as_completed(futures):
            pass

    return state["saved"]


def crawl_bing_icrawler(
    queries: list[str],
    raw_class_dir: Path,
    max_num: int,
    threads: int,
    min_size: tuple[int, int],
    file_idx_offset: str | int,
    negative_ops: list[str],
    delay_sec: float,
) -> None:
    """Run icrawler BingImageCrawler across configured queries."""
    from icrawler.builtin import BingImageCrawler

    for q_idx, base_query in enumerate(queries, start=1):
        full_query = build_search_query(base_query, negative_ops)
        print(f"  [Bing {q_idx}/{len(queries)}] '{full_query}' (max_num={max_num})")
        try:
            crawler = BingImageCrawler(
                downloader_threads=threads,
                storage={"root_dir": str(raw_class_dir)},
                log_level=logging.WARNING,
            )
            crawler.crawl(
                keyword=full_query,
                max_num=max_num,
                min_size=min_size,
                file_idx_offset=file_idx_offset,
            )
        except Exception as exc:
            print(f"  [WARN] Bing query failed for '{base_query}': {exc}")

        if q_idx < len(queries) and delay_sec > 0:
            time.sleep(delay_sec)


def crawl_class_images(
    class_cfg: dict[str, Any],
    raw_class_dir: Path,
    crawler_cfg: dict[str, Any],
) -> None:
    """Download raw images for one class across configured sources and queries."""
    raw_class_dir.mkdir(parents=True, exist_ok=True)
    default_sources = crawler_cfg.get("sources", ["wikimedia", "openverse"])
    sources = [str(s).lower() for s in class_cfg.get("sources", default_sources)]
    max_num = int(crawler_cfg.get("max_num", 35))
    max_raw_per_class = int(crawler_cfg.get("max_raw_per_class", 80))
    threads = int(crawler_cfg.get("downloader_threads", 4))
    min_size = tuple(int(v) for v in crawler_cfg.get("min_size", [300, 300]))
    file_idx_offset = crawler_cfg.get("file_idx_offset", "auto")
    delay_sec = float(crawler_cfg.get("delay_sec", 0.6))
    negative_ops = [str(op) for op in crawler_cfg.get("negative_operators", [])]

    queries = [str(q) for q in class_cfg.get("queries", [])]
    taxon_queries = [str(q) for q in class_cfg.get("taxon_queries", [])]

    if "bing" in sources:
        crawl_bing_icrawler(
            queries=queries,
            raw_class_dir=raw_class_dir,
            max_num=max_num,
            threads=threads,
            min_size=min_size,
            file_idx_offset=file_idx_offset,
            negative_ops=negative_ops,
            delay_sec=delay_sec,
        )

    candidate_urls: list[str] = []
    seen_urls: set[str] = set()

    def _add_urls(new_urls: list[str]) -> None:
        for u in new_urls:
            if u not in seen_urls:
                seen_urls.add(u)
                candidate_urls.append(u)

    for q in queries:
        if "openverse" in sources:
            _add_urls(fetch_openverse_urls(q, max_num, min_size))
            time.sleep(min(delay_sec, 0.5))
        if "wikimedia" in sources:
            _add_urls(fetch_wikimedia_urls(q, max_num, min_size))
            time.sleep(min(delay_sec, 0.5))

    for tq in (taxon_queries or queries[:1]):
        if "inaturalist" in sources:
            _add_urls(fetch_inaturalist_urls(tq, max_num))
            time.sleep(min(delay_sec, 0.4))
        if "gbif" in sources:
            _add_urls(fetch_gbif_urls(tq, max_num))
            time.sleep(min(delay_sec, 0.4))

    if candidate_urls:
        print(
            f"  [Crawl] Found {len(candidate_urls)} unique candidate URLs "
            f"(downloading with {threads} threads, min_size={min_size}, cap={max_raw_per_class})"
        )
        saved = download_urls_multithreaded(
            urls=candidate_urls,
            save_dir=raw_class_dir,
            min_size=min_size,
            threads=threads,
            max_total_in_dir=max_raw_per_class,
        )
        print(f"  [Crawl] Saved {saved} new candidate files to {raw_class_dir.name}/")


def to_rgb_image(img: Image.Image) -> Image.Image:
    """Normalize EXIF orientation and convert any Pillow image mode safely to RGB."""
    img = ImageOps.exif_transpose(img)
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        background = Image.new("RGB", rgba.size, (255, 255, 255))
        background.paste(rgba, mask=rgba.split()[3])
        return background
    if img.mode != "RGB":
        return img.convert("RGB")
    return img


def sanity_and_dedup_class(
    raw_class_dir: Path,
    sanity_cfg: dict[str, Any],
    existing_clean_dir: Path | None = None,
) -> tuple[int, list[Path]]:
    """Validate, convert to RGB .jpg (>= min dimensions), and pHash-deduplicate a class folder."""
    if not raw_class_dir.exists():
        return 0, []

    min_w = int(sanity_cfg.get("min_width", 224))
    min_h = int(sanity_cfg.get("min_height", 224))
    max_dist = int(sanity_cfg.get("phash_max_distance", 4))
    jpeg_quality = int(sanity_cfg.get("jpeg_quality", 95))

    candidates = sorted(
        p
        for p in raw_class_dir.iterdir()
        if p.is_file() and not p.name.startswith(".")
    )
    raw_count = len(candidates)
    if raw_count == 0:
        return 0, []

    kept_hashes: list[imagehash.ImageHash] = []
    if existing_clean_dir and existing_clean_dir.exists():
        for existing_img in existing_clean_dir.iterdir():
            if existing_img.is_file() and existing_img.suffix.lower() in IMAGE_EXTENSIONS:
                try:
                    with Image.open(existing_img) as im:
                        kept_hashes.append(imagehash.phash(im.convert("RGB")))
                except Exception:
                    pass
    temp_paths: list[Path] = []
    tmp_idx = 0

    for src in candidates:
        if src.suffix.lower() not in IMAGE_EXTENSIONS:
            src.unlink(missing_ok=True)
            continue

        try:
            if src.stat().st_size == 0:
                src.unlink(missing_ok=True)
                continue

            with Image.open(src) as opened:
                opened.load()
                rgb_img = to_rgb_image(opened)
                width, height = rgb_img.size
                if width < min_w or height < min_h:
                    rgb_img.close()
                    src.unlink(missing_ok=True)
                    continue

                phash = imagehash.phash(rgb_img)
                if any((phash - seen) <= max_dist for seen in kept_hashes):
                    rgb_img.close()
                    src.unlink(missing_ok=True)
                    continue

                tmp_path = raw_class_dir / f"__valid_{tmp_idx:06d}.jpg"
                rgb_img.save(tmp_path, format="JPEG", quality=jpeg_quality)
                rgb_img.close()

                kept_hashes.append(phash)
                temp_paths.append(tmp_path)
                tmp_idx += 1

            src.unlink(missing_ok=True)
        except Exception:
            src.unlink(missing_ok=True)

    final_paths: list[Path] = []
    for idx, tmp_path in enumerate(temp_paths, start=1):
        dst = raw_class_dir / f"{idx:06d}.jpg"
        while dst.exists():
            idx += 1
            dst = raw_class_dir / f"{idx:06d}.jpg"
        tmp_path.rename(dst)
        final_paths.append(dst)

    return raw_count, final_paths


def move_unique(src: Path, dst_dir: Path) -> Path:
    """Move src into dst_dir without overwriting any existing file."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst = dst_dir / src.name
    if not dst.exists():
        shutil.move(str(src), str(dst))
        return dst

    stem = src.stem
    suffix = src.suffix
    counter = 1
    while True:
        candidate = dst_dir / f"{stem}_{counter:03d}{suffix}"
        if not candidate.exists():
            shutil.move(str(src), str(candidate))
            return candidate
        counter += 1


class ClipSemanticFilter:
    """Zero-shot CLIP classifier comparing target agricultural prompts against distractors."""

    def __init__(
        self,
        model_name: str,
        pretrained: str,
        batch_size: int = 32,
        min_logit_scale: float = 50.0,
    ) -> None:
        import open_clip
        import torch

        self.torch = torch
        self.batch_size = batch_size
        self.min_logit_scale = min_logit_scale
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.use_fp16 = self.device.type == "cuda"
        self.dtype = torch.float16 if self.use_fp16 else torch.float32
        precision = "fp16" if self.use_fp16 else "fp32"

        pretrained_cfg = open_clip.get_pretrained_cfg(model_name, pretrained) or {}
        force_quick_gelu = bool(pretrained_cfg.get("quick_gelu", False))

        print(
            f"[CLIP] Loading {model_name} ({pretrained}) on {self.device.type.upper()} "
            f"(precision={precision}, quick_gelu={force_quick_gelu}, batch_size={batch_size})"
        )
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            model_name,
            pretrained=pretrained,
            device=self.device,
            precision=precision,
            force_quick_gelu=force_quick_gelu,
        )
        self.model.eval()
        self.tokenizer = open_clip.get_tokenizer(model_name)

    def filter_class(
        self,
        image_paths: list[Path],
        target_prompt: str,
        negative_prompts: list[str],
        clean_class_dir: Path,
        trash_class_dir: Path,
        softmax_threshold: float = 0.55,
        cosine_threshold: float = 0.25,
    ) -> tuple[int, int]:
        """Score image_paths in batches and route to clean_class_dir or trash_class_dir."""
        if not image_paths:
            return 0, 0

        torch = self.torch
        F = torch.nn.functional

        seen_prompts = {target_prompt}
        prompts = [target_prompt]
        for neg in negative_prompts:
            if neg not in seen_prompts:
                prompts.append(neg)
                seen_prompts.add(neg)

        with torch.no_grad():
            text_tokens = self.tokenizer(prompts).to(self.device)
            text_features = F.normalize(self.model.encode_text(text_tokens).float(), dim=-1)
            logit_scale = torch.clamp(self.model.logit_scale.exp().float(), min=self.min_logit_scale)

        clean_kept = 0
        trash_count = 0

        for start in range(0, len(image_paths), self.batch_size):
            batch_paths = image_paths[start : start + self.batch_size]
            tensors = []
            valid_batch_paths: list[Path] = []

            for img_path in batch_paths:
                try:
                    with Image.open(img_path) as img:
                        tensors.append(self.preprocess(img.convert("RGB")))
                        valid_batch_paths.append(img_path)
                except Exception:
                    move_unique(img_path, trash_class_dir)
                    trash_count += 1

            if not tensors:
                continue

            batch_tensor = torch.stack(tensors).to(device=self.device, dtype=self.dtype)
            with torch.no_grad():
                image_features = F.normalize(self.model.encode_image(batch_tensor).float(), dim=-1)
                cos_sims = image_features @ text_features.T
                logits = logit_scale * cos_sims
                probs = logits.softmax(dim=-1)

                target_probs = probs[:, 0].cpu().tolist()
                target_cos = cos_sims[:, 0].cpu().tolist()

            for img_path, prob_0, cos_0 in zip(valid_batch_paths, target_probs, target_cos):
                if prob_0 > softmax_threshold and cos_0 > cosine_threshold:
                    move_unique(img_path, clean_class_dir)
                    clean_kept += 1
                else:
                    move_unique(img_path, trash_class_dir)
                    trash_count += 1

        return clean_kept, trash_count


def print_summary_table(stats_list: list[ClassStats]) -> None:
    """Print the final per-class dataset curation summary table."""
    class_col_w = max([len("Class"), len("TOTAL")] + [len(s.name) for s in stats_list])
    header = (
        f"{'Class':<{class_col_w}} | {'Raw':>5} | {'Unique Valid':>12} | "
        f"{'Clean Kept':>10} | {'Trash':>5}"
    )
    sep = (
        f"{'-' * class_col_w}-+-{'-' * 5}-+-{'-' * 12}-+-"
        f"{'-' * 10}-+-{'-' * 5}"
    )

    print("\n" + header)
    print(sep)
    totals = ClassStats(name="TOTAL")
    for s in stats_list:
        print(
            f"{s.name:<{class_col_w}} | {s.raw:>5} | {s.unique_valid:>12} | "
            f"{s.clean_kept:>10} | {s.trash:>5}"
        )
        totals.raw += s.raw
        totals.unique_valid += s.unique_valid
        totals.clean_kept += s.clean_kept
        totals.trash += s.trash

    print(sep)
    print(
        f"{totals.name:<{class_col_w}} | {totals.raw:>5} | {totals.unique_valid:>12} | "
        f"{totals.clean_kept:>10} | {totals.trash:>5}"
    )


def select_classes(
    all_classes: list[dict[str, Any]],
    requested_names: list[str] | None,
) -> list[dict[str, Any]]:
    """Filter configured classes by requested names, raising on unknown class names."""
    if not requested_names:
        return all_classes

    by_name = {str(c["name"]): c for c in all_classes}
    unknown = [name for name in requested_names if name not in by_name]
    if unknown:
        valid_list = ", ".join(by_name.keys())
        raise ValueError(f"Unknown class name(s): {', '.join(unknown)}. Valid classes: {valid_list}")

    seen: set[str] = set()
    selected: list[dict[str, Any]] = []
    for name in requested_names:
        if name not in seen:
            selected.append(by_name[name])
            seen.add(name)
    return selected


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="KHKT27 automated image crawler, deduplicator, and zero-shot CLIP filter."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Path to pipeline YAML config (default: dataset_builder/config.yaml)",
    )
    parser.add_argument(
        "--classes",
        nargs="+",
        help="Optional subset of class names to process",
    )
    parser.add_argument(
        "--skip-crawl",
        action="store_true",
        help="Skip crawling and run sanity/dedup + CLIP filtering on output/raw/",
    )
    parser.add_argument(
        "--max-num",
        type=int,
        default=None,
        help="Optional override for max candidate images fetched per query/source",
    )
    parser.add_argument(
        "--clean-output",
        action="store_true",
        help="Clear existing raw/clean/trash folders for selected classes before running",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config_path = args.config.resolve()
    cfg = load_config(config_path)

    raw_dir, clean_dir, trash_dir = resolve_output_dirs(cfg, config_path.parent)
    crawler_cfg = dict(cfg.get("crawler", {}))
    if args.max_num is not None:
        crawler_cfg["max_num"] = args.max_num

    sanity_cfg = cfg.get("sanity_filter", {})
    clip_cfg = cfg.get("clip_filter", {})
    default_neg_prompts = [str(p) for p in cfg.get("default_negative_prompts", [])]
    selected_classes = select_classes(cfg["classes"], args.classes)

    configure_icrawler_logging()

    if args.clean_output and not args.skip_crawl:
        for class_cfg in selected_classes:
            name = str(class_cfg["name"])
            for base_out in (raw_dir, clean_dir, trash_dir):
                target = base_out / name
                if target.exists():
                    shutil.rmtree(target)

    # Stage 1 & 2: Crawl (unless skipped) -> Sanity check & pHash deduplication
    class_valid_paths: dict[str, list[Path]] = {}
    stats_by_class: dict[str, ClassStats] = {}

    for class_cfg in selected_classes:
        name = str(class_cfg["name"])
        raw_class_dir = raw_dir / name
        stats = ClassStats(name=name)
        stats_by_class[name] = stats

        print(f"\n=== Class: {name} (bin={class_cfg.get('bin', 'unknown')}) ===")
        if not args.skip_crawl:
            crawl_class_images(class_cfg, raw_class_dir, crawler_cfg)
        else:
            print("  [Skip] Skipping crawl (--skip-crawl)")

        raw_count, valid_paths = sanity_and_dedup_class(
            raw_class_dir,
            sanity_cfg,
            existing_clean_dir=clean_dir / name,
        )
        stats.raw = raw_count
        stats.unique_valid = len(valid_paths)
        class_valid_paths[name] = valid_paths
        print(f"  [Sanity/pHash] Raw={stats.raw} -> Unique Valid={stats.unique_valid}")

    # Stage 3: Zero-shot CLIP semantic filtering
    total_valid = sum(len(paths) for paths in class_valid_paths.values())
    if total_valid > 0:
        clip_filter = ClipSemanticFilter(
            model_name=str(clip_cfg.get("model_name", "ViT-H-14-378")),
            pretrained=str(clip_cfg.get("pretrained", "dfn5b")),
            batch_size=int(clip_cfg.get("batch_size", 32)),
            min_logit_scale=float(clip_cfg.get("min_logit_scale", 50.0)),
        )
        softmax_thresh = float(clip_cfg.get("softmax_prob_threshold", 0.55))
        cosine_thresh = float(clip_cfg.get("cosine_similarity_threshold", 0.25))

        for class_cfg in selected_classes:
            name = str(class_cfg["name"])
            valid_paths = class_valid_paths[name]
            if not valid_paths:
                continue

            target_prompt = str(class_cfg["target_prompt"])
            neg_prompts = [str(p) for p in class_cfg.get("negative_prompts", [])] + default_neg_prompts

            kept, trashed = clip_filter.filter_class(
                image_paths=valid_paths,
                target_prompt=target_prompt,
                negative_prompts=neg_prompts,
                clean_class_dir=clean_dir / name,
                trash_class_dir=trash_dir / name,
                softmax_threshold=softmax_thresh,
                cosine_threshold=cosine_thresh,
            )
            stats_by_class[name].clean_kept = kept
            stats_by_class[name].trash = trashed
            print(f"  [CLIP] {name}: Clean Kept={kept}, Trash={trashed}")
    else:
        print("\n[CLIP] No valid images found to filter.")

    print_summary_table([stats_by_class[str(c["name"])] for c in selected_classes])


if __name__ == "__main__":
    main()
