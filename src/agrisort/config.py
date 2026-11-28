"""Configuration helpers backed by YAML files in configs/."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CLASSES_CFG = REPO_ROOT / "configs" / "classes.yaml"
DEFAULT_TRAIN_CFG = REPO_ROOT / "configs" / "train.yaml"


@dataclass(frozen=True)
class ClassSpec:
    """Metadata and sorting rule for one produce or disease class."""

    id: int
    name: str
    bin: str
    servo_angle: int
    color_bgr: tuple[int, int, int]
    target_count: int
    queries: list[str]


@dataclass(frozen=True)
class TaxonomyConfig:
    """Loaded class taxonomy and sorting bins."""

    image_size: int
    bins: dict[str, dict[str, Any]]
    classes: list[ClassSpec]

    @property
    def names(self) -> list[str]:
        return [c.name for c in sorted(self.classes, key=lambda c: c.id)]

    @property
    def name_to_id(self) -> dict[str, int]:
        return {c.name: c.id for c in self.classes}

    def by_id(self, class_id: int) -> ClassSpec | None:
        for c in self.classes:
            if c.id == class_id:
                return c
        return None


def load_yaml(path: Path) -> dict[str, Any]:
    """Read a YAML file into a dictionary."""
    with path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def load_taxonomy(path: Path = DEFAULT_CLASSES_CFG) -> TaxonomyConfig:
    """Load class definitions and bin rules from classes.yaml."""
    raw = load_yaml(path)
    bins = raw.get("bins", {})
    specs: list[ClassSpec] = []
    for entry in raw.get("classes", []):
        bin_info = bins[entry["bin"]]
        specs.append(
            ClassSpec(
                id=int(entry["id"]),
                name=str(entry["name"]),
                bin=str(entry["bin"]),
                servo_angle=int(bin_info["servo_angle"]),
                color_bgr=tuple(int(v) for v in bin_info["color_bgr"]),
                target_count=int(entry.get("target_count", 60)),
                queries=[str(q) for q in entry.get("queries", [])],
            )
        )
    specs.sort(key=lambda c: c.id)
    return TaxonomyConfig(
        image_size=int(raw.get("image_size", 192)),
        bins=bins,
        classes=specs,
    )


def load_train_config(path: Path = DEFAULT_TRAIN_CFG) -> dict[str, Any]:
    """Load training and quantization hyperparameters."""
    return load_yaml(path)
