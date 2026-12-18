"""Helpers for building and maintaining the public DenTab release package.

The public Zenodo package is produced from private source images. Every image is
converted to RGB PNG and, when its longest side exceeds ``MAX_SIDE`` pixels, it is
downscaled with Lanczos resampling so that the longest side equals ``MAX_SIDE``.
Smaller images are kept at their native resolution.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from statistics import median

import pandas as pd
from PIL import Image

from .html_utils import table_grid_stats

MAX_SIDE = 2048
ANNOTATION_COLUMNS = ["filename", "html", "height", "width", "rows", "cols", "spanning_cells", "set_name"]
CHECKSUMMED_FILES = [
    "annotations.csv",
    "train.csv",
    "test.csv",
    "qa_labels.json",
    "dataset_stats.json",
    "qa_category_summary.csv",
]


def release_size(width: int, height: int, max_side: int = MAX_SIDE) -> tuple[int, int]:
    """Return the release size of an image of the given source size."""
    scale = max_side / max(width, height)
    if scale >= 1:
        return width, height
    return round(width * scale), round(height * scale)


def to_release_image(image: Image.Image, max_side: int = MAX_SIDE) -> Image.Image:
    """Convert a source image to the release format (RGB, longest side <= ``max_side``)."""
    image = image.convert("RGB")
    size = release_size(*image.size, max_side=max_side)
    if size == image.size:
        return image
    return image.resize(size, Image.Resampling.LANCZOS)


def convert_image(src: str | Path, dst: str | Path, max_side: int = MAX_SIDE) -> tuple[int, int]:
    """Write ``src`` as a release PNG at ``dst`` and return its ``(width, height)``."""
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src) as image:
        out = to_release_image(image, max_side=max_side)
        out.save(dst, format="PNG", optimize=True)
        return out.size


def annotation_record(filename: str, html: str, set_name: str, image_size: tuple[int, int]) -> dict:
    """Build one ``annotations.csv`` row; geometry comes from the image, grid stats from the HTML."""
    width, height = image_size
    stats = table_grid_stats(html)
    return {
        "filename": filename,
        "html": html,
        "height": int(height),
        "width": int(width),
        "rows": stats["rows"],
        "cols": stats["cols"],
        "spanning_cells": stats["spanning_cells"],
        "set_name": set_name,
    }


def qa_category_counts(qa: dict) -> dict[str, int]:
    counts = Counter(c for payload in qa.values() for c in payload.get("categories", []))
    return dict(sorted(counts.items()))


def dataset_stats(annotations: pd.DataFrame, qa: dict) -> dict:
    """Summary statistics written to ``dataset_stats.json``."""
    n = len(annotations)
    spans = annotations["spanning_cells"]
    categories = qa_category_counts(qa)
    return {
        "num_tables": n,
        "train_tables": int((annotations["set_name"] == "train").sum()),
        "test_tables": int((annotations["set_name"] == "test").sum()),
        "qa_pairs": sum(len(p.get("questions", [])) for p in qa.values()),
        "qa_categories": len(categories),
        "median_width": float(median(annotations["width"])),
        "median_height": float(median(annotations["height"])),
        "median_rows": float(median(annotations["rows"])),
        "median_cols": float(median(annotations["cols"])),
        "tables_with_spans": int((spans > 0).sum()),
        "tables_with_spans_pct": round(100 * (spans > 0).sum() / n, 2) if n else 0.0,
        "tables_with_gt3_spans": int((spans > 3).sum()),
        "tables_with_gt3_spans_pct": round(100 * (spans > 3).sum() / n, 2) if n else 0.0,
        "qa_category_counts": categories,
    }


def sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_release_metadata(root: str | Path, annotations: pd.DataFrame, qa: dict, *, hash_images: bool = True) -> dict:
    """(Re)write every derived file of a release folder and its ``SHA256SUMS.txt``.

    ``annotations`` must contain ``ANNOTATION_COLUMNS``. Returns the dataset statistics.
    """
    root = Path(root)
    annotations = annotations[ANNOTATION_COLUMNS].sort_values("filename").reset_index(drop=True)
    annotations.to_csv(root / "annotations.csv", index=False)
    for split in ("train", "test"):
        annotations[annotations["set_name"] == split].to_csv(root / f"{split}.csv", index=False)

    qa = dict(sorted(qa.items()))
    (root / "qa_labels.json").write_text(json.dumps(qa, ensure_ascii=False, indent=2), encoding="utf-8")

    stats = dataset_stats(annotations, qa)
    (root / "dataset_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    summary = pd.DataFrame(sorted(stats["qa_category_counts"].items()), columns=["category", "count"])
    summary.to_csv(root / "qa_category_summary.csv", index=False)

    lines = [f"{sha256(root / name)}  {name}" for name in CHECKSUMMED_FILES]
    if hash_images:
        lines += [f"{sha256(root / 'images' / f)}  images/{f}" for f in annotations["filename"]]
    (root / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return stats


def check_release(root: str | Path) -> list[str]:
    """Return a list of consistency problems in a release folder (empty when valid)."""
    from .html_utils import validate_table_html

    root = Path(root)
    problems: list[str] = []
    annotations = pd.read_csv(root / "annotations.csv")
    qa = json.loads((root / "qa_labels.json").read_text(encoding="utf-8"))
    images = {p.name for p in (root / "images").glob("*.png")}

    if set(annotations["filename"]) != images:
        problems.append(
            f"image/annotation mismatch: {len(images - set(annotations['filename']))} images without "
            f"annotation, {len(set(annotations['filename']) - images)} annotations without image"
        )
    test = set(annotations.loc[annotations["set_name"] == "test", "filename"])
    if not set(qa) <= test:
        problems.append(f"{len(set(qa) - test)} QA entries are not test images")
    for name, payload in qa.items():
        sizes = {len(payload.get(k, [])) for k in ("questions", "answers", "categories")}
        if len(sizes) != 1:
            problems.append(f"{name}: questions/answers/categories lengths differ")

    for row in annotations.itertuples(index=False):
        ok, issues = validate_table_html(row.html)
        if not ok:
            problems.append(f"{row.filename}: invalid HTML ({'; '.join(issues[:3])})")
        stats = table_grid_stats(row.html)
        if (stats["rows"], stats["cols"], stats["spanning_cells"]) != (row.rows, row.cols, row.spanning_cells):
            problems.append(f"{row.filename}: rows/cols/spanning_cells do not match the HTML")
        if row.filename in images:
            with Image.open(root / "images" / row.filename) as image:
                if image.size != (row.width, row.height):
                    problems.append(f"{row.filename}: width/height {row.width}x{row.height} != image {image.size}")
                if max(image.size) > MAX_SIDE:
                    problems.append(f"{row.filename}: longest side {max(image.size)} > {MAX_SIDE}")
    return problems
