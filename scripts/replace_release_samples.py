#!/usr/bin/env python3
"""Replace individual samples of an existing DenTab release folder in place.

Used to swap out tables that must not be distributed (e.g. tables showing personal data)
while keeping the public IDs stable. The plan is a JSON list of objects::

    [
      {
        "filename": "table_1129.png",          # public ID to replace (keeps its split)
        "source_image": "/path/to/new.jpeg",   # new image, converted like every release image
        "html": "<table><thead>…</thead><tbody>…</tbody></table>",
        "qa": {"questions": [...], "answers": [...], "categories": [...],
               "supported_categories": [...]}   # required for test images, omit for train
      }
    ]

The new image is converted to RGB PNG and downscaled with Lanczos to a longest side of
2048 px when larger. ``annotations.csv``, ``train.csv``, ``test.csv``, ``qa_labels.json``,
``dataset_stats.json``, ``qa_category_summary.csv`` and ``SHA256SUMS.txt`` are regenerated.
Run with ``--dry-run`` first to validate the plan without touching the release.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from dentab.html_utils import validate_table_html
from dentab.release import (
    MAX_SIDE,
    annotation_record,
    check_release,
    convert_image,
    release_size,
    write_release_metadata,
)


def load_plan(path: Path, annotations: pd.DataFrame) -> list[dict]:
    plan = json.loads(path.read_text(encoding="utf-8"))
    known = set(annotations["filename"])
    errors = []
    for item in plan:
        name = item.get("filename")
        if name not in known:
            errors.append(f"{name}: not in the release")
            continue
        if not Path(item.get("source_image", "")).exists():
            errors.append(f"{name}: source image {item.get('source_image')!r} not found")
        ok, issues = validate_table_html(item.get("html", ""))
        if not ok:
            errors.append(f"{name}: invalid HTML: {issues}")
        split = annotations.loc[annotations["filename"] == name, "set_name"].item()
        qa = item.get("qa")
        if split == "test" and not qa:
            errors.append(f"{name}: test image replacement needs a 'qa' entry")
        if qa:
            sizes = {len(qa.get(k, [])) for k in ("questions", "answers", "categories")}
            if len(sizes) != 1 or 0 in sizes:
                errors.append(f"{name}: questions/answers/categories must be non-empty and aligned")
    if len({item.get("filename") for item in plan}) != len(plan):
        errors.append("the plan lists the same filename twice")
    if errors:
        raise SystemExit("Invalid plan:\n  " + "\n  ".join(errors))
    return plan


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--release", required=True, help="Release folder (contains images/ and annotations.csv)")
    parser.add_argument("--plan", required=True, help="Replacement plan JSON")
    parser.add_argument("--max-side", type=int, default=MAX_SIDE)
    parser.add_argument("--dry-run", action="store_true", help="Validate the plan and print what would change")
    args = parser.parse_args()

    root = Path(args.release)
    annotations = pd.read_csv(root / "annotations.csv")
    qa = json.loads((root / "qa_labels.json").read_text(encoding="utf-8"))
    plan = load_plan(Path(args.plan), annotations)

    from PIL import Image

    for item in plan:
        name = item["filename"]
        split = annotations.loc[annotations["filename"] == name, "set_name"].item()
        with Image.open(item["source_image"]) as image:
            size = release_size(*image.size, max_side=args.max_side)
        print(f"{name} [{split}] <- {Path(item['source_image']).name} -> {size[0]}x{size[1]}")
    if args.dry_run:
        return

    records = annotations.set_index("filename")
    for item in plan:
        name = item["filename"]
        split = records.loc[name, "set_name"]
        size = convert_image(item["source_image"], root / "images" / name, max_side=args.max_side)
        records.loc[name] = pd.Series(annotation_record(name, item["html"], split, size)).drop("filename")
        if item.get("qa"):
            qa[name] = item["qa"]
        else:
            qa.pop(name, None)

    # width/height always come from the released files (v1.0 had the two columns swapped).
    for name in records.index:
        with Image.open(root / "images" / name) as image:
            records.loc[name, "width"], records.loc[name, "height"] = image.size

    stats = write_release_metadata(root, records.reset_index(), qa)
    print(f"Replaced {len(plan)} samples; release now has {stats['num_tables']} tables, {stats['qa_pairs']} QA pairs")
    for problem in check_release(root):
        print("WARNING:", problem)


if __name__ == "__main__":
    main()
