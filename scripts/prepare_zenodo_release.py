#!/usr/bin/env python3
"""Build the public DenTab release folder from the private source data.

This is the only script that needs the original (private) filenames. It

* assigns neutral IDs ``table_0001.png`` … (train first, then test, each sorted by source name),
* converts every image to RGB PNG, downscaling with Lanczos so that the longest side is at
  most 2048 px (smaller images keep their native resolution),
* takes ``width``/``height`` from the written image and ``rows``/``cols``/``spanning_cells``
  from the HTML, so the metadata always matches the files,
* rewrites the QA keys, and writes statistics, the category summary and ``SHA256SUMS.txt``.

The private mapping (source filename -> public filename) is written to ``--mapping-output``
and must never be uploaded.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from dentab.release import MAX_SIDE, annotation_record, check_release, convert_image, write_release_metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--annotations", required=True, help="CSV with filename, html, set_name (source names)")
    parser.add_argument("--qa", required=True, help="QA JSON keyed by source filename")
    parser.add_argument("--images", required=True, help="Directory with the source images")
    parser.add_argument("--output", required=True, help="Release folder to create")
    parser.add_argument("--mapping-output", required=True, help="PRIVATE CSV mapping source -> public names")
    parser.add_argument("--max-side", type=int, default=MAX_SIDE)
    args = parser.parse_args()

    out = Path(args.output)
    (out / "images").mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.annotations)
    df["_order"] = df["set_name"].map({"train": 0, "test": 1}).fillna(9)
    df = df.sort_values(["_order", "filename"], kind="stable").reset_index(drop=True)
    df["release_filename"] = [f"table_{i:04d}.png" for i in range(1, len(df) + 1)]
    mapping = dict(zip(df["filename"], df["release_filename"], strict=True))

    mapping_path = Path(args.mapping_output)
    mapping_path.parent.mkdir(parents=True, exist_ok=True)
    df[["filename", "release_filename", "set_name"]].rename(columns={"filename": "original_filename"}).to_csv(
        mapping_path, index=False
    )

    records = []
    for row in tqdm(df.itertuples(index=False), total=len(df), desc="images"):
        src = Path(args.images) / row.filename
        if not src.exists():
            raise FileNotFoundError(src)
        size = convert_image(src, out / "images" / row.release_filename, max_side=args.max_side)
        records.append(annotation_record(row.release_filename, row.html, row.set_name, size))

    qa = json.loads(Path(args.qa).read_text(encoding="utf-8"))
    public_qa = {mapping[name]: payload for name, payload in qa.items()}
    stats = write_release_metadata(out, pd.DataFrame(records), public_qa)

    problems = check_release(out)
    print(f"Prepared {stats['num_tables']} images and {stats['qa_pairs']} QA pairs in {out}")
    for problem in problems:
        print("WARNING:", problem)


if __name__ == "__main__":
    main()
