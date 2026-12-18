#!/usr/bin/env python3
"""Regenerate the dataset figures used in the README (requires ``pip install -e '.[dev]'``)."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ACCENT = "#0e7490"


def bar(data: dict, title: str, path: Path, horizontal: bool = False) -> None:
    fig, ax = plt.subplots(figsize=(9, 4.8))
    labels, values = list(data), list(data.values())
    if horizontal:
        ax.barh(labels, values, color=ACCENT)
        ax.invert_yaxis()
        ax.set_xlabel("Count")
    else:
        ax.bar(labels, values, color=ACCENT)
        ax.tick_params(axis="x", rotation=35)
        ax.set_ylabel("Count")
    ax.set_title(title, loc="left", fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", required=True)
    parser.add_argument("--qa", required=True)
    parser.add_argument("--output", default="assets/figures")
    args = parser.parse_args()

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.annotations)
    qa = json.loads(Path(args.qa).read_text(encoding="utf-8"))
    categories = Counter(c for payload in qa.values() for c in payload.get("categories", []))
    spans = df["spanning_cells"]

    bar(
        {str(k): int(v) for k, v in df["cols"].value_counts().sort_index().items()},
        "Table width distribution",
        out / "column_distribution.png",
    )
    bar(
        dict(categories.most_common()),
        "TableVQA category distribution",
        out / "qa_categories.png",
        horizontal=True,
    )
    bar(
        {
            "0 spans": int((spans == 0).sum()),
            "1 span": int((spans == 1).sum()),
            "2–3 spans": int(spans.between(2, 3).sum()),
            "4+ spans": int((spans >= 4).sum()),
        },
        "Merged-cell complexity",
        out / "spanning_cells.png",
    )
    print(f"Figures written to {out}")


if __name__ == "__main__":
    main()
