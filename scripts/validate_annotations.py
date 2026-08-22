#!/usr/bin/env python3
from __future__ import annotations

import argparse

import pandas as pd

from dentab.html_utils import validate_table_html


def main():
    parser = argparse.ArgumentParser(description="Validate strict DenTab HTML annotations")
    parser.add_argument("csv", help="Annotations CSV")
    args = parser.parse_args()

    annotations = pd.read_csv(args.csv)
    invalid = []
    for _, row in annotations.iterrows():
        valid, issues = validate_table_html(row["html"])
        if not valid:
            invalid.append((row["filename"], issues))

    print(f"{len(annotations) - len(invalid)}/{len(annotations)} annotations valid")
    for item in invalid[:20]:
        print(item)
    raise SystemExit(1 if invalid else 0)


if __name__ == "__main__":
    main()
