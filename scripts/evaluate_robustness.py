#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from dentab.metrics import evaluate_tsr


def main():
    parser = argparse.ArgumentParser(description="Evaluate all DenTab robustness prediction files")
    parser.add_argument("--annotations", required=True)
    parser.add_argument("--predictions-dir", required=True)
    parser.add_argument("--model")
    parser.add_argument("--no-grits", action="store_true")
    parser.add_argument("--output", default="robustness_metrics.json")
    args = parser.parse_args()

    root = Path(args.predictions_dir)
    results = {}
    for path in sorted(root.glob("predictions__*.json")):
        key = path.stem.removeprefix("predictions__")
        report = evaluate_tsr(
            args.annotations,
            path,
            args.model,
            include_grits=not args.no_grits,
        )
        results[key] = report["metrics"]
    out = root / args.output
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
