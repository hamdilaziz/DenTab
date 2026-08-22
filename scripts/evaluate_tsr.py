#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from dentab.io import save_json
from dentab.metrics import evaluate_tsr


def main():
    parser = argparse.ArgumentParser(description="Evaluate DenTab TSR predictions")
    parser.add_argument("--annotations", required=True)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--model")
    parser.add_argument("--output", help="Optional JSON report path")
    parser.add_argument("--no-grits", action="store_true", help="Skip GriTS-Top")
    args = parser.parse_args()
    report = evaluate_tsr(
        args.annotations,
        args.predictions,
        args.model,
        include_grits=not args.no_grits,
    )
    summary = {"num_samples": report["num_samples"], "metrics": report["metrics"]}
    print(json.dumps(summary, indent=2))
    if args.output:
        save_json(Path(args.output), report)


if __name__ == "__main__":
    main()
