#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json

from dentab.metrics import evaluate_tqa


def main():
    parser = argparse.ArgumentParser(description="Evaluate DenTab TableVQA predictions")
    parser.add_argument("--labels", required=True)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--model", help="Model key when predictions are nested by model ID")
    args = parser.parse_args()
    print(json.dumps(evaluate_tqa(args.labels, args.predictions, args.model), indent=2))


if __name__ == "__main__":
    main()
