#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import yaml
from PIL import Image

from dentab.backends import create_backend
from dentab.io import load_json, save_json
from dentab.router import run_router_on_html, run_router_on_image


def main():
    parser = argparse.ArgumentParser(description="Run the DenTab Table Router from images or oracle HTML")
    parser.add_argument("--backend", choices=["vllm", "hf"], required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--source", choices=["image", "html"], default="image")
    parser.add_argument("--images", help="Image directory; required for --source image")
    parser.add_argument("--annotations", help="Annotations CSV; required for --source html")
    parser.add_argument("--qa", required=True, help="DenTab QA JSON")
    parser.add_argument("--config", default="configs/router.yaml", help="Router YAML configuration")
    parser.add_argument("--output", default="outputs/router.json")
    args = parser.parse_args()

    if args.source == "image" and not args.images:
        parser.error("--images is required for --source image")
    if args.source == "html" and not args.annotations:
        parser.error("--annotations is required for --source html")

    config = {}
    config_path = Path(args.config)
    if config_path.exists():
        config = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}

    qa = load_json(args.qa, {})
    annotations = pd.read_csv(args.annotations).set_index("filename") if args.source == "html" else None
    backend = create_backend(args.backend, args.model)
    output = {}
    try:
        for filename, payload in qa.items():
            questions = payload.get("questions", [])
            supported = payload.get("supported_categories") or None
            if args.source == "html":
                if filename not in annotations.index:
                    raise KeyError(f"{filename!r} is missing from {args.annotations}")
                output[filename] = run_router_on_html(
                    backend,
                    str(annotations.loc[filename, "html"]),
                    questions,
                    supported,
                    config,
                )
            else:
                image_path = Path(args.images) / filename
                with Image.open(image_path) as image:
                    output[filename] = run_router_on_image(
                        backend,
                        image.convert("RGB"),
                        questions,
                        supported,
                        config,
                    )
            save_json(args.output, output)
    finally:
        backend.close()


if __name__ == "__main__":
    main()
