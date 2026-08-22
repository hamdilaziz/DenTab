#!/usr/bin/env python3
from __future__ import annotations

import argparse

from dentab.backends import create_backend
from dentab.tasks.tqa import run_image_tqa


def main():
    parser = argparse.ArgumentParser(description="Run image-based DenTab TableVQA")
    parser.add_argument("--backend", choices=["vllm", "hf"], required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--images", required=True)
    parser.add_argument("--qa", required=True)
    parser.add_argument("--output", default="outputs/tqa")
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--no-resume", action="store_true", help="Recompute completed samples")
    args = parser.parse_args()

    backend = create_backend(args.backend, args.model)
    try:
        run_image_tqa(
            backend,
            args.images,
            args.qa,
            args.output,
            resume=not args.no_resume,
            max_new_tokens=args.max_new_tokens,
        )
    finally:
        backend.close()


if __name__ == "__main__":
    main()
