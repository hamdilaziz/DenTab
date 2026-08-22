#!/usr/bin/env python3
from __future__ import annotations

import argparse

from dentab.backends import create_backend
from dentab.tasks.robustness import run_robustness


def main():
    parser = argparse.ArgumentParser(description="Run the deterministic DenTab TSR robustness suite")
    parser.add_argument("--backend", choices=["vllm", "hf"], required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--images", required=True)
    parser.add_argument("--output", default="outputs/robustness")
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--max-new-tokens", type=int, default=4096)
    args = parser.parse_args()

    backend = create_backend(args.backend, args.model)
    try:
        run_robustness(
            backend,
            args.images,
            args.output,
            seed=args.seed,
            max_new_tokens=args.max_new_tokens,
        )
    finally:
        backend.close()


if __name__ == "__main__":
    main()
