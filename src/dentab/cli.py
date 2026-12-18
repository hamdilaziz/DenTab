"""Unified ``dentab`` command line.

Examples::

    dentab tsr        --backend vllm --model Qwen/Qwen3-VL-8B-Instruct --images data/images
    dentab tqa        --backend vllm --model Qwen/Qwen3-VL-8B-Instruct --images data/images --qa data/qa_labels.json
    dentab oracle-tqa --backend hf --model google/gemma-3-12b-it --annotations data/test.csv --qa data/qa_labels.json
    dentab robustness --backend vllm --model Qwen/Qwen3-VL-8B-Instruct --images data/images
    dentab router     --backend vllm --model Qwen/Qwen3-VL-8B-Instruct --source html --annotations data/test.csv --qa data/qa_labels.json
    dentab eval-tsr   --annotations data/test.csv --predictions outputs/tsr/predictions.json
    dentab eval-tqa   --labels data/qa_labels.json --predictions outputs/tqa/predictions.json
    dentab validate   data/annotations.csv
    dentab check-release data/
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

BACKENDS = ["vllm", "hf"]


# --------------------------------------------------------------------------- helpers
def _add_backend(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--backend", choices=BACKENDS, required=True, help="Inference runtime")
    parser.add_argument("--model", required=True, help="Hugging Face model ID")


def _add_resume(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--no-resume", action="store_true", help="Recompute samples already in the output")


def _with_backend(args, fn):
    from .backends import create_backend

    backend = create_backend(args.backend, args.model)
    try:
        return fn(backend)
    finally:
        backend.close()


# --------------------------------------------------------------------------- inference
def cmd_tsr(args) -> None:
    from .tasks.tsr import run_tsr

    _with_backend(
        args,
        lambda b: run_tsr(b, args.images, args.output, resume=not args.no_resume, max_new_tokens=args.max_new_tokens),
    )


def cmd_tqa(args) -> None:
    from .tasks.tqa import run_image_tqa

    _with_backend(
        args,
        lambda b: run_image_tqa(
            b, args.images, args.qa, args.output, resume=not args.no_resume, max_new_tokens=args.max_new_tokens
        ),
    )


def cmd_oracle_tqa(args) -> None:
    from .tasks.tqa import run_oracle_tqa

    _with_backend(
        args,
        lambda b: run_oracle_tqa(
            b, args.annotations, args.qa, args.output, resume=not args.no_resume, max_new_tokens=args.max_new_tokens
        ),
    )


def cmd_robustness(args) -> None:
    from .tasks.robustness import run_robustness

    _with_backend(
        args,
        lambda b: run_robustness(b, args.images, args.output, seed=args.seed, max_new_tokens=args.max_new_tokens),
    )


def cmd_router(args) -> None:
    import pandas as pd
    import yaml
    from PIL import Image

    from .io import load_json, save_json
    from .router import run_router_on_html, run_router_on_image

    if args.source == "image" and not args.images:
        raise SystemExit("--images is required for --source image")
    if args.source == "html" and not args.annotations:
        raise SystemExit("--annotations is required for --source html")

    config = {}
    if args.config and Path(args.config).exists():
        config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8")) or {}
    qa = load_json(args.qa, {})
    annotations = pd.read_csv(args.annotations).set_index("filename") if args.source == "html" else None
    output = {} if args.no_resume else load_json(args.output, {})

    def run(backend):
        from tqdm import tqdm

        todo = [name for name in qa if name not in output]
        for filename in tqdm(todo, desc="router"):
            payload = qa[filename]
            questions = payload.get("questions", [])
            supported = payload.get("supported_categories") or None
            if args.source == "html":
                if filename not in annotations.index:
                    raise KeyError(f"{filename!r} is missing from {args.annotations}")
                html = str(annotations.loc[filename, "html"])
                output[filename] = run_router_on_html(backend, html, questions, supported, config)
            else:
                with Image.open(Path(args.images) / filename) as image:
                    output[filename] = run_router_on_image(backend, image.convert("RGB"), questions, supported, config)
            save_json(args.output, output)

    _with_backend(args, run)


# --------------------------------------------------------------------------- evaluation
def cmd_eval_tsr(args) -> None:
    from .io import save_json
    from .metrics import evaluate_tsr

    report = evaluate_tsr(args.annotations, args.predictions, args.model, include_grits=not args.no_grits)
    print(json.dumps({k: report[k] for k in ("num_samples", "num_missing", "metrics")}, indent=2))
    if report["num_missing"]:
        print(f"WARNING: {report['num_missing']} tables have no prediction and were scored as empty", file=sys.stderr)
    if args.output:
        save_json(args.output, report)


def cmd_eval_tqa(args) -> None:
    from .metrics import evaluate_tqa

    report = evaluate_tqa(args.labels, args.predictions, args.model)
    print(json.dumps(report, indent=2))
    if args.output:
        from .io import save_json

        save_json(args.output, report)


def cmd_eval_robustness(args) -> None:
    from .metrics import evaluate_tsr

    root = Path(args.predictions_dir)
    results = {}
    for path in sorted(root.glob("predictions__*.json")):
        key = path.stem.removeprefix("predictions__")
        results[key] = evaluate_tsr(args.annotations, path, args.model, include_grits=not args.no_grits)["metrics"]
    out = root / args.output
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


def cmd_validate(args) -> None:
    import pandas as pd

    from .html_utils import validate_table_html

    annotations = pd.read_csv(args.csv)
    invalid = []
    for row in annotations.itertuples(index=False):
        ok, issues = validate_table_html(row.html)
        if not ok:
            invalid.append((row.filename, issues))
    print(f"{len(annotations) - len(invalid)}/{len(annotations)} annotations valid")
    for filename, issues in invalid[:20]:
        print(f"  {filename}: {'; '.join(issues)}")
    raise SystemExit(1 if invalid else 0)


def cmd_check_release(args) -> None:
    from .release import check_release

    problems = check_release(args.release)
    for problem in problems:
        print(problem)
    print("release OK" if not problems else f"{len(problems)} problem(s) found")
    raise SystemExit(1 if problems else 0)


# --------------------------------------------------------------------------- parser
def build_parser() -> argparse.ArgumentParser:
    from . import __version__

    parser = argparse.ArgumentParser(
        prog="dentab",
        description="DenTab benchmark toolkit: TSR, TableVQA, robustness and the Table Router.",
        epilog="Run `dentab <command> --help` for the options of a command.",
    )
    parser.add_argument("--version", action="version", version=f"dentab {__version__}")
    sub = parser.add_subparsers(dest="command", required=True, metavar="<command>")

    p = sub.add_parser("tsr", help="Table structure recognition from images")
    _add_backend(p)
    p.add_argument("--images", required=True)
    p.add_argument("--output", default="outputs/tsr")
    p.add_argument("--max-new-tokens", type=int, default=4096)
    _add_resume(p)
    p.set_defaults(func=cmd_tsr)

    p = sub.add_parser("tqa", help="Image-based TableVQA")
    _add_backend(p)
    p.add_argument("--images", required=True)
    p.add_argument("--qa", required=True)
    p.add_argument("--output", default="outputs/tqa")
    p.add_argument("--max-new-tokens", type=int, default=1024)
    _add_resume(p)
    p.set_defaults(func=cmd_tqa)

    p = sub.add_parser("oracle-tqa", help="TableVQA from ground-truth HTML")
    _add_backend(p)
    p.add_argument("--annotations", required=True)
    p.add_argument("--qa", required=True)
    p.add_argument("--output", default="outputs/tqa_oracle")
    p.add_argument("--max-new-tokens", type=int, default=512)
    _add_resume(p)
    p.set_defaults(func=cmd_oracle_tqa)

    p = sub.add_parser("robustness", help="TSR under deterministic image degradations")
    _add_backend(p)
    p.add_argument("--images", required=True)
    p.add_argument("--output", default="outputs/robustness")
    p.add_argument("--seed", type=int, default=2025)
    p.add_argument("--max-new-tokens", type=int, default=4096)
    p.set_defaults(func=cmd_robustness)

    p = sub.add_parser("router", help="Table Router from images or ground-truth HTML")
    _add_backend(p)
    p.add_argument("--source", choices=["image", "html"], default="image")
    p.add_argument("--images", help="Image directory (for --source image)")
    p.add_argument("--annotations", help="Annotations CSV (for --source html)")
    p.add_argument("--qa", required=True)
    p.add_argument("--config", default="configs/router.yaml")
    p.add_argument("--output", default="outputs/router.json")
    _add_resume(p)
    p.set_defaults(func=cmd_router)

    p = sub.add_parser("eval-tsr", help="TEDS, S-TEDS, adjacency F1 and GriTS-Top")
    p.add_argument("--annotations", required=True)
    p.add_argument("--predictions", required=True)
    p.add_argument("--model", help="Model key when predictions are nested by model ID")
    p.add_argument("--no-grits", action="store_true")
    p.add_argument("--output", help="Optional JSON report with per-sample scores")
    p.set_defaults(func=cmd_eval_tsr)

    p = sub.add_parser("eval-tqa", help="Exact-match TableVQA accuracy, overall and per category")
    p.add_argument("--labels", required=True)
    p.add_argument("--predictions", required=True)
    p.add_argument("--model", help="Model key when predictions are nested by model ID")
    p.add_argument("--output")
    p.set_defaults(func=cmd_eval_tqa)

    p = sub.add_parser("eval-robustness", help="Evaluate every predictions__*.json of a robustness run")
    p.add_argument("--annotations", required=True)
    p.add_argument("--predictions-dir", required=True)
    p.add_argument("--model")
    p.add_argument("--no-grits", action="store_true")
    p.add_argument("--output", default="robustness_metrics.json")
    p.set_defaults(func=cmd_eval_robustness)

    p = sub.add_parser("validate", help="Check annotations against the strict HTML grammar")
    p.add_argument("csv")
    p.set_defaults(func=cmd_validate)

    p = sub.add_parser("check-release", help="Consistency checks for a release folder")
    p.add_argument("release")
    p.set_defaults(func=cmd_check_release)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
