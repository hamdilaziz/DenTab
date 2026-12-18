from __future__ import annotations

import time
from pathlib import Path

import pandas as pd
from PIL import Image

from ..io import env_metadata, load_json, save_json
from ..parsing import parse_answers
from ..prompts import (
    TQA_HTML_SYSTEM_PROMPT,
    TQA_SYSTEM_PROMPT,
    build_oracle_tqa_prompt,
    build_tqa_user_prompt,
)


def run_image_tqa(
    backend,
    image_dir,
    qa_json,
    output_dir,
    resume: bool = True,
    max_new_tokens: int = 1024,
):
    """Run TableVQA directly from table images."""
    qa = load_json(qa_json, {})
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    pred_path = output_dir / "predictions.json"
    raw_path = output_dir / "raw.json"
    predictions = load_json(pred_path, {})
    raw_outputs = load_json(raw_path, {})
    model_predictions = predictions.setdefault(backend.model_id, {})
    model_raw = raw_outputs.setdefault(backend.model_id, {})

    started = time.time()
    processed = 0
    for filename, payload in qa.items():
        questions = payload.get("questions", [])
        previous = model_predictions.get(filename, {})
        if resume and len(previous.get("answers", [])) == len(questions):
            continue

        try:
            with Image.open(Path(image_dir) / filename) as image:
                text = backend.generate_image(
                    image.convert("RGB"),
                    TQA_SYSTEM_PROMPT,
                    build_tqa_user_prompt(questions),
                    max_new_tokens,
                )
            answers = parse_answers(text, len(questions))
        except Exception as exc:
            text = f"[ERROR] {exc!r}"
            answers = [""] * len(questions)

        model_raw[filename] = text
        model_predictions[filename] = {
            "questions": questions,
            "answers": answers,
            "categories": payload.get("categories", []),
        }
        processed += 1
        if processed % 10 == 0:
            save_json(pred_path, predictions)
            save_json(raw_path, raw_outputs)

    save_json(pred_path, predictions)
    save_json(raw_path, raw_outputs)
    save_json(
        output_dir / "meta.json",
        {
            "model": backend.model_id,
            "processed": processed,
            "elapsed_seconds": time.time() - started,
            "environment": env_metadata(),
        },
    )


def run_oracle_tqa(
    backend,
    annotations_csv,
    qa_json,
    output_dir,
    resume: bool = True,
    max_new_tokens: int = 512,
):
    """Run TableVQA from ground-truth HTML instead of an image."""
    annotations = pd.read_csv(annotations_csv).set_index("filename")
    qa = load_json(qa_json, {})
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    pred_path = output_dir / "predictions.json"
    raw_path = output_dir / "raw.json"
    predictions = load_json(pred_path, {})
    raw_outputs = load_json(raw_path, {})
    model_predictions = predictions.setdefault(backend.model_id, {})
    model_raw = raw_outputs.setdefault(backend.model_id, {})

    started = time.time()
    processed = 0
    for filename, payload in qa.items():
        questions = payload.get("questions", [])
        previous = model_predictions.get(filename, {})
        if resume and len(previous.get("answers", [])) == len(questions):
            continue

        try:
            if filename not in annotations.index:
                raise KeyError(f"{filename!r} is missing from {annotations_csv}")
            text = backend.generate_text(
                TQA_HTML_SYSTEM_PROMPT,
                build_oracle_tqa_prompt(str(annotations.loc[filename, "html"]), questions),
                max_new_tokens,
            )
            answers = parse_answers(text, len(questions))
        except Exception as exc:
            text = f"[ERROR] {exc!r}"
            answers = [""] * len(questions)

        model_raw[filename] = text
        model_predictions[filename] = {
            "questions": questions,
            "answers": answers,
            "categories": payload.get("categories", []),
        }
        processed += 1
        if processed % 10 == 0:
            save_json(pred_path, predictions)
            save_json(raw_path, raw_outputs)

    save_json(pred_path, predictions)
    save_json(raw_path, raw_outputs)
    save_json(
        output_dir / "meta.json",
        {
            "model": backend.model_id,
            "processed": processed,
            "elapsed_seconds": time.time() - started,
            "environment": env_metadata(),
        },
    )
