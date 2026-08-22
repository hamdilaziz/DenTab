from __future__ import annotations

import time
from pathlib import Path

from PIL import Image

from ..html_utils import sanitize_table_html
from ..io import env_metadata, image_paths, load_json, save_json
from ..prompts import TSR_SYSTEM_PROMPT, TSR_USER_PROMPT


def run_tsr(backend, image_dir, output_dir, resume: bool = True, max_new_tokens: int = 4096):
    """Run TSR over every image in a directory and save raw + sanitized outputs."""
    paths = image_paths(image_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    pred_path = output_dir / "predictions.json"
    raw_path = output_dir / "raw.json"
    meta_path = output_dir / "meta.json"
    predictions = load_json(pred_path, {})
    raw_outputs = load_json(raw_path, {})
    model_predictions = predictions.setdefault(backend.model_id, {})
    model_raw = raw_outputs.setdefault(backend.model_id, {})

    started = time.time()
    processed = 0
    for path in paths:
        if resume and path.name in model_predictions:
            continue
        try:
            with Image.open(path) as image:
                text = backend.generate_image(
                    image.convert("RGB"),
                    TSR_SYSTEM_PROMPT,
                    TSR_USER_PROMPT,
                    max_new_tokens,
                )
            html = sanitize_table_html(text)
        except Exception as exc:
            text = f"[ERROR] {exc!r}"
            html = ""

        model_raw[path.name] = text
        model_predictions[path.name] = html
        processed += 1
        if processed % 10 == 0:
            save_json(pred_path, predictions)
            save_json(raw_path, raw_outputs)

    save_json(pred_path, predictions)
    save_json(raw_path, raw_outputs)
    save_json(
        meta_path,
        {
            "model": backend.model_id,
            "images": len(paths),
            "processed": processed,
            "elapsed_seconds": time.time() - started,
            "environment": env_metadata(),
        },
    )
    return model_predictions
