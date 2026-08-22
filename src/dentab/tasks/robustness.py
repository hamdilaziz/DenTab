from __future__ import annotations

import time
from pathlib import Path

from PIL import Image

from ..degradations import DEGRADATION_SUITE, apply_degradation, degradation_key, deterministic_rng
from ..html_utils import sanitize_table_html
from ..io import env_metadata, image_paths, load_json, save_json
from ..prompts import TSR_SYSTEM_PROMPT, TSR_USER_PROMPT


def run_robustness(backend, image_dir, output_dir, seed=2025, max_new_tokens=4096):
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    paths = image_paths(image_dir)
    started = time.time()
    timings = {}

    for spec in DEGRADATION_SUITE:
        for level in spec["levels"]:
            key = degradation_key(spec["name"], level)
            pred_path = output / f"predictions__{key}.json"
            raw_path = output / f"raw__{key}.json"
            predictions = load_json(pred_path, {})
            raw = load_json(raw_path, {})
            model_predictions = predictions.setdefault(backend.model_id, {})
            model_raw = raw.setdefault(backend.model_id, {})
            t0 = time.time()
            processed = 0

            for i, path in enumerate(paths, 1):
                if path.name in model_predictions:
                    continue
                try:
                    with Image.open(path) as image:
                        rng = deterministic_rng(seed, path.name, key)
                        degraded = apply_degradation(image, spec["name"], level, rng)
                        text = backend.generate_image(
                            degraded,
                            TSR_SYSTEM_PROMPT,
                            TSR_USER_PROMPT,
                            max_new_tokens,
                        )
                    prediction = sanitize_table_html(text)
                except Exception as exc:
                    text = f"[ERROR] {exc!r}"
                    prediction = ""
                model_predictions[path.name] = prediction
                model_raw[path.name] = text
                processed += 1
                if i % 10 == 0:
                    save_json(pred_path, predictions)
                    save_json(raw_path, raw)

            save_json(pred_path, predictions)
            save_json(raw_path, raw)
            timings[key] = {"processed": processed, "elapsed_seconds": time.time() - t0}

    save_json(
        output / "meta.json",
        {
            "model": backend.model_id,
            "seed": seed,
            "images": len(paths),
            "degradation_suite": DEGRADATION_SUITE,
            "timings": timings,
            "elapsed_seconds": time.time() - started,
            "environment": env_metadata(),
        },
    )
