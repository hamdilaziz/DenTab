from __future__ import annotations

import json
import platform
import random
import sys
from pathlib import Path

import numpy as np


def load_json(path, default=None):
    path = Path(path)
    if not path.exists():
        return {} if default is None else default
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path, obj) -> None:
    """Atomically write UTF-8 JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def select_model_predictions(predictions: dict, model_id: str | None, is_entry) -> dict:
    """Unwrap runner output nested as ``{model_id: {filename: prediction}}``.

    ``is_entry(value)`` tells whether a value is already a per-file prediction. Flat
    predictions are returned unchanged. Nested predictions are unwrapped with ``model_id``,
    or automatically when they contain a single model; otherwise a ``ValueError`` names
    the available models instead of silently scoring every sample as wrong.
    """
    predictions = predictions or {}
    if model_id is not None and isinstance(predictions.get(model_id), dict):
        return predictions[model_id]
    nested = [k for k, v in predictions.items() if isinstance(v, dict) and not is_entry(v)]
    if not nested:
        return predictions
    if model_id is not None:
        raise ValueError(f"model {model_id!r} not found; available: {sorted(nested)}")
    if len(nested) == 1 and len(nested) == len(predictions):
        return predictions[nested[0]]
    raise ValueError(f"predictions contain several models, pass --model: {sorted(nested)}")


def image_paths(directory):
    extensions = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}
    return sorted(path for path in Path(directory).iterdir() if path.is_file() and path.suffix.lower() in extensions)


def set_seed(seed: int = 2025) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def env_metadata():
    out = {"python": sys.version.split()[0], "platform": platform.platform()}
    try:
        import torch

        out.update(
            {
                "torch": torch.__version__,
                "cuda": bool(torch.cuda.is_available()),
                "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            }
        )
    except ImportError:
        pass
    return out
