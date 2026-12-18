from __future__ import annotations

import json
import re
from collections import defaultdict

from ..io import select_model_predictions


def normalize_answer(value) -> str:
    """Exact-match normalization used in the paper.

    Lowercases, collapses whitespace, drops currency symbols and removes spaces before
    ``,``/``.``. Numbers are otherwise compared as text (``"12,50"`` != ``"12.50"``).
    """
    text = str(value if value is not None else "").replace("\u00a0", " ").lower()
    text = text.replace("€", "").replace("$", "").replace("£", "")
    text = re.sub(r"\s+", " ", text).strip()
    return text.replace(" ,", ",").replace(" .", ".")


def _read_json(value):
    if isinstance(value, (str, bytes)):
        with open(value, encoding="utf-8") as handle:
            return json.load(handle)
    return value


def evaluate_tqa(labels, predictions, model_id=None):
    """Compute exact-match accuracy overall and per QA category."""
    labels = _read_json(labels)
    predictions = select_model_predictions(
        _read_json(predictions),
        model_id,
        is_entry=lambda value: isinstance(value, dict) and "answers" in value,
    )

    total = 0
    correct = 0
    by_category = defaultdict(lambda: [0, 0])

    for filename, payload in labels.items():
        gold_answers = payload.get("answers", [])
        categories = payload.get("categories", [])
        predicted_answers = (predictions.get(filename, {}) or {}).get("answers", [])

        for index, gold in enumerate(gold_answers):
            category = categories[index] if index < len(categories) else "unknown"
            predicted = predicted_answers[index] if index < len(predicted_answers) else ""
            is_correct = normalize_answer(gold) == normalize_answer(predicted)
            total += 1
            correct += int(is_correct)
            by_category[category][0] += int(is_correct)
            by_category[category][1] += 1

    return {
        "accuracy": correct / total if total else 0.0,
        "correct": correct,
        "total": total,
        "by_category": {
            category: {
                "accuracy": category_correct / category_total if category_total else 0.0,
                "correct": category_correct,
                "total": category_total,
            }
            for category, (category_correct, category_total) in sorted(by_category.items())
        },
    }
