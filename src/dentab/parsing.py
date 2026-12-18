"""Parsing of model outputs for TableVQA."""

from __future__ import annotations

import json
import re

_LINE_PREFIX = re.compile(r"^(?:answer\s*)?(?:[QqAa]\d+[:.)]\s*|\d+[:.)]\s*|-\s*)")


def _strip_fences(text) -> str:
    return str(text or "").strip().replace("```json", "```").replace("```", "").strip()


def extract_first_json_object(text):
    """Extract the first JSON object from a model response (``None`` if there is none)."""
    source = _strip_fences(text)
    if not source:
        return None
    try:
        obj = json.loads(source)
        return obj if isinstance(obj, dict) else None
    except ValueError:
        pass

    start = source.find("{")
    if start < 0:
        return None
    depth = 0
    for index, char in enumerate(source[start:], start):
        depth += (char == "{") - (char == "}")
        if depth == 0:
            try:
                obj = json.loads(source[start : index + 1])
                return obj if isinstance(obj, dict) else None
            except ValueError:
                return None
    return None


def parse_answers(text, count: int) -> list[str]:
    """Parse the ordered answer list; always returns exactly ``count`` strings.

    Priority (as in the paper's runners): a JSON object with an ``answers`` list (the span
    from the first ``{`` to the last ``}``), then a bare JSON list, then one answer per line.
    """
    source = _strip_fences(text)
    answers = None
    if source:
        start, end = source.find("{"), source.rfind("}")
        candidates = [source[start : end + 1]] if 0 <= start < end else []
        obj = extract_first_json_object(source)
        for candidate in [*candidates, source]:
            try:
                parsed = json.loads(candidate)
            except ValueError:
                continue
            if isinstance(parsed, dict) and isinstance(parsed.get("answers"), list):
                answers = parsed["answers"]
            elif isinstance(parsed, list):
                answers = parsed
            if answers is not None:
                break
        if answers is None and obj and isinstance(obj.get("answers"), list):
            answers = obj["answers"]
    if answers is None:
        answers = [_LINE_PREFIX.sub("", line.strip()) for line in source.splitlines() if line.strip()]
    answers = [str(value).strip() for value in answers]
    return (answers + [""] * count)[:count]
