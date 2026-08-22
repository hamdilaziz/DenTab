from __future__ import annotations

import json
import re


def extract_first_json_object(text):
    """Extract the first JSON object from a model response."""
    if not text:
        return None

    source = str(text).strip().replace("```json", "```").replace("```", "").strip()
    try:
        obj = json.loads(source)
        return obj if isinstance(obj, dict) else None
    except Exception:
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
            except Exception:
                return None
    return None


def parse_answers(text, count: int):
    """Parse the ordered answer list, with a line-based fallback."""
    obj = extract_first_json_object(text)
    if obj and isinstance(obj.get("answers"), list):
        answers = [str(value).strip() for value in obj["answers"]]
    else:
        answers = [
            re.sub(
                r"^(?:answer\s*)?(?:[QqAa]?\d+[:.)]\s*|-\s*)",
                "",
                line.strip(),
            )
            for line in str(text or "").splitlines()
            if line.strip()
        ]
    return (answers + [""] * count)[:count]
