from __future__ import annotations

import json

from .core import ALL_CATEGORIES

ROUTE_SYSTEM = (
    "You classify table QA questions.\n"
    "Choose EXACTLY ONE category label per question.\n"
    "Return ONLY valid JSON with schema:\n"
    '{"categories": ["label_for_q1", "label_for_q2", ...]}\n'
    "No extra text.\n"
)

PLAN_SYSTEM = (
    "You write executable programs to answer questions about a table.\n"
    "You will be given TABLE_JSON (headers + rows with row_role).\n"
    "Return ONLY valid JSON.\n\n"
    "IMPORTANT RULES:\n"
    "- Use ONLY ops from the DSL list below.\n"
    "- Use ONLY header strings that appear EXACTLY in TABLE_JSON.headers.\n"
    "- Put context ops FIRST (EXCLUDE_ROLES / KEEP_ROLES / FILTER_EQ / SORT), then terminal ops.\n"
    '- For non-total computations, exclude totals: EXCLUDE_ROLES(["total","subtotal"]).\n'
    '- For TOTAL questions, use KEEP_ROLES(["total","subtotal"]) and then KTH_ROW.\n'
    '- For ARGMAX returning a column, use return="col:<header>".\n'
    "- Return ONLY JSON (no markdown, no explanation).\n\n"
    "DSL ops:\n"
    '- EXCLUDE_ROLES: {"op":"EXCLUDE_ROLES","roles":[...]}\n'
    '- KEEP_ROLES:    {"op":"KEEP_ROLES","roles":[...]}\n'
    '- FILTER_EQ:     {"op":"FILTER_EQ","col":"<header>","value":"<string>"}\n'
    '- SORT:          {"op":"SORT","col":"<header>","order":"asc|desc","numeric":true|false}\n'
    '- LOOKUP:        {"op":"LOOKUP","key_col":"<header>","key_value":"<string>","target_col":"<header>","mode":"first|all","empty_to_na":true|false}\n'
    '- KTH_ROW:       {"op":"KTH_ROW","k":1|"last","target_col":"<header>","data_only":true|false}\n'
    '- SUM:           {"op":"SUM","col":"<header>"}\n'
    '- COUNT:         {"op":"COUNT","col":"<header>","value":"<string>"}\n'
    '- ARGMAX:        {"op":"ARGMAX","col":"<header>","return":"row_index"|"col:<header>","all_ties":true|false}\n'
    '- DIFF:          {"op":"DIFF","a":{...},"b":{...}}\n\n'
    'Return ONLY JSON with schema: {"programs":[{"qid":1,"ops":[...]}, ...]}.\n'
)

REPAIR_SYSTEM = (
    "You repair an invalid DSL program for a table question.\n"
    'Return ONLY valid JSON: {"qid":<int>,"ops":[...]}\n'
    "No extra text.\n"
)


def route_user(questions, allowed=None):
    allowed = allowed or ALL_CATEGORIES
    lines = ["Allowed categories:", ", ".join(str(x) for x in allowed), "", "Questions:"]
    lines.extend(f"Q{i}: {q}" for i, q in enumerate(questions, 1))
    lines.extend(["", 'Return ONLY JSON: {"categories": [..]} (same order).'])
    return "\n".join(lines)


def plan_user(table_json, questions, categories):
    lines = [
        "TABLE_JSON:",
        json.dumps(table_json, ensure_ascii=False),
        "",
        "CATEGORY_HINTS:",
        json.dumps(categories, ensure_ascii=False),
        "",
        "Questions:",
    ]
    lines.extend(f"Q{i}: {q}" for i, q in enumerate(questions, 1))
    lines.extend(["", 'Return ONLY JSON: {"programs":[...]} (qid is 1-based).'])
    return "\n".join(lines)


def repair_user(table_json, qid, question, error, category):
    return "\n".join(
        [
            "TABLE_JSON:",
            json.dumps(table_json, ensure_ascii=False),
            "",
            f"QID: {qid}",
            f"CATEGORY: {category}",
            f"QUESTION: {question}",
            f"ERROR: {error}",
            "",
            'Return ONLY JSON: {"qid":...,"ops":[...]}',
        ]
    )
