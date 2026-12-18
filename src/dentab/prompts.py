from __future__ import annotations

from collections.abc import Sequence

TSR_SYSTEM_PROMPT = (
    "You are a vision model that performs TABLE STRUCTURE RECOGNITION (TSR).\n"
    "Given a document image, you must locate the main tabular region and convert it "
    "into a clean HTML table that encodes the structure of rows, columns, and merged cells.\n\n"
    "STRICT OUTPUT FORMAT:\n"
    "- Output EXACTLY one HTML fragment: a single <table>...</table> element.\n"
    "- Allowed tags: <table>, <thead>, <tbody>, <tr>, <td>.\n"
    "- Allowed attributes: colspan, rowspan (positive integers).\n"
    "- Forbidden: <th>, <caption>, <b>, <i>, <strong>, <em>, <span>, <div>, CSS classes, "
    "styles, IDs, HTML comments, or any text outside the <table> element.\n"
    "- DO NOT wrap the table in <html> or <body>.\n"
    "- DO NOT use ``` fences or language names (like ```html).\n\n"
    "STRUCTURAL RULES:\n"
    "- If the first visual row is a single cell spanning the entire table width (a title/banner), "
    "IGNORE that row and start from the true column header row.\n"
    "- Put header row(s) inside <thead>; put all remaining rows inside <tbody>.\n"
    "- Use one <td> per cell; use colspan/rowspan to represent merged cells so that the grid "
    "matches the visual layout of the table.\n"
    "- Preserve the original row and column order. Do NOT reorder columns or rows.\n"
    "- If there is clearly NO table, output: <table></table>\n"
    "- If there is multiple tables, output only the first one.\n\n"
    "CONTENT RULES:\n"
    "- Inside each <td>, transcribe the cell text as printed (including accents and punctuation).\n"
    "- Trim leading and trailing spaces inside cells.\n"
    "- Keep empty cells as <td></td> when they visually exist, to preserve structure.\n"
    "- Never invent rows or columns not supported by the image.\n"
)

TSR_USER_PROMPT = (
    "Identify the main table in the image and return ONLY its structure and cell contents "
    "as a single HTML <table> that follows the strict rules given above."
)

TQA_SYSTEM_PROMPT = (
    "You answer questions about a table in a document image.\n"
    "The image contains a main tabular region. You must read the table and answer "
    "each question precisely.\n\n"
    "REQUIREMENTS:\n"
    "- Base your answers only on the table in the image.\n"
    "- Perform any arithmetic or aggregation that is needed.\n"
    "- Answer concisely: no explanations, no reasoning steps.\n"
    "- You MUST return a single JSON object with the following schema:\n"
    '  {"answers": ["answer_for_question_1", "answer_for_question_2", ...]}\n'
    "- The list must have EXACTLY as many answers as there are questions.\n"
    "- Do NOT add commentary, natural language sentences, or Markdown fences.\n"
)


def build_tqa_user_prompt(questions: Sequence[str]) -> str:
    lines = [
        f"You will be asked {len(questions)} questions about the table in the image.",
        "Answer ALL questions and return ONLY valid JSON with this exact schema:",
        '{"answers": ["answer_for_question_1", "answer_for_question_2", "..."]}',
        "The answers array MUST be in the same order as the questions.",
        "",
        "Questions:",
    ]
    lines.extend(f"Q{i}: {q}" for i, q in enumerate(questions, start=1))
    lines.extend(["", "Return only a JSON object with an 'answers' array. No extra text."])
    return "\n".join(lines)


TQA_HTML_SYSTEM_PROMPT = (
    "You answer questions about a table.\n"
    "You are given the FULL table as HTML (ground-truth transcription).\n\n"
    "REQUIREMENTS:\n"
    "- Base your answers ONLY on the provided HTML table.\n"
    "- Perform any arithmetic or aggregation needed (sums, conditional sums, differences, counts, argmax).\n"
    "- Answer concisely: no explanations, no reasoning steps.\n"
    "- Return a single JSON object with schema:\n"
    '  {"answers": ["a1", "a2", ...]}\n'
    "- The list MUST have EXACTLY as many answers as there are questions.\n"
    "- Do NOT add extra text, markdown, or commentary.\n"
)


def compact_html(html: str, max_chars: int = 25_000) -> str:
    import re

    if not html:
        return ""
    return re.sub(r"\s+", " ", str(html)).strip()[:max_chars]


def build_oracle_tqa_prompt(table_html: str, questions: Sequence[str]) -> str:
    """User prompt of the oracle-HTML TableVQA experiment (ground-truth HTML as input)."""
    import re

    html = re.sub(r">\s+<", "><", re.sub(r"\s+", " ", str(table_html or "").strip()))
    lines = [
        f"You will be asked {len(questions)} questions about the table.\n"
        "Use ONLY the provided HTML table.\n"
        "Return ONLY valid JSON:\n"
        '{"answers": ["answer_for_question_1", "answer_for_question_2", "..."]}\n'
        "The answers array MUST be in the same order as the questions.\n",
        "\nHTML_TABLE:",
        html,
        "\nQuestions:",
    ]
    lines.extend(f"Q{i}: {q}" for i, q in enumerate(questions, start=1))
    lines.append("\nReturn only a JSON object with an 'answers' array. No extra text, no Markdown, no explanations.")
    return "\n".join(lines)


def build_tqa_html_prompt(table_html: str, questions: Sequence[str]) -> str:
    """Baseline prompt of the Table Router when it reads ground-truth HTML."""
    lines = ["TABLE_HTML:", compact_html(table_html), "", "Questions:"]
    lines.extend(f"Q{i}: {q}" for i, q in enumerate(questions, start=1))
    lines.extend(["", 'Return ONLY JSON: {"answers": [..]} (same order).'])
    return "\n".join(lines)
