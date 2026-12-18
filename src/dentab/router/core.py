from __future__ import annotations

import difflib
import json
import re
from collections import Counter
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from typing import Any

from bs4 import BeautifulSoup

TOTAL_TOKENS = {
    "total",
    "totaux",
    "totals",
    "t.t.c",
    "ttc",
    "grand total",
    "sous-total",
    "sous total",
    "subtotal",
    "total général",
    "total general",
}

ROUTER_TARGET_CATEGORIES = {
    "aggregation_sum",
    "aggregation_sum_conditional",
    "consistency_diff_total",
    "count_equals",
    "comparison_argmax",
    "comparison_argmax_rows",
    "total_row_value",
}
ALL_CATEGORIES = [
    "lookup_by_header",
    "lookup_list_by_header",
    "kth_row_value",
    "aggregation_sum",
    "aggregation_sum_conditional",
    "comparison_argmax",
    "comparison_argmax_rows",
    "count_equals",
    "consistency_diff_total",
    "total_row_value",
    "na_from_empty",
    "other",
]

_NA_KW = {"n/a", "na", "empty", "blank", "missing", "vide", "aucun", "none"}
_ARITH_KW_TOTAL = (
    "grand total",
    "total général",
    "total general",
    "total row",
    "ligne total",
    "subtotal row",
    "ligne sous-total",
    "sous-total",
    "subtotal",
    "what is the total",
    "total of",
)
_ARITH_KW_DIFF = ("minus the sum of", "difference", "différence", " moins ")
_ARITH_KW_SUM = ("sum of", "somme", "addition")
_ARITH_KW_WHERE = ("for rows where", "where", "pour les lignes", "où")
_ARITH_KW_COUNT = ("how many rows", "count", "combien")
_ARITH_KW_MAX = ("highest", "maximum", "argmax", "plus élevé", "le plus")
_RETRIEVAL_HINTS = (
    "value in",
    "valeur",
    "in the row where",
    "row where",
    "for the row",
    "pour la ligne",
    "dans la ligne",
    "ligne où",
    "corresponding to",
    "correspondant",
    "under the column",
    "dans la colonne",
    "column",
    "colonne",
)
_ARITH_HINTS = (
    "sum",
    "somme",
    "addition",
    "total of",
    "difference",
    "différence",
    "minus",
    "moins",
    "count",
    "how many",
    "combien",
    "maximum",
    "highest",
    "plus élevé",
    "le plus",
)
_TOTAL_ROW_STRONG = (
    "grand total",
    "total général",
    "total general",
    "total row",
    "ligne total",
    "subtotal row",
    "ligne sous-total",
    "sous-total",
    "subtotal",
)


def clean_text(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value if value is not None else "").replace("\u00a0", " ")).strip()


def norm(value: Any) -> str:
    return re.sub(r"[“”\"'.,:;]", "", clean_text(value).lower()).strip()


def extract_first_json_obj(text: str) -> dict | None:
    if not text:
        return None
    s = str(text).strip()
    try:
        obj = json.loads(s)
        return obj if isinstance(obj, dict) else None
    except Exception:
        pass
    start = s.find("{")
    if start < 0:
        return None
    depth = 0
    for i, ch in enumerate(s[start:], start):
        depth += (ch == "{") - (ch == "}")
        if depth == 0:
            try:
                obj = json.loads(s[start : i + 1])
                return obj if isinstance(obj, dict) else None
            except Exception:
                return None
    return None


def looks_like_retrieval(question: str) -> bool:
    q = norm(question)
    return any(x in q for x in _RETRIEVAL_HINTS) and not any(x in q for x in _ARITH_HINTS)


def total_row_is_explicit(question: str) -> bool:
    q = norm(question)
    return any(x in q for x in _TOTAL_ROW_STRONG)


def veto_arithmetic_router(category: str, question: str) -> bool:
    if category not in ROUTER_TARGET_CATEGORIES:
        return False
    if looks_like_retrieval(question):
        return True
    if category == "total_row_value" and not total_row_is_explicit(question):
        return True
    return False


def _has_keyword(text: str, keywords) -> bool:
    """Whole-word keyword test (``"na"`` must not match inside ``"nature"``)."""
    return any(re.search(rf"(?<!\w){re.escape(norm(k))}(?!\w)", text) for k in keywords)


def heuristic_category(question: str) -> str:
    """Keyword fallback used when the model router is disabled (``use_model_router: false``)."""
    q = norm(question)
    if _has_keyword(q, _NA_KW):
        return "na_from_empty"
    if _has_keyword(q, _ARITH_KW_TOTAL):
        return "total_row_value"
    if _has_keyword(q, _ARITH_KW_DIFF):
        return "consistency_diff_total"
    if _has_keyword(q, _ARITH_KW_SUM):
        if _has_keyword(q, _ARITH_KW_WHERE):
            return "aggregation_sum_conditional"
        return "aggregation_sum"
    if _has_keyword(q, _ARITH_KW_COUNT):
        return "count_equals"
    if _has_keyword(q, _ARITH_KW_MAX):
        if _has_keyword(q, ("rows", "lignes", "quels", "which rows")):
            return "comparison_argmax_rows"
        return "comparison_argmax"
    return "other"


def reconcile_route_categories(model_categories, questions, allowed_categories):
    """Conservative reconciliation helper retained for custom Router configurations."""
    allowed = set(allowed_categories or ALL_CATEGORIES)
    out = []
    for model_cat, question in zip(model_categories, questions, strict=False):
        model_cat = str(model_cat) if str(model_cat) in allowed else "other"
        heuristic = heuristic_category(question)
        if model_cat in ROUTER_TARGET_CATEGORIES and heuristic not in ROUTER_TARGET_CATEGORIES:
            out.append("other")
        elif (
            model_cat not in ROUTER_TARGET_CATEGORIES and heuristic in ROUTER_TARGET_CATEGORIES and heuristic in allowed
        ):
            out.append(heuristic)
        elif (
            model_cat in ROUTER_TARGET_CATEGORIES
            and heuristic in ROUTER_TARGET_CATEGORIES
            and heuristic in allowed
            and heuristic != model_cat
        ):
            out.append(heuristic)
        else:
            out.append(model_cat)
    return out


def _extract_rows(table):
    rows = []
    for tr in table.find_all("tr"):
        row = []
        for td in tr.find_all(["td", "th"]):

            def span(name):
                try:
                    return max(1, int(td.get(name, 1)))
                except Exception:
                    return 1

            row.append({"text": td.get_text(" ", strip=True), "colspan": span("colspan"), "rowspan": span("rowspan")})
        if row:
            rows.append(row)
    return rows


def _modal_cols(raw_rows) -> int:
    counts = [sum(cell["colspan"] for cell in row) for row in raw_rows if row]
    return Counter(counts).most_common(1)[0][0] if counts else 0


def _expand_to_grid(raw_rows, ncols):
    grid = []
    for raw in raw_rows:
        row = [""] * ncols
        col = 0
        for cell in raw:
            text = clean_text(cell["text"])
            for j in range(cell["colspan"]):
                if col + j < ncols:
                    row[col + j] = text
            col += cell["colspan"]
        grid.append(row)
    return grid


def _is_banner_row(row, ncols_modal) -> bool:
    non_empty = [clean_text(x) for x in row if clean_text(x)]
    return bool(row) and len(non_empty) <= 1 and ncols_modal and len(row) == ncols_modal


def _is_description_row(row) -> bool:
    non_empty = [clean_text(x) for x in row if clean_text(x)]
    return len(non_empty) == 1 and len(row) >= 3


def row_role(row) -> str:
    joined = " ".join(clean_text(x).lower() for x in row if clean_text(x))
    if any(token in joined for token in TOTAL_TOKENS):
        return "subtotal" if ("sous" in joined or "subtotal" in joined) else "total"
    return "data"


def html_to_table_json(table_html: str):
    table = BeautifulSoup(table_html or "", "lxml").find("table")
    if not table:
        return {"headers": [], "rows": [], "meta": {"ncols": 0, "total_row_idx_0based": []}}

    raw_rows = _extract_rows(table)
    ncols = _modal_cols(raw_rows)
    if ncols <= 0:
        return {"headers": [], "rows": [], "meta": {"ncols": 0, "total_row_idx_0based": []}}

    filtered = []
    for raw in raw_rows:
        row = _expand_to_grid([raw], ncols)[0]
        if not _is_banner_row(row, ncols):
            filtered.append(raw)
    if not filtered:
        return {"headers": [], "rows": [], "meta": {"ncols": 0, "total_row_idx_0based": []}}

    header_grid = _expand_to_grid([filtered[0]], ncols)[0]
    headers = [clean_text(h) or f"column {i + 1}" for i, h in enumerate(header_grid)]
    data_grid = _expand_to_grid(filtered[1:], ncols) if len(filtered) > 1 else []

    rows = []
    total_indices = []
    for source_idx, row in enumerate(data_grid):
        row = [clean_text(x) for x in row]
        if not any(row) or _is_description_row(row):
            continue
        role = row_role(row)
        if role in {"total", "subtotal"}:
            total_indices.append(source_idx)
        rows.append(
            {
                "row_index": len(rows) + 1,
                "row_role": role,
                "cells": {h: (v or "N/A") for h, v in zip(headers, row, strict=False)},
            }
        )
    return {"headers": headers, "rows": rows, "meta": {"ncols": ncols, "total_row_idx_0based": total_indices}}


def tablejson_to_exec_table(table_json):
    headers = table_json.get("headers") or []
    rows = table_json.get("rows") or []
    return {
        "headers": headers,
        "rows": [[row.get("cells", {}).get(h, "") for h in headers] for row in rows],
        "roles": [row.get("row_role", "data") for row in rows],
        "meta": table_json.get("meta") or {},
    }


def parse_number(cell) -> Decimal | None:
    s = re.sub(r"[^\d.,\-+ ]", "", str(cell or "")).replace(" ", "")
    if not s:
        return None
    try:
        if "," in s and "." in s:
            s = s.replace(".", "").replace(",", ".") if s.rfind(",") > s.rfind(".") else s.replace(",", "")
        elif "," in s:
            s = s.replace(",", ".") if re.search(r",\d{1,2}$", s) else s.replace(",", "")
        return Decimal(s)
    except InvalidOperation:
        return None


def header_to_index(headers, header, allow_fuzzy=False):
    needle = norm(header)
    for i, candidate in enumerate(headers):
        if norm(candidate) == needle:
            return i
    if not allow_fuzzy:
        return None
    for i, candidate in enumerate(headers):
        c = norm(candidate)
        if (needle in c or c in needle) and len(needle) > 3 and len(c) > 3:
            return i
    scores = [
        (difflib.SequenceMatcher(None, needle, norm(candidate)).ratio(), i) for i, candidate in enumerate(headers)
    ]
    scores.sort(reverse=True)
    return scores[0][1] if scores and scores[0][0] >= 0.85 else None


class DSLExecError(Exception):
    pass


def exec_ops(table, ops, *, list_mode=False, strict=True):
    headers = table.get("headers") or []
    rows = table.get("rows") or []
    roles = table.get("roles") or ["data"] * len(rows)
    current = list(range(len(rows)))
    trace = []
    produced = []

    def cell(row_i, col_i):
        if row_i < 0 or row_i >= len(rows):
            raise DSLExecError(f"row out of range: {row_i}")
        return clean_text(rows[row_i][col_i] if col_i < len(rows[row_i]) else "")

    def column(header):
        idx = header_to_index(headers, str(header), allow_fuzzy=not strict)
        if idx is None:
            raise DSLExecError(f"unknown col: {header}")
        return idx

    for step_i, op in enumerate(ops or []):
        if not isinstance(op, dict):
            raise DSLExecError(f"op is not an object at step {step_i}")
        name = str(op.get("op") or "").upper().strip()
        trace.append({"step_i": step_i, "op": name, "ctx_rows_before": len(current), "op_raw": op})

        if name in {"EXCLUDE_ROLES", "KEEP_ROLES"}:
            wanted = {norm(x) for x in (op.get("roles") or [])}
            keep = name == "KEEP_ROLES"
            current = [i for i in current if (norm(roles[i]) in wanted) == keep]
            trace.append({"step_i": step_i, "op": name, "ctx_rows_after": len(current)})
            continue

        if name == "FILTER_EQ":
            c = column(op.get("col"))
            value = norm(op.get("value"))
            matched = [i for i in current if norm(cell(i, c)) == value]
            if not matched and len(value) > 2:
                matched = [i for i in current if value in norm(cell(i, c))]
                trace.append({"step_i": step_i, "op": name, "fallback": "substring_match"})
            current = matched
            continue

        if name == "SORT":
            c = column(op.get("col"))
            reverse = str(op.get("order", "asc")).lower() == "desc"
            numeric = bool(op.get("numeric", False))

            def key(i):
                if numeric:
                    value = parse_number(cell(i, c))
                    return (value is None, value or Decimal(0))
                return norm(cell(i, c))

            current = sorted(current, key=key, reverse=reverse)
            continue

        if name == "LOOKUP":
            key_col = column(op.get("key_col"))
            target_col = column(op.get("target_col"))
            key_value = norm(op.get("key_value"))
            hits = [i for i in current if norm(cell(i, key_col)) == key_value]
            if not hits and len(key_value) > 2:
                hits = [i for i in current if key_value in norm(cell(i, key_col))]
            values = [cell(i, target_col) or ("N/A" if op.get("empty_to_na", True) else "") for i in hits]
            produced.append(", ".join(values) if op.get("mode", "first") == "all" else (values[0] if values else "N/A"))
            continue

        if name == "KTH_ROW":
            pool = current
            if op.get("data_only", True):
                pool = [i for i in pool if norm(roles[i]) == "data"]
            if not pool:
                raise DSLExecError("KTH_ROW no rows")
            k = op.get("k", 1)
            pos = -1 if str(k).lower() == "last" else int(k) - 1
            if pos >= len(pool) or pos < -len(pool):
                raise DSLExecError("KTH_ROW out of range")
            produced.append(cell(pool[pos], column(op.get("target_col"))) or "N/A")
            continue

        if name == "SUM":
            c = column(op.get("col"))
            numbers = [parse_number(cell(i, c)) for i in current]
            numbers = [x for x in numbers if x is not None]
            produced.append(f"{sum(numbers):.2f}".replace(".", ",") if numbers else "0")
            trace.append({"step_i": step_i, "op": name, "numeric_count": len(numbers), "col": str(op.get("col"))})
            continue

        if name in {"COUNT", "COUNT_EQ", "COUNT_EQUALS"}:
            if op.get("col") is None or op.get("value") is None:
                produced.append(str(len(current)))
                trace.append({"step_i": step_i, "op": "COUNT_CTX", "count": len(current)})
            else:
                c = column(op.get("col"))
                value = norm(op.get("value"))
                count = sum(
                    norm(cell(i, c)) == value or (len(value) > 2 and value in norm(cell(i, c))) for i in current
                )
                produced.append(str(count))
                trace.append({"step_i": step_i, "op": name, "count": count, "col": str(op.get("col"))})
            continue

        if name == "ARGMAX":
            c = column(op.get("col"))
            scored = [(parse_number(cell(i, c)), i) for i in current]
            scored = [(score, i) for score, i in scored if score is not None]
            if not scored:
                raise DSLExecError("ARGMAX no numeric values")
            best = max(score for score, _ in scored)
            winners = (
                [i for score, i in scored if score == best]
                if op.get("all_ties", False)
                else [max(scored, key=lambda x: x[0])[1]]
            )
            ret = op.get("return", "row_index")
            trace.append({"step_i": step_i, "op": name, "numeric_count": len(scored), "return": ret})
            if str(ret).startswith("col:"):
                ret_col = column(str(ret).split(":", 1)[1])
                produced.append(", ".join(cell(i, ret_col) or "N/A" for i in winners))
            else:
                produced.append(", ".join(str(i + 1) for i in winners))
            continue

        if name == "DIFF":
            a, b = op.get("a"), op.get("b")
            if not isinstance(a, dict) or not isinstance(b, dict):
                raise DSLExecError("DIFF expects a/b")
            subset = {"headers": headers, "rows": [rows[i] for i in current], "roles": [roles[i] for i in current]}
            av, _ = exec_ops(subset, [a], strict=strict)
            bv, _ = exec_ops(subset, [b], strict=strict)
            da, db = parse_number(av), parse_number(bv)
            if da is None or db is None:
                raise DSLExecError("DIFF non numeric")
            result = (da - db).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
            produced.append(f"{result:.2f}".replace(".", ","))
            continue

        raise DSLExecError(f"unsupported op: {name}")

    if not produced:
        raise DSLExecError("no terminal op")
    return (", ".join(x for x in produced if x) if list_mode else produced[-1]), trace


def extract_quoted_spans(question: str):
    return [clean_text(x) for x in re.findall(r"[“\"]([^”\"]+)[”\"]", question or "")]


def rewrite_where_into_filters(ops):
    out = []
    for op in ops or []:
        if not isinstance(op, dict):
            continue
        if str(op.get("op") or "").upper() == "SUM" and isinstance(op.get("where"), dict):
            where = op["where"]
            out.append({"op": "FILTER_EQ", "col": where.get("col"), "value": where.get("value")})
            out.append({"op": "SUM", "col": op.get("col")})
        else:
            out.append(op)
    return out


def ensure_invariants(category, ops, table_json):
    notes = []
    aliases = {
        "AGGREGATION_SUM": "SUM",
        "AGGREGATION_SUM_CONDITIONAL": "SUM",
        "COUNT_EQUALS": "COUNT",
        "COUNT_EQ": "COUNT",
        "GET_CELL": "KTH_ROW",
    }
    out = []
    for op in ops or []:
        if not isinstance(op, dict):
            continue
        item = dict(op)
        item["op"] = aliases.get(str(item.get("op") or "").upper(), str(item.get("op") or "").upper())
        if item["op"] == "FILTER_EQ" and item.get("value") is not None:
            item["value"] = str(item["value"]).strip()
        out.append(item)
    out = rewrite_where_into_filters(out)

    arithmetic_categories = {
        "aggregation_sum",
        "aggregation_sum_conditional",
        "consistency_diff_total",
        "count_equals",
        "comparison_argmax",
        "comparison_argmax_rows",
    }
    if category == "total_row_value":
        if not any(str(op.get("op")).upper() == "KEEP_ROLES" for op in out):
            out.insert(0, {"op": "KEEP_ROLES", "roles": ["total", "subtotal"]})
            notes.append("Inserted KEEP_ROLES(['total','subtotal'])")
        for op in out:
            if str(op.get("op")).upper() in {"KTH_ROW", "LOOKUP"}:
                op["data_only"] = False
            if str(op.get("op")).upper() == "KTH_ROW" and "k" not in op:
                op["k"] = "last"
        return out, notes

    if category in arithmetic_categories and not any(
        str(op.get("op")).upper() in {"EXCLUDE_ROLES", "KEEP_ROLES"} for op in out
    ):
        out.insert(0, {"op": "EXCLUDE_ROLES", "roles": ["total", "subtotal"]})
        notes.append("Inserted EXCLUDE_ROLES(['total','subtotal'])")
    return out, notes


def deterministic_plan(category: str, question: str, table_json):
    headers = table_json.get("headers") or []
    found_headers = []
    q_norm = norm(question)
    used = set()
    for header in sorted(headers, key=len, reverse=True):
        h_norm = norm(header)
        if len(h_norm) >= 3 and h_norm in q_norm:
            idx = headers.index(header)
            if idx not in used:
                found_headers.append(header)
                used.add(idx)

    if category == "aggregation_sum":
        if len(found_headers) == 1:
            return [{"op": "SUM", "col": found_headers[0]}]
        spans = extract_quoted_spans(question)
        if spans:
            return [{"op": "SUM", "col": spans[0]}]

    if category == "aggregation_sum_conditional":
        spans = extract_quoted_spans(question)
        if len(spans) >= 2:
            match = re.search(r"=\s*([^\?]+)$", question)
            value = clean_text(match.group(1)) if match else ""
            if value:
                return [{"op": "FILTER_EQ", "col": spans[1], "value": value}, {"op": "SUM", "col": spans[0]}]

    if category == "consistency_diff_total":
        cols = found_headers if len(found_headers) >= 2 else extract_quoted_spans(question)
        if len(cols) >= 2:
            return [{"op": "DIFF", "a": {"op": "SUM", "col": cols[0]}, "b": {"op": "SUM", "col": cols[1]}}]

    if category == "total_row_value":
        cols = found_headers or extract_quoted_spans(question)
        if cols:
            return [
                {"op": "KEEP_ROLES", "roles": ["total", "subtotal"]},
                {"op": "KTH_ROW", "k": "last", "target_col": cols[0], "data_only": False},
            ]
    return None


def _last_trace(trace, op_name):
    for item in reversed(trace or []):
        if str(item.get("op", "")).upper() == op_name.upper():
            return item
    return None


def router_confident(
    category, ops_fixed, exec_answer, exec_trace, *, used_fuzzy_header=False, allow_fuzzy_header_override=False
):
    """Monotonic selector used by the paper implementation.

    The conservative policy intentionally rejects tied-argmax and total-row overrides.
    """
    if category == "comparison_argmax_rows" or category not in ROUTER_TARGET_CATEGORIES:
        return False
    if used_fuzzy_header and not allow_fuzzy_header_override:
        return False
    answer = clean_text(exec_answer)
    if not answer or answer.upper() == "N/A":
        return False
    if category in {"aggregation_sum", "aggregation_sum_conditional"}:
        trace = _last_trace(exec_trace, "SUM")
        return parse_number(answer) is not None and (trace is None or int(trace.get("numeric_count", 0)) > 0)
    if category == "consistency_diff_total":
        return parse_number(answer) is not None
    if category == "count_equals":
        return bool(re.fullmatch(r"\d+", answer))
    if category in {"comparison_argmax", "comparison_argmax_rows"}:
        trace = _last_trace(exec_trace, "ARGMAX")
        if not trace or int(trace.get("numeric_count", 0)) <= 0:
            return False
        if not str(trace.get("return", "row_index")).startswith("col:"):
            return all(re.fullmatch(r"\d+", part.strip()) for part in answer.split(","))
        return True
    return False


def detect_fuzzy_usage(table, ops):
    headers = table.get("headers") or []
    for op in ops or []:
        if not isinstance(op, dict):
            continue
        for key in ("col", "key_col", "target_col"):
            if isinstance(op.get(key), str):
                value = op[key]
                if (
                    header_to_index(headers, value, allow_fuzzy=False) is None
                    and header_to_index(headers, value, allow_fuzzy=True) is not None
                ):
                    return True
        if (
            str(op.get("op") or "").upper() == "ARGMAX"
            and isinstance(op.get("return"), str)
            and op["return"].startswith("col:")
        ):
            value = op["return"].split(":", 1)[1]
            if (
                header_to_index(headers, value, allow_fuzzy=False) is None
                and header_to_index(headers, value, allow_fuzzy=True) is not None
            ):
                return True
    return False
