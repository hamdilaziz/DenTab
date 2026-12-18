"""Strict-HTML utilities shared by the runners, metrics, router and release tools.

DenTab tables use a deliberately small grammar: ``<table>``, ``<thead>``, ``<tbody>``,
``<tr>`` and ``<td>``, with positive-integer ``rowspan`` / ``colspan`` attributes only.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from bs4 import BeautifulSoup

ALLOWED_TAGS = {"table", "thead", "tbody", "tr", "td"}
ALLOWED_ATTRS = {"rowspan", "colspan"}
TABLE_RE = re.compile(r"(?is)<table(?:\s[^>]*)?>.*?</table>")
EMPTY_TABLE = "<table></table>"


def extract_table_html(text) -> str:
    """Return the first ``<table>…</table>`` fragment of ``text`` (or an empty table).

    Code fences are ignored. A table truncated by the generation budget (no closing tag) is
    kept and closed, as in the experiments of the paper, instead of being discarded.
    """
    text = str(text or "").replace("```html", "```").replace("```", "")
    match = TABLE_RE.search(text)
    if match:
        return match.group(0).strip()
    start = text.lower().find("<table")
    if start == -1:
        return EMPTY_TABLE
    return text[start:].strip() + "</table>"


def span_value(cell, key: str) -> int:
    """Read a ``rowspan``/``colspan`` attribute, falling back to 1 on missing or invalid values."""
    try:
        return max(1, int(cell.get(key, 1)))
    except (TypeError, ValueError):
        return 1


def sanitize_table_html(text) -> str:
    """Reduce arbitrary model output to the strict DenTab HTML grammar.

    ``<th>`` becomes ``<td>``, line breaks become spaces, any other tag is unwrapped
    (its text is kept) and every attribute except ``rowspan``/``colspan`` > 1 is dropped.
    """
    soup = BeautifulSoup(extract_table_html(text), "lxml")
    table = soup.find("table")
    if table is None:
        return EMPTY_TABLE
    for br in table.find_all("br"):
        br.replace_with(" ")
    for tag in list(table.find_all(True)):
        if tag.name == "th":
            tag.name = "td"
        elif tag.name not in ALLOWED_TAGS:
            tag.unwrap()
    for tag in [table, *table.find_all(True)]:
        if tag.name == "td":
            tag.attrs = {
                k: str(v) for k, v in tag.attrs.items() if k in ALLOWED_ATTRS and str(v).isdigit() and int(v) > 1
            }
        else:
            tag.attrs = {}
    for node in table.find_all(string=True):
        node.replace_with(re.sub(r"\s+", " ", str(node)))
    return re.sub(r">\s+<", "><", str(table)).strip()


@dataclass(frozen=True)
class GridCell:
    """A logical cell placed on the expanded grid (inclusive row/column bounds)."""

    row: int
    col: int
    rowspan: int
    colspan: int
    text: str
    header: bool

    @property
    def last_row(self) -> int:
        return self.row + self.rowspan - 1

    @property
    def last_col(self) -> int:
        return self.col + self.colspan - 1


def table_rows(table) -> list[tuple[object, bool]]:
    """Return ``(tr, is_header)`` pairs in document order for a parsed ``<table>``."""
    rows = []
    for tr in table.find_all("tr"):
        if tr.find_parent("table") is not table:
            continue  # ignore rows of nested tables
        rows.append((tr, tr.find_parent("thead") is not None))
    return rows


def layout_cells(table) -> list[GridCell]:
    """Place every cell of a parsed ``<table>`` on the logical grid, honouring row/col spans."""
    occupied: set[tuple[int, int]] = set()
    cells = []
    for r, (tr, is_header) in enumerate(table_rows(table)):
        c = 0
        for td in tr.find_all(["td", "th"], recursive=False):
            while (r, c) in occupied:
                c += 1
            rs, cs = span_value(td, "rowspan"), span_value(td, "colspan")
            text = " ".join(td.get_text(" ", strip=True).split())
            cells.append(GridCell(r, c, rs, cs, text, is_header))
            occupied.update((rr, cc) for rr in range(r, r + rs) for cc in range(c, c + cs))
            c += cs
    return cells


def table_grid_stats(html: str) -> dict:
    """Logical ``rows``/``cols`` after span expansion and the number of spanning cells."""
    table = BeautifulSoup(str(html or ""), "lxml").find("table")
    if table is None:
        return {"rows": 0, "cols": 0, "spanning_cells": 0}
    cells = layout_cells(table)
    return {
        "rows": len(table_rows(table)),
        "cols": max((cell.last_col + 1 for cell in cells), default=0),
        "spanning_cells": sum(cell.rowspan > 1 or cell.colspan > 1 for cell in cells),
    }


def validate_table_html(table_html, require_sections: bool = True) -> tuple[bool, list[str]]:
    """Check that ``table_html`` follows the strict grammar and forms a rectangular grid."""
    issues: list[str] = []
    soup = BeautifulSoup(str(table_html or ""), "lxml")
    tables = soup.find_all("table")
    if len(tables) != 1:
        return False, [f"expected exactly one table, found {len(tables)}"]
    table = tables[0]

    for tag in [table, *table.find_all(True)]:
        if tag.name not in ALLOWED_TAGS:
            issues.append(f"forbidden tag <{tag.name}>")
        if tag.name == "td":
            for key, value in tag.attrs.items():
                if key not in ALLOWED_ATTRS:
                    issues.append(f"forbidden attribute {key}")
                elif not str(value).isdigit() or int(value) <= 0:
                    issues.append(f"invalid {key}={value}")
        elif tag.attrs:
            issues.append(f"attributes on <{tag.name}> are forbidden")

    thead = table.find("thead", recursive=False)
    tbody = table.find("tbody", recursive=False)
    if require_sections and (thead is None or tbody is None):
        issues.append("missing thead/tbody")

    cells = layout_cells(table)
    n_rows = len(table_rows(table))
    coverage: dict[tuple[int, int], int] = {}
    for cell in cells:
        for r in range(cell.row, cell.last_row + 1):
            for c in range(cell.col, cell.last_col + 1):
                coverage[(r, c)] = coverage.get((r, c), 0) + 1
    if any(count > 1 for count in coverage.values()):
        r, c = next(key for key, count in coverage.items() if count > 1)
        issues.append(f"overlap row {r + 1}, col {c + 1}")
    if any(cell.last_row >= n_rows for cell in cells):
        issues.append("rowspan extends beyond the last row")
    widths = [max((c for (r, c) in coverage if r == row), default=-1) + 1 for row in range(n_rows)]
    if widths and len(set(widths)) != 1:
        issues.append(f"non-rectangular grid widths={widths}")
    holes = [(r, c) for r in range(n_rows) for c in range(max(widths, default=0)) if (r, c) not in coverage]
    if holes:
        issues.append(f"missing cell at row {holes[0][0] + 1}, col {holes[0][1] + 1}")
    return not issues, list(dict.fromkeys(issues))
