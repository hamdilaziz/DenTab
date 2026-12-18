from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
from bs4 import BeautifulSoup

from ..html_utils import sanitize_table_html
from ..io import load_json, select_model_predictions


@dataclass
class _Node:
    tag: str
    rowspan: int = 1
    colspan: int = 1
    content: str = ""
    children: list[_Node] = field(default_factory=list)


def _levenshtein(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(min(current[-1] + 1, previous[j] + 1, previous[j - 1] + (ca != cb)))
        previous = current
    return previous[-1]


def _tree(html: str) -> _Node:
    soup = BeautifulSoup(sanitize_table_html(html), "lxml")
    table = soup.find("table")

    def build(tag):
        node = _Node(tag=tag.name)
        if tag.name == "td":
            try:
                node.rowspan = max(1, int(tag.get("rowspan", 1)))
            except Exception:
                node.rowspan = 1
            try:
                node.colspan = max(1, int(tag.get("colspan", 1)))
            except Exception:
                node.colspan = 1
            node.content = tag.get_text(" ", strip=True)
        node.children = [build(child) for child in tag.find_all(recursive=False) if getattr(child, "name", None)]
        return node

    return build(table)


def _node_count(node: _Node) -> int:
    return 1 + sum(_node_count(child) for child in node.children)


def teds_score(true_html: str, pred_html: str, *, structure_only: bool = False) -> float:
    """Tree-edit-distance similarity for HTML tables (TEDS / S-TEDS)."""
    try:
        from apted import APTED, Config
    except ImportError as exc:
        raise RuntimeError("TEDS evaluation requires `pip install -e '.[eval]'`.") from exc

    class _Config(Config):
        def children(self, node):
            return node.children

        def rename(self, left, right):
            if left.tag != right.tag:
                return 1.0
            if left.tag != "td":
                return 0.0
            if left.rowspan != right.rowspan or left.colspan != right.colspan:
                return 1.0
            if structure_only:
                return 0.0
            a, b = left.content, right.content
            if not a and not b:
                return 0.0
            return _levenshtein(a, b) / max(len(a), len(b), 1)

    true_tree = _tree(true_html)
    pred_tree = _tree(pred_html)
    if _node_count(pred_tree) <= 1:
        return 0.0  # empty or unparsable prediction (same convention as the paper's evaluation)
    distance = float(APTED(true_tree, pred_tree, _Config()).compute_edit_distance())
    return max(0.0, 1.0 - distance / max(_node_count(true_tree), _node_count(pred_tree), 1))


@dataclass(frozen=True)
class _Cell:
    r0: int
    r1: int
    c0: int
    c1: int
    text: str


def _cells(html: str) -> list[_Cell]:
    soup = BeautifulSoup(sanitize_table_html(html), "lxml")
    table = soup.find("table")
    occupied = {}
    cells = []
    for r, tr in enumerate(table.find_all("tr")):
        c = 0
        while occupied.get((r, c), False):
            c += 1
        for td in tr.find_all("td", recursive=False):
            while occupied.get((r, c), False):
                c += 1
            try:
                rs = max(1, int(td.get("rowspan", 1)))
            except Exception:
                rs = 1
            try:
                cs = max(1, int(td.get("colspan", 1)))
            except Exception:
                cs = 1
            cell = _Cell(r, r + rs - 1, c, c + cs - 1, " ".join(td.get_text(" ", strip=True).lower().split()))
            cells.append(cell)
            for rr in range(r, r + rs):
                for cc in range(c, c + cs):
                    occupied[(rr, cc)] = True
            c += cs
    return cells


def _adjacency_edges(html: str) -> Counter:
    cells = _cells(html)
    edges = Counter()
    for i, left in enumerate(cells):
        for j, right in enumerate(cells):
            if i == j:
                continue
            if left.c1 + 1 == right.c0 and max(left.r0, right.r0) <= min(left.r1, right.r1):
                edges[("h", left.text, right.text)] += 1
            if left.r1 + 1 == right.r0 and max(left.c0, right.c0) <= min(left.c1, right.c1):
                edges[("v", left.text, right.text)] += 1
    return edges


def adjacency_prf(true_html: str, pred_html: str):
    """Cell-adjacency precision/recall/F1 over touching logical cells (exact lowercased text).

    This is a lightweight, dependency-free variant. It is *not* the ICDAR 2013/2019
    adjacency-relation tool (IoU-thresholded, empty cells skipped), so its values are not
    directly comparable to adjacency scores reported with that tool.
    """
    true_edges = _adjacency_edges(true_html)
    pred_edges = _adjacency_edges(pred_html)
    tp = sum((true_edges & pred_edges).values())
    p_n = sum(pred_edges.values())
    r_n = sum(true_edges.values())
    precision = tp / p_n if p_n else float(r_n == 0)
    recall = tp / r_n if r_n else float(p_n == 0)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def grits_top_score(true_html: str, pred_html: str) -> float:
    """GriTS-Top with the implementation used in the paper (0 for empty predictions)."""
    from .grits import grits_top_only_fast

    return grits_top_only_fast(sanitize_table_html(true_html), sanitize_table_html(pred_html))


def evaluate_tsr(annotations_csv, predictions_json, model_id=None, *, include_grits=True):
    """Score TSR predictions against ``annotations_csv``.

    A missing prediction counts as an empty table (score 0); the number of missing
    files is reported as ``num_missing`` so that evaluating on the wrong split is visible.
    """
    annotations = pd.read_csv(annotations_csv)
    predictions = load_json(predictions_json, {}) if isinstance(predictions_json, (str, Path)) else predictions_json
    predictions = select_model_predictions(predictions, model_id, is_entry=lambda value: isinstance(value, str))

    scores = []
    missing = 0
    for row in annotations.itertuples(index=False):
        pred = predictions.get(row.filename)
        if pred is None:
            missing += 1
            pred = ""
        item = {
            "filename": row.filename,
            "teds": teds_score(row.html, pred, structure_only=False),
            "s_teds": teds_score(row.html, pred, structure_only=True),
        }
        p, r, f1 = adjacency_prf(row.html, pred)
        item.update({"adjacency_precision": p, "adjacency_recall": r, "adjacency_f1": f1})
        if include_grits:
            item["grits_top"] = grits_top_score(row.html, pred)
        scores.append(item)

    if not scores:
        return {"num_samples": 0, "num_missing": 0, "metrics": {}, "per_sample": []}
    metric_names = [k for k in scores[0] if k != "filename"]
    metrics = {name: sum(item[name] for item in scores) / len(scores) for name in metric_names}
    return {"num_samples": len(scores), "num_missing": missing, "metrics": metrics, "per_sample": scores}
