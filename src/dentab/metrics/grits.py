"""GriTS (Smock et al., 2023) for HTML tables, as used in the DenTab paper.

Adapted from the reference implementation in microsoft/table-transformer (MIT License).
Kept verbatim from the evaluation code of the paper so that published GriTS scores
can be reproduced; empty or unparsable tables score 0.
"""


import itertools
import re
from collections import defaultdict
from difflib import SequenceMatcher

import numpy as np
from lxml import html


# -------------------------------------------------------------------------
# Regexes
# -------------------------------------------------------------------------

RE_X_TOKEN = re.compile(r"<x_(-?\d+)>", re.IGNORECASE)
RE_Y_TOKEN = re.compile(r"<y_(-?\d+)>", re.IGNORECASE)
RE_BAD_AMP = re.compile(r"&(?![a-zA-Z]+;|#\d+;|#x[0-9A-Fa-f]+;)")
RE_PLACEHOLDER = re.compile(r"\b(XPOS|YPOS)_(-?\d+)\b")
RE_SPACES = re.compile(r"\s+")


# -------------------------------------------------------------------------
# Basic utilities
# -------------------------------------------------------------------------

def compute_fscore(num_true_positives, num_true, num_positives):
    """
    Same conventions as the Microsoft GriTS code:
    - precision is 1 when there are no predicted instances
    - recall is 1 when there are no true instances
    - fscore is 0 when precision + recall == 0
    """
    if num_positives > 0:
        precision = num_true_positives / num_positives
    else:
        precision = 1.0

    if num_true > 0:
        recall = num_true_positives / num_true
    else:
        recall = 1.0

    if precision + recall > 0:
        fscore = 2.0 * precision * recall / (precision + recall)
    else:
        fscore = 0.0

    return fscore, precision, recall


def initialize_dp(sequence1_length, sequence2_length):
    scores = np.zeros((sequence1_length + 1, sequence2_length + 1), dtype=np.float64)
    pointers = np.zeros((sequence1_length + 1, sequence2_length + 1), dtype=np.int8)

    pointers[1:, 0] = -1
    pointers[0, 1:] = 1
    return scores, pointers


def traceback(pointers):
    seq1_idx = pointers.shape[0] - 1
    seq2_idx = pointers.shape[1] - 1

    aligned_sequence1_indices = []
    aligned_sequence2_indices = []

    while not (seq1_idx == 0 and seq2_idx == 0):
        if pointers[seq1_idx, seq2_idx] == -1:
            seq1_idx -= 1
        elif pointers[seq1_idx, seq2_idx] == 1:
            seq2_idx -= 1
        else:
            seq1_idx -= 1
            seq2_idx -= 1
            aligned_sequence1_indices.append(seq1_idx)
            aligned_sequence2_indices.append(seq2_idx)

    aligned_sequence1_indices.reverse()
    aligned_sequence2_indices.reverse()
    return aligned_sequence1_indices, aligned_sequence2_indices


def align_1d(sequence1, sequence2, reward_lookup, return_alignment=False):
    """
    sequence1 / sequence2 contain tuple indices.
    reward_lookup[(a_row, a_col, b_row, b_col)] -> reward
    """
    sequence1_length = len(sequence1)
    sequence2_length = len(sequence2)

    scores, pointers = initialize_dp(sequence1_length, sequence2_length)

    for seq1_idx in range(1, sequence1_length + 1):
        for seq2_idx in range(1, sequence2_length + 1):
            reward = reward_lookup[sequence1[seq1_idx - 1] + sequence2[seq2_idx - 1]]

            diag_score = scores[seq1_idx - 1, seq2_idx - 1] + reward
            skip_seq1_score = scores[seq1_idx - 1, seq2_idx]
            skip_seq2_score = scores[seq1_idx, seq2_idx - 1]

            max_score = max(diag_score, skip_seq1_score, skip_seq2_score)
            scores[seq1_idx, seq2_idx] = max_score

            if diag_score == max_score:
                pointers[seq1_idx, seq2_idx] = 0
            elif skip_seq1_score == max_score:
                pointers[seq1_idx, seq2_idx] = -1
            else:
                pointers[seq1_idx, seq2_idx] = 1

    score = scores[-1, -1]

    if not return_alignment:
        return score

    sequence1_indices, sequence2_indices = traceback(pointers)
    return sequence1_indices, sequence2_indices, score


def align_2d_outer(true_shape, pred_shape, reward_lookup):
    """
    Outer alignment over rows, where each row match score is itself a 1D alignment
    over columns, exactly as in the GriTS formulation.
    """
    scores, pointers = initialize_dp(true_shape[0], pred_shape[0])

    for row_idx in range(1, true_shape[0] + 1):
        for pred_row_idx in range(1, pred_shape[0] + 1):
            reward = align_1d(
                [(row_idx - 1, true_col_idx) for true_col_idx in range(true_shape[1])],
                [(pred_row_idx - 1, pred_col_idx) for pred_col_idx in range(pred_shape[1])],
                reward_lookup,
            )

            diag_score = scores[row_idx - 1, pred_row_idx - 1] + reward
            same_col_score = scores[row_idx - 1, pred_row_idx]
            same_row_score = scores[row_idx, pred_row_idx - 1]

            max_score = max(diag_score, same_col_score, same_row_score)
            scores[row_idx, pred_row_idx] = max_score

            if diag_score == max_score:
                pointers[row_idx, pred_row_idx] = 0
            elif same_col_score == max_score:
                pointers[row_idx, pred_row_idx] = -1
            else:
                pointers[row_idx, pred_row_idx] = 1

    score = scores[-1, -1]
    aligned_true_indices, aligned_pred_indices = traceback(pointers)
    return aligned_true_indices, aligned_pred_indices, score


def factored_2dmss(true_cell_grid, pred_cell_grid, reward_function):
    """
    Factored two-dimensional most-similar substructures.
    """
    if true_cell_grid.size == 0 or pred_cell_grid.size == 0:
        return 0.0, 0.0, 0.0, 0.0

    pre_computed_rewards = {}
    transpose_rewards = {}

    for trow, tcol, prow, pcol in itertools.product(
        range(true_cell_grid.shape[0]),
        range(true_cell_grid.shape[1]),
        range(pred_cell_grid.shape[0]),
        range(pred_cell_grid.shape[1]),
    ):
        reward = reward_function(true_cell_grid[trow, tcol], pred_cell_grid[prow, pcol])
        pre_computed_rewards[(trow, tcol, prow, pcol)] = reward
        transpose_rewards[(tcol, trow, pcol, prow)] = reward

    num_true = true_cell_grid.shape[0] * true_cell_grid.shape[1]
    num_pos = pred_cell_grid.shape[0] * pred_cell_grid.shape[1]

    true_row_nums, pred_row_nums, row_pos_match_score = align_2d_outer(
        true_cell_grid.shape[:2],
        pred_cell_grid.shape[:2],
        pre_computed_rewards,
    )

    true_column_nums, pred_column_nums, col_pos_match_score = align_2d_outer(
        true_cell_grid.shape[:2][::-1],
        pred_cell_grid.shape[:2][::-1],
        transpose_rewards,
    )

    pos_match_score_upper_bound = min(row_pos_match_score, col_pos_match_score)
    upper_bound_score, _, _ = compute_fscore(pos_match_score_upper_bound, num_true, num_pos)

    positive_match_score = 0.0
    for true_row_num, pred_row_num in zip(true_row_nums, pred_row_nums):
        for true_column_num, pred_column_num in zip(true_column_nums, pred_column_nums):
            positive_match_score += pre_computed_rewards[
                (true_row_num, true_column_num, pred_row_num, pred_column_num)
            ]

    fscore, precision, recall = compute_fscore(positive_match_score, num_true, num_pos)
    return fscore, precision, recall, upper_bound_score


# -------------------------------------------------------------------------
# Similarity functions
# -------------------------------------------------------------------------

def lcs_similarity(string1, string2):
    string1 = "" if string1 is None else str(string1)
    string2 = "" if string2 is None else str(string2)

    if len(string1) == 0 and len(string2) == 0:
        return 1.0

    matcher = SequenceMatcher(None, string1, string2)
    lcs = "".join(
        string1[block.a:block.a + block.size]
        for block in matcher.get_matching_blocks()
    )
    denom = len(string1) + len(string2)
    return 2.0 * len(lcs) / denom if denom > 0 else 1.0


def iou(bbox1, bbox2):
    """
    bbox format: [x0, y0, x1, y1]
    Returns 0 if one bbox is missing/invalid.
    """
    if bbox1 is None or bbox2 is None:
        return 0.0

    try:
        x0, y0, x1, y1 = map(float, bbox1)
        a0, b0, a1, b1 = map(float, bbox2)
    except Exception:
        return 0.0

    ix0 = max(x0, a0)
    iy0 = max(y0, b0)
    ix1 = min(x1, a1)
    iy1 = min(y1, b1)

    iw = max(0.0, ix1 - ix0)
    ih = max(0.0, iy1 - iy0)
    inter = iw * ih

    area1 = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    area2 = max(0.0, a1 - a0) * max(0.0, b1 - b0)
    union = area1 + area2 - inter

    return inter / union if union > 0 else 0.0


# -------------------------------------------------------------------------
# HTML normalization / parsing
# -------------------------------------------------------------------------

def normalize_html_for_grits(table_html):
    """
    Make HTML parseable while preserving the bbox information as plain text:
      <x_36> -> XPOS_36
      <y_52> -> YPOS_52

    Also escapes stray '&' and wraps a missing root <table>.
    """
    if table_html is None:
        return "<table></table>"

    s = str(table_html).strip()

    # preserve bbox tokens as plain text placeholders
    s = RE_X_TOKEN.sub(lambda m: f" XPOS_{m.group(1)} ", s)
    s = RE_Y_TOKEN.sub(lambda m: f" YPOS_{m.group(1)} ", s)

    # fix invalid ampersands for HTML/XML parsing
    s = RE_BAD_AMP.sub("&amp;", s)

    # normalize <br> to XHTML-style self-closing
    s = s.replace("<br>", "<br/>").replace("<br />", "<br/>")

    # ensure a single table root if fragment only
    if "<table" not in s.lower():
        s = f"<table>{s}</table>"

    return s


def _parse_html_fragment(table_html):
    parser = html.HTMLParser(recover=True, remove_comments=True)
    return html.fragment_fromstring(table_html, create_parent="div", parser=parser)


def _extract_bbox_and_text_from_cell(cell):
    """
    Reads text from the recovered HTML cell and extracts:
      - bbox from first four placeholders
      - clean cell text with placeholders removed
    """
    raw_text = " ".join(t.strip() for t in cell.itertext() if t is not None and t.strip())
    placeholder_matches = RE_PLACEHOLDER.findall(raw_text)

    bbox = None
    if len(placeholder_matches) >= 4:
        coords = [int(v) for _, v in placeholder_matches[:4]]
        x0, y0, x1, y1 = coords
        bbox = [min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)]

    cell_text = RE_PLACEHOLDER.sub(" ", raw_text)
    cell_text = RE_SPACES.sub(" ", cell_text).strip()

    return bbox, cell_text


def html_to_cells_robust(table_html):
    """
    Parse table HTML into a list of cells:
      {
        "row_nums": [...],
        "column_nums": [...],
        "bbox": [x0,y0,x1,y1] or None,
        "cell_text": "...",
        "is_column_header": bool,
      }

    Uses lxml HTML recovery, so malformed HTML is tolerated much better than
    xml.etree.ElementTree.
    """
    normalized = normalize_html_for_grits(table_html)

    try:
        root = _parse_html_fragment(normalized)
    except Exception:
        return []

    tables = root.xpath(".//table")
    if len(tables) == 0:
        return []

    table = tables[0]
    table_cells = []

    occupied_columns_by_row = defaultdict(set)
    current_row = -1

    stack = [(table, False)]

    while stack:
        current, in_header = stack.pop()
        tag = current.tag.lower() if isinstance(current.tag, str) else ""

        if tag == "tr":
            current_row += 1

        if tag in ("td", "th"):
            try:
                colspan = int(current.attrib.get("colspan", 1) or 1)
            except Exception:
                colspan = 1

            try:
                rowspan = int(current.attrib.get("rowspan", 1) or 1)
            except Exception:
                rowspan = 1

            current_column = 0
            while current_column in occupied_columns_by_row[current_row]:
                current_column += 1

            row_nums = list(range(current_row, current_row + rowspan))
            column_nums = list(range(current_column, current_column + colspan))

            for row_num in row_nums:
                occupied_columns_by_row[row_num].update(column_nums)

            bbox, cell_text = _extract_bbox_and_text_from_cell(current)

            table_cells.append({
                "row_nums": row_nums,
                "column_nums": column_nums,
                "bbox": bbox,
                "cell_text": cell_text,
                "is_column_header": (tag == "th" or in_header),
            })

        children = list(current)
        for child in children[::-1]:
            child_in_header = in_header or tag in ("thead", "th")
            stack.append((child, child_in_header))

    return table_cells


# -------------------------------------------------------------------------
# Cell list -> rectangular object grids
# -------------------------------------------------------------------------

def cells_to_grid(cells, key="bbox"):
    """
    Convert list of cells to a rectangular object matrix.
    key = 'bbox' for GriTS_Loc
    key = 'cell_text' for GriTS_Con
    """
    if len(cells) == 0:
        return np.empty((0, 0), dtype=object)

    num_rows = max(max(cell["row_nums"]) for cell in cells) + 1
    num_columns = max(max(cell["column_nums"]) for cell in cells) + 1

    grid = np.empty((num_rows, num_columns), dtype=object)

    if key == "cell_text":
        grid[:] = ""
    else:
        grid[:] = None

    for cell in cells:
        value = cell.get(key)
        for row_num in cell["row_nums"]:
            for column_num in cell["column_nums"]:
                grid[row_num, column_num] = value

    return grid


def cells_to_relspan_grid(cells):
    """
    Convert list of cells to the relative-span matrix used by GriTS_Top.
    Each entry is a 4-vector encoded as a Python list stored in an object array.
    """
    if len(cells) == 0:
        return np.empty((0, 0), dtype=object)

    num_rows = max(max(cell["row_nums"]) for cell in cells) + 1
    num_columns = max(max(cell["column_nums"]) for cell in cells) + 1

    grid = np.empty((num_rows, num_columns), dtype=object)
    grid[:] = None

    for cell in cells:
        min_row_num = min(cell["row_nums"])
        min_column_num = min(cell["column_nums"])
        max_row_num = max(cell["row_nums"]) + 1
        max_column_num = max(cell["column_nums"]) + 1

        for row_num in cell["row_nums"]:
            for column_num in cell["column_nums"]:
                grid[row_num, column_num] = [
                    min_column_num - column_num,
                    min_row_num - row_num,
                    max_column_num - column_num,
                    max_row_num - row_num,
                ]

    return grid


# -------------------------------------------------------------------------
# GriTS metrics
# -------------------------------------------------------------------------

def grits_top(true_relative_span_grid, pred_relative_span_grid):
    return factored_2dmss(true_relative_span_grid, pred_relative_span_grid, reward_function=iou)


def grits_loc(true_bbox_grid, pred_bbox_grid):
    return factored_2dmss(true_bbox_grid, pred_bbox_grid, reward_function=iou)


def grits_con(true_text_grid, pred_text_grid):
    return factored_2dmss(true_text_grid, pred_text_grid, reward_function=lcs_similarity)


def eval_grits_from_html(true_html, pred_html):
    """
    Main entry point.

    Returns:
      {
        'GriTSTop': ...,
        'GriTSCon': ...,
        'GriTSLoc': ...,
        'grits_precision_top': ...,
        'grits_recall_top': ...,
        'grits_precision_con': ...,
        'grits_recall_con': ...,
        'grits_precision_loc': ...,
        'grits_recall_loc': ...,
        'grits_top_upper_bound': ...,
        'grits_con_upper_bound': ...,
        'grits_loc_upper_bound': ...,
        'num_true_cells': ...,
        'num_pred_cells': ...,
      }
    """
    metrics = {}

    true_cells = html_to_cells_robust(true_html)
    pred_cells = html_to_cells_robust(pred_html)

    metrics["num_true_cells"] = len(true_cells)
    metrics["num_pred_cells"] = len(pred_cells)

    # Important: do NOT turn parse failures into perfect scores
    if len(true_cells) == 0 or len(pred_cells) == 0:
        metrics["GriTSTop"] = 0.0
        metrics["GriTSCon"] = 0.0
        metrics["GriTSLoc"] = 0.0
        metrics["grits_precision_top"] = 0.0
        metrics["grits_recall_top"] = 0.0
        metrics["grits_precision_con"] = 0.0
        metrics["grits_recall_con"] = 0.0
        metrics["grits_precision_loc"] = 0.0
        metrics["grits_recall_loc"] = 0.0
        metrics["grits_top_upper_bound"] = 0.0
        metrics["grits_con_upper_bound"] = 0.0
        metrics["grits_loc_upper_bound"] = 0.0
        return metrics

    true_topology_grid = cells_to_relspan_grid(true_cells)
    pred_topology_grid = cells_to_relspan_grid(pred_cells)

    true_text_grid = cells_to_grid(true_cells, key="cell_text")
    pred_text_grid = cells_to_grid(pred_cells, key="cell_text")

    true_bbox_grid = cells_to_grid(true_cells, key="bbox")
    pred_bbox_grid = cells_to_grid(pred_cells, key="bbox")

    (
        metrics["GriTSTop"],
        metrics["grits_precision_top"],
        metrics["grits_recall_top"],
        metrics["grits_top_upper_bound"],
    ) = grits_top(true_topology_grid, pred_topology_grid)

    (
        metrics["GriTSCon"],
        metrics["grits_precision_con"],
        metrics["grits_recall_con"],
        metrics["grits_con_upper_bound"],
    ) = grits_con(true_text_grid, pred_text_grid)

    (
        metrics["GriTSLoc"],
        metrics["grits_precision_loc"],
        metrics["grits_recall_loc"],
        metrics["grits_loc_upper_bound"],
    ) = grits_loc(true_bbox_grid, pred_bbox_grid)

    return metrics


def grits_top_only_fast(true_html, pred_html):
    """
    Convenience wrapper when you only need GriTS_Top.
    """
    return float(eval_grits_from_html(true_html, pred_html)["GriTSTop"])


def grits_con_only_fast(true_html, pred_html):
    return float(eval_grits_from_html(true_html, pred_html)["GriTSCon"])


def grits_loc_only_fast(true_html, pred_html):
    return float(eval_grits_from_html(true_html, pred_html)["GriTSLoc"])