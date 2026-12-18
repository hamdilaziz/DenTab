"""DenTab Annotation Studio (Streamlit). Run with: streamlit run apps/annotator.py"""

import json, re, os, shutil
from pathlib import Path
from typing import List, Tuple, Optional
from datetime import datetime

import streamlit as st
from PIL import Image
from bs4 import BeautifulSoup
from html import escape as html_escape

from st_aggrid import AgGrid, GridOptionsBuilder, GridUpdateMode, DataReturnMode
import pandas as pd

# ---------------- Paths ----------------
# Configure paths with environment variables; no workstation-specific paths are
# committed to the public repository.
REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.getenv("DENTAB_DATA_DIR", str(REPO_ROOT / "examples")))
WORK_DIR = Path(os.getenv("DENTAB_ANNOTATOR_WORKDIR", str(REPO_ROOT / "annotation_work")))
WORK_DIR.mkdir(parents=True, exist_ok=True)

# With no environment variables, run a safe self-contained demo. The bundled
# examples are copied into annotation_work/ so editing/removing a sample never
# mutates files tracked by Git.
if os.getenv("DENTAB_IMAGES_DIR"):
    IMAGES_DIR = Path(os.environ["DENTAB_IMAGES_DIR"])
else:
    IMAGES_DIR = WORK_DIR / "demo_images"
    if not IMAGES_DIR.exists():
        shutil.copytree(REPO_ROOT / "assets" / "samples", IMAGES_DIR)

if os.getenv("DENTAB_PREANNOTATIONS"):
    PRED_JSON = Path(os.environ["DENTAB_PREANNOTATIONS"])
else:
    PRED_JSON = WORK_DIR / "demo_pre_annotations.json"
    if not PRED_JSON.exists():
        shutil.copy2(DATA_DIR / "pre_annotations.json", PRED_JSON)

OUT_JSON = Path(os.getenv("DENTAB_EDITED_PREANNOTATIONS", str(WORK_DIR / "edited_pre_annotations.json")))
PROG_JSON = Path(os.getenv("DENTAB_PROGRESS_FILE", str(WORK_DIR / "progress.json")))
FINAL_DIR = Path(os.getenv("DENTAB_FINAL_ANNOTATIONS", str(WORK_DIR / "final_annotations")))
FINAL_DIR.mkdir(parents=True, exist_ok=True)

TABLE_RE = re.compile(r'(?is)<table.*?>.*?</table>')

# ---------------- Streamlit setup + global styles ----------------
st.set_page_config(layout="wide", page_title="DenTab Annotation Studio")
st.markdown("""
<style>
/* Wider page content */
.block-container { padding-top: 0.6rem; padding-bottom: 0.6rem; padding-left: 0.4rem; padding-right: 0.4rem; }
[data-testid="stAppViewContainer"] .main .block-container { padding-left: 0.4rem; padding-right: 0.4rem; }

/* ===== Ag-Grid: make the editor more compact ===== */
.ag-theme-balham { font-size: 11px; } /* base font for grid */
.ag-theme-balham .ag-cell { 
  font-size: 11px;
  line-height: 1.2;
  padding-top: 1px !important;
  padding-bottom: 1px !important;
  padding-left: 6px !important;
  padding-right: 6px !important;
  border-right: 1px solid #d0d7de !important;
}
.ag-theme-balham .ag-header-cell,
.ag-theme-balham .ag-header-group-cell {
  font-size: 11px;
  line-height: 1.2;
  padding-top: 2px !important;
  padding-bottom: 2px !important;
  border-right: 1px solid #d0d7de !important;
}
.ag-theme-balham .ag-header { border-bottom: 2px solid #c9d1d9 !important; }
.ag-theme-balham .ag-row { border-bottom: 1px solid #d0d7de !important; }

/* Preview container keeps your previous settings */
.preview-table { margin-bottom: 6px; }
</style>
""", unsafe_allow_html=True)

st.title("DenTab Annotation Studio")
st.caption("Review model pre-annotations, edit table cells and spans, preview HTML, and save strict DenTab annotations.")
with st.sidebar.expander("Dataset paths", expanded=False):
    st.code(
        f"Images: {IMAGES_DIR}\nPre-annotations: {PRED_JSON}\nFinal annotations: {FINAL_DIR}\nProgress: {PROG_JSON}",
        language=None,
    )


# ---------------- Helpers: validation / normalization / styling ----------------
def normalize_html_min(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "")).strip()

def validate_table_structure(table_html: str):
    """Validate the public DenTab schema (header cells are <td>, never <th>)."""
    issues = []
    soup = BeautifulSoup(table_html or "", "lxml")
    tables = soup.find_all("table")
    table = tables[0] if tables else None
    if not table:
        return ["No <table> found"], False, False
    if len(tables) != 1:
        issues.append(f"Expected one <table>, found {len(tables)}")
    allowed = {"table", "thead", "tbody", "tr", "td"}
    for tag in [table, *table.find_all(True)]:
        if tag.name not in allowed:
            issues.append(f"Forbidden <{tag.name}> tag")
        if tag.name == "td":
            bad = set(tag.attrs) - {"rowspan", "colspan"}
            if bad:
                issues.append(f"Forbidden cell attributes: {sorted(bad)}")
        elif tag.attrs:
            issues.append(f"Attributes are not allowed on <{tag.name}>")
    thead = table.find("thead", recursive=False)
    tbody = table.find("tbody", recursive=False)
    if not thead: issues.append("Missing <thead>")
    if not tbody: issues.append("Missing <tbody>")
    for tr in table.find_all("tr", recursive=False):
        issues.append("<tr> directly under <table> (should be in <thead> or <tbody>)"); break
    return list(dict.fromkeys(issues)), bool(thead), bool(tbody)

def normalize_table_structure(table_html: str, use_first_row_as_header: bool = True) -> str:
    soup = BeautifulSoup(table_html or "", "lxml")
    table = soup.find("table")
    if not table: return table_html
    thead = table.find("thead"); tbody = table.find("tbody")
    if not thead and not tbody:
        rows = table.find_all("tr", recursive=False) or table.find_all("tr")
        if rows and use_first_row_as_header:
            thead = soup.new_tag("thead"); thead.append(rows[0].extract())
            tbody = soup.new_tag("tbody")
            for r in rows[1:]: tbody.append(r.extract())
            for child in list(table.contents): child.extract()
            table.append(thead); table.append(tbody)
        else:
            tbody = soup.new_tag("tbody")
            for r in table.find_all("tr"): tbody.append(r.extract())
            table.clear(); table.append(tbody)
    if not thead and tbody and use_first_row_as_header:
        first_tr = tbody.find("tr")
        if first_tr:
            thead = soup.new_tag("thead"); thead.append(first_tr.extract()); table.insert(0, thead)
    if thead and not tbody:
        tbody = soup.new_tag("tbody")
        for tr in table.find_all("tr", recursive=False):
            if tr.parent.name != "thead": tbody.append(tr.extract())
        table.append(tbody)
    for tr in table.find_all("tr", recursive=False):
        if tr.parent.name == "table":
            if not tbody: tbody = soup.new_tag("tbody"); table.append(tbody)
            tbody.append(tr.extract())
    if thead:
        for cell in thead.find_all(["td","th"]): cell.name = "td"
    if tbody:
        for cell in tbody.find_all(["td","th"]): cell.name = "td"
    return str(table)

def styled_preview_html(table_html: str, thicker_every_n: Optional[int] = None) -> str:
    nth_css = ""
    if thicker_every_n and thicker_every_n > 1:
        nth_css = f".preview-table-inner table tr > *:nth-child({thicker_every_n}n) {{ border-right-width: 2px; }}"

    css = f"""
    <style>
      /* Scroll frame only – no border/background so empty area doesn't look like cells */
      .preview-table {{
        overflow: auto;
        max-height: 700px;
        width: 100%;
        background: transparent;
      }}

      /* Actual table wrapper – gets the white background + border */
      .preview-table-inner {{
        display: inline-block;             /* shrink to table width */
        # border: 1px solid #d0d7de;
        border-radius: 6px;
        background: #ffffff;
      }}

      .preview-table-inner table {{
        border-collapse: separate; border-spacing: 0; 
        table-layout: auto;
        background: #ffffff;               /* explicit table bg */
        font-family: system-ui, -apple-system, Segoe UI, Roboto, Arial, sans-serif; 
        font-size: 12px; 
        line-height: 1.25;
      }}

      .preview-table-inner thead td {{
        position: sticky; top: 0; z-index: 2;
        background: #f6f8fa; color: #0f172a; font-weight: 600; 
        border-bottom: 2px solid #c9d1d9;
      }}
      .preview-table-inner th, .preview-table-inner td {{
        padding: 4px 6px;
        border-right: 1px solid #d0d7de; 
        border-bottom: 1px solid #d0d7de;
        vertical-align: top;
        word-wrap: break-word; overflow-wrap: anywhere;
      }}
      .preview-table-inner tr > *:last-child {{ border-right: none; }}
      .preview-table-inner tbody tr:nth-child(even) td {{ background: #fbfdff; }}
      .preview-table-inner tbody tr:hover td {{ background: #fffbe6; }}
      {nth_css}
    </style>
    """
    # Note: border/background live on the *inner* wrapper only
    return f"""{css}
    <div class="preview-table">
      <div class="preview-table-inner">{table_html}</div>
    </div>"""


# ---------------- Robust parser: matrices + spans (keeps col/row spans) ----------------
def _int_attr(tag, name, default=1) -> int:
    try:
        return max(1, int(tag.get(name, default)))
    except Exception:
        return default

def _cells_text(tr):
    return [c.get_text(" ", strip=True) for c in tr.find_all(["th","td"])]

def _parse_section(section_tag, where: str):
    """
    Return (matrix, spans, width) for <thead> or <tbody>.
    Places values at logical column positions, honoring existing row/col spans.
    """
    matrix: List[List[str]] = []
    spans: List[dict] = []
    pending: List[int] = []  # for each column: remaining blocked rows due to rowspan from rows above
    maxw = 0

    if not section_tag:
        return [], [], 0

    for r_idx, tr in enumerate(section_tag.find_all("tr")):
        # decrement rowspans from previous rows
        for i in range(len(pending)):
            if pending[i] > 0:
                pending[i] -= 1

        row: List[str] = []
        col = 0
        cells = tr.find_all(["th","td"])

        for cell in cells:
            # advance past blocked columns
            while col < len(pending) and pending[col] > 0:
                row.append("")
                col += 1

            # align row length to current col
            if len(row) < col:
                row.extend([""] * (col - len(row)))

            txt = cell.get_text(" ", strip=True)
            rs = _int_attr(cell, "rowspan", 1)
            cs = _int_attr(cell, "colspan", 1)

            # place value
            if len(row) == col:
                row.append(txt)
            else:
                row[col] = txt

            # add placeholders for covered columns in THIS row
            if cs > 1:
                row.extend([""] * (cs - 1))

            # ensure pending length
            need = (col + cs) - len(pending)
            if need > 0:
                pending.extend([0] * need)

            # mark pending rowspans for next rows (for all columns covered by colspan)
            if rs > 1:
                for cc in range(col, col + cs):
                    pending[cc] = max(pending[cc], rs - 1)

            # record span
            if rs > 1 or cs > 1:
                spans.append({"where": where, "row": r_idx, "col": col, "rowspan": rs, "colspan": cs})

            col += cs

        maxw = max(maxw, len(row))
        matrix.append(row)

    # normalize each row to width
    for r in matrix:
        if len(r) < maxw:
            r.extend([""] * (maxw - len(r)))

    return matrix, spans, maxw

def parse_table_html_with_spans(table_html: str) -> Tuple[List[List[str]], List[List[str]], List[dict]]:
    """
    Returns (header_rows_matrix, body_rows_matrix, spans), preserving col/row spans.
    If no thead/tbody, assumes first row is header.
    """
    soup = BeautifulSoup(table_html or "", "lxml")
    table = soup.find("table")
    if not table:
        return [], [], []

    thead = table.find("thead")
    tbody = table.find("tbody")

    # If neither section exists, split first row as header
    if not thead and not tbody:
        trs = table.find_all("tr")
        if not trs:
            return [], [], []
        # Build synthetic thead/tbody so we can parse uniformly
        thead = soup.new_tag("thead"); thead.append(trs[0])
        tbody = soup.new_tag("tbody")
        for r in trs[1:]:
            tbody.append(r)

    head_matrix, head_spans, w1 = _parse_section(thead, "thead") if thead else ([], [], 0)
    body_matrix, body_spans, w2 = _parse_section(tbody, "tbody") if tbody else ([], [], 0)

    # Pad to same width
    K = max(w1, w2, 1)
    for r in head_matrix:
        if len(r) < K: r.extend([""] * (K - len(r)))
    for r in body_matrix:
        if len(r) < K: r.extend([""] * (K - len(r)))

    spans = head_spans + body_spans
    return head_matrix, body_matrix, spans

# ---------------- Renderer (uses spans list) ----------------
def df_to_table_html_with_spans_any(headers_matrix: List[List[str]], body_df: pd.DataFrame, spans: List[dict]) -> str:
    def esc(s) -> str:
        s = "" if s is None else str(s)
        return html_escape(s.replace("\r", "").replace("\n", " "))

    H = len(headers_matrix)
    K = max([len(r) for r in headers_matrix] + [body_df.shape[1]] or [0])
    K = max(1, K)

    # Ensure body has K columns
    if body_df.shape[1] != K:
        b = body_df.copy()
        if b.shape[1] > K:
            b = b.iloc[:, :K]
        else:
            for i in range(K - b.shape[1]):
                b[f"__pad_{i}__"] = ""
            b = b.iloc[:, :K]
        body = b
    else:
        body = body_df

    # Split spans by section
    head_spans_raw, body_spans_raw = [], []
    for sp in (spans or []):
        (head_spans_raw if sp.get("where", "tbody") == "thead" else body_spans_raw).append(sp)

    # THEAD
    head_map, head_covered = {}, set()
    for sp in head_spans_raw:
        r, c = int(sp["row"]), int(sp["col"])
        rs, cs = max(1, int(sp.get("rowspan", 1))), max(1, int(sp.get("colspan", 1)))
        head_map[(r, c)] = (rs, cs)
        for rr in range(r, r + rs):
            for cc in range(c, c + cs):
                if not (rr == r and cc == c):
                    head_covered.add((rr, cc))

    thead_rows = []
    for r in range(H):
        ths = []
        for c in range(K):
            if (r, c) in head_covered:
                continue
            attrs = ""
            if (r, c) in head_map:
                rs, cs = head_map[(r, c)]
                if rs > 1: attrs += f' rowspan="{rs}"'
                if cs > 1: attrs += f' colspan="{cs}"'
            text = headers_matrix[r][c] if r < len(headers_matrix) and c < len(headers_matrix[r]) else ""
            ths.append(f"<td{attrs}>{esc(text)}</td>")
        thead_rows.append("<tr>" + "".join(ths) + "</tr>")
    thead = "<thead>" + "".join(thead_rows) + "</thead>"

    # TBODY
    covered, span_map = set(), {}
    for sp in body_spans_raw:
        r, c = int(sp["row"]), int(sp["col"])
        rs, cs = max(1, int(sp.get("rowspan", 1))), max(1, int(sp.get("colspan", 1)))
        span_map[(r, c)] = (rs, cs)
        for rr in range(r, r + rs):
            for cc in range(c, c + cs):
                if not (rr == r and cc == c):
                    covered.add((rr, cc))

    rows_html = []
    for r in range(body.shape[0]):
        tds = []
        for c in range(K):
            if (r, c) in covered:
                continue
            attrs = ""
            if (r, c) in span_map:
                rs, cs = span_map[(r, c)]
                if rs > 1: attrs += f' rowspan="{rs}"'
                if cs > 1: attrs += f' colspan="{cs}"'
            val = body.iat[r, c] if c < body.shape[1] else ""
            tds.append(f"<td{attrs}>{esc(val)}</td>")
        rows_html.append("<tr>" + "".join(tds) + "</tr>")
    tbody = "<tbody>" + "".join(rows_html) + "</tbody>"

    return f"<table>{thead}{tbody}</table>"

# ---------------- Span adjust helpers (unchanged) ----------------
def _to_int(x, default=0):
    try: return int(x)
    except: return default
def adjust_spans_row_insert(spans: list, where: str, at_row: int) -> list:
    out = []
    at = _to_int(at_row)
    for sp in spans:
        if sp.get("where", "tbody") != where: out.append(sp); continue
        r = _to_int(sp["row"])
        if at <= r: sp = dict(sp); sp["row"] = r + 1
        out.append(sp)
    return out
def adjust_spans_row_delete(spans: list, where: str, del_row: int) -> list:
    out = []
    d = _to_int(del_row)
    for sp in spans:
        if sp.get("where", "tbody") != where: out.append(sp); continue
        r  = _to_int(sp["row"]); rs = max(1, _to_int(sp.get("rowspan", 1), 1)); end = r + rs - 1
        if d < r:
            sp = dict(sp); sp["row"] = r - 1; out.append(sp)
        elif r <= d <= end:
            if rs <= 1: continue
            sp = dict(sp); sp["rowspan"] = rs - 1; out.append(sp)
        else:
            out.append(sp)
    return out
def adjust_spans_col_insert(spans: list, at_col: int, right: bool) -> list:
    out = []
    at = _to_int(at_col) + (1 if right else 0)
    for sp in spans:
        c = _to_int(sp["col"])
        if at <= c: sp = dict(sp); sp["col"] = c + 1
        out.append(sp)
    return out
def adjust_spans_col_delete(spans: list, del_col: int) -> list:
    out = []
    d = _to_int(del_col)
    for sp in spans:
        c  = _to_int(sp["col"]); cs = max(1, _to_int(sp.get("colspan", 1), 1)); end = c + cs - 1
        if d < c:
            sp = dict(sp); sp["col"] = c - 1; out.append(sp)
        elif c <= d <= end:
            if cs <= 1: continue
            sp = dict(sp); sp["colspan"] = cs - 1; out.append(sp)
        else:
            out.append(sp)
    return out

def remap_spans_for_header_change(spans: list, old_header_rows: int, new_header_rows: int, total_rows: int) -> list:
    """
    Recompute span positions when the number of header rows (top rows as <thead>) changes.
    Spans are stored with section-relative indices (thead/tbody), so we:
      1. Convert each span row to a global row index.
      2. Reassign it to thead/tbody using the new header_rows.
    """
    out = []
    old_h = max(0, int(old_header_rows))
    new_h = max(0, int(new_header_rows))

    for sp in spans:
        sp2 = dict(sp)
        where = sp2.get("where", "tbody")
        local_r = _to_int(sp2.get("row", 0))

        # 1) section-relative → global row index
        if where == "thead":
            global_r = local_r
        else:
            global_r = old_h + local_r

        # clamp global row to table bounds
        global_r = max(0, min(global_r, total_rows - 1))

        # 2) global row index → new section-relative coords
        if global_r < new_h:
            sp2["where"] = "thead"
            sp2["row"] = global_r
        else:
            sp2["where"] = "tbody"
            sp2["row"] = global_r - new_h

        out.append(sp2)

    return out

# ---------------- Load predictions & progress ----------------

if not PRED_JSON.exists():
    st.error(f"Predictions file not found:\n{PRED_JSON}"); st.stop()
with open(PRED_JSON, "r", encoding="utf-8") as f:
    preds_orig = json.load(f)

img_names = sorted(preds_orig.keys())
if not img_names:
    st.error("The pre-annotation file is empty."); st.stop()

# Build a mapping from stem (no extension) -> first index
name_stems = [Path(n).stem for n in img_names]
stem_to_first_idx = {}
for i, s in enumerate(name_stems):
    k = s.lower()
    if k not in stem_to_first_idx:
        stem_to_first_idx[k] = i

if PROG_JSON.exists():
    with open(PROG_JSON, "r", encoding="utf-8") as f:
        progress = json.load(f)
else:
    progress = {}

# ---------------- Session state ----------------
if "idx" not in st.session_state: st.session_state.idx = 0
if "table_idx" not in st.session_state: st.session_state.table_idx = 0
def set_idx(new_i: int):
    st.session_state.idx = max(0, min(len(img_names)-1, new_i))
    st.session_state.table_idx = 0  # reset table index on navigation

# ---------------- Progress helpers ----------------
def has_final(name: str) -> bool:
    stem = Path(name).stem
    return (FINAL_DIR / f"{stem}.json").exists()
def load_final_html(name: str) -> Optional[str]:
    p = FINAL_DIR / f"{Path(name).stem}.json"
    if not p.exists(): return None
    try:
        with open(p, "r", encoding="utf-8") as f:
            obj = json.load(f)
        return obj.get("html")
    except Exception:
        return None
def save_final_html(name: str, html: str):
    p = FINAL_DIR / f"{Path(name).stem}.json"
    print("Saving final HTML to", p)
    with open(p, "w", encoding="utf-8") as f:
        json.dump({"html": html}, f, ensure_ascii=False, indent=2)
def next_unedited_index(start: int = 0) -> Optional[int]:
    n = len(img_names)
    for k in range(start, n):
        if not has_final(img_names[k]): return k
    for k in range(0, start):
        if not has_final(img_names[k]): return k
    return None
def last_edited_index() -> Optional[int]:
    if not progress: return None
    candidates = [(name, progress.get(name)) for name in img_names if name in progress]
    if not candidates: return None
    candidates.sort(key=lambda x: x[1], reverse=True)
    return img_names.index(candidates[0][0])

# ---------------- Top navigation + status ----------------
total = len(img_names)
num_edited = sum(1 for n in img_names if has_final(n))
st.markdown(f"#### Progress: **{num_edited} / {total}** finalized")

nav1, nav2, nav3, nav4, nav5, nav6 = st.columns([1, 1, 1, 1, 3, 3])
with nav1:
    if st.button("⟨ Prev", use_container_width=True): set_idx(st.session_state.idx - 1)
with nav2:
    if st.button("Next ⟩", use_container_width=True): set_idx(st.session_state.idx + 1)
with nav3:
    j = next_unedited_index(st.session_state.idx)
    if st.button("⤴ Next unfinalized", use_container_width=True, disabled=(j is None)) and j is not None:
        set_idx(j)
with nav4:
    k = last_edited_index()
    if st.button("⤵ Jump to last finalized", use_container_width=True, disabled=(k is None)) and k is not None:
        set_idx(k)
with nav5:
    st.write(f"Item **{st.session_state.idx+1} / {total}**")
with nav6:
    # Two side-by-side forms: by index and by name (stem)
    left, right = st.columns(2)

    # --- Go by numeric index (existing) ---
    with left:
        with st.form("jump_form"):
            jump_num = st.number_input(
                "Go to image #",
                min_value=1,
                max_value=total,
                value=st.session_state.idx + 1,
                step=1,
                key="jump_to_image_num",
            )
            if st.form_submit_button("Go"):
                set_idx(int(jump_num) - 1)

    # --- Go by file stem (NEW) ---
    with right:
        with st.form("jump_name_form"):
            stem_input = st.text_input(
                "Go to name (no extension)",
                value="",
                placeholder="e.g., table_1603",
                key="jump_to_image_stem",
            )
            submit_name = st.form_submit_button("Go")
            if submit_name:
                q = (stem_input or "").strip().lower()
                if not q:
                    st.warning("Type a name (without extension).")
                else:
                    # Exact stem match first
                    idx = stem_to_first_idx.get(q)
                    if idx is not None:
                        set_idx(idx)
                    else:
                        # Fallback: single partial match -> jump; multiple -> hint; none -> warn
                        matches = [i for i, s in enumerate(name_stems) if q in s.lower()]
                        if len(matches) == 1:
                            set_idx(matches[0])
                        elif len(matches) > 1:
                            preview = ", ".join(name_stems[i] for i in matches[:8])
                            more = "…" if len(matches) > 8 else ""
                            st.warning(f"Multiple matches: {preview}{more}")
                        else:
                            st.warning(f"No sample found with name '{stem_input}'.")


# ---------------- Current item (NEWEST WINS – NO AUTO-PROMOTE) ----------------
img_name = img_names[st.session_state.idx]
stem = Path(img_name).stem
final_path = FINAL_DIR / f"{stem}.json"

pred_text = preds_orig.get(img_name, "") or ""
pred_tables = TABLE_RE.findall(pred_text)
if pred_tables:
    st.session_state.table_idx = min(st.session_state.table_idx, len(pred_tables) - 1)
pred_table_html = pred_tables[st.session_state.table_idx] if pred_tables else None
pred_mtime = PRED_JSON.stat().st_mtime if (PRED_JSON.exists() and pred_table_html) else -1

out_html = None; out_mtime = -1
if OUT_JSON.exists():
    try:
        with open(OUT_JSON, "r", encoding="utf-8") as f:
            out_map = json.load(f)
        out_html = out_map.get(img_name)
        out_mtime = OUT_JSON.stat().st_mtime if out_html else -1
    except Exception:
        pass

final_html_loaded = load_final_html(img_name)
final_mtime = final_path.stat().st_mtime if final_path.exists() else -1

# # Choose newest *to display*, but DO NOT write anything here
# candidates = []
# if final_html_loaded is not None: candidates.append((final_mtime, "final", final_html_loaded))
# if out_html: candidates.append((out_mtime, "out", out_html))
# if pred_table_html: candidates.append((pred_mtime, "pred", pred_table_html))

# if not candidates:
#     chosen_mtime, chosen_src, chosen_html = -1, "empty", "<table><thead></thead><tbody></tbody></table>"
# else:
#     candidates.sort(key=lambda x: x[0])
#     chosen_mtime, chosen_src, chosen_html = candidates[-1]

# source_is_final = (chosen_src == "final")
# table_html_original = chosen_html

# Priority: final > out_json > predictions
if final_html_loaded:
    chosen_src, chosen_html = "final", final_html_loaded
elif out_html:
    chosen_src, chosen_html = "out", out_html
elif pred_table_html:
    chosen_src, chosen_html = "pred", pred_table_html
else:
    chosen_src, chosen_html = "empty", "<table><thead></thead><tbody></tbody></table>"

source_is_final = (chosen_src == "final")
table_html_original = chosen_html

# ---------------- Parse current table → editor (MATRICES + SPANS) ----------------
head_mat, body_mat, parsed_spans = parse_table_html_with_spans(table_html_original)

state_key  = f"editdf_{st.session_state.idx}_{st.session_state.table_idx}"
span_key   = f"spans_{st.session_state.idx}_{st.session_state.table_idx}"
hrows_key  = f"header_rows_{st.session_state.idx}_{st.session_state.table_idx}"
grid_ver_key = f"grid_ver_{state_key}"
src_fingerprint_key = f"srcfinger_{state_key}"

if grid_ver_key not in st.session_state:
    st.session_state[grid_ver_key] = 0

# Re-init editor if underlying source (incl. spans) changed
cur_src_fingerprint = normalize_html_min(table_html_original or "")
if st.session_state.get(src_fingerprint_key) != cur_src_fingerprint:
    st.session_state[src_fingerprint_key] = cur_src_fingerprint
    st.session_state[hrows_key] = max(1, len(head_mat) or 1)
    # build DF with correct width
    width = 0
    for r in (head_mat or []): width = max(width, len(r))
    for r in (body_mat or []): width = max(width, len(r))
    cols = [f"C{i}" for i in range(1, max(1, width) + 1)]
    edit_df = pd.DataFrame((head_mat or []) + (body_mat or []), columns=cols) if (head_mat or body_mat) else pd.DataFrame([[""]], columns=["C1"])
    st.session_state[state_key] = edit_df.fillna("")
    st.session_state[span_key]  = list(parsed_spans)  # <-- hydrate spans from HTML
    st.session_state[grid_ver_key] += 1

edit_df     = st.session_state[state_key].copy().fillna("")
spans       = list(st.session_state[span_key])
header_rows = int(st.session_state[hrows_key])

edit_df     = st.session_state[state_key].copy().fillna("")
spans       = list(st.session_state[span_key])
header_rows = int(st.session_state[hrows_key])


# ---------------- ROW 1: Image | Preview (placeholders; content filled later) ----------------
st.subheader("Table image vs Render HTML")
col_img, col_prev = st.columns([1, 1.5])

MAX_PREVIEW_H = 560  # only a cap; not a fixed height

with col_img:
    badge = ("Final annotation", "#e6ffed", "#0a5c2d", "#a7f3d0") if source_is_final else ("Pre-annotation", "#eff6ff", "#1e3a8a", "#bfdbfe")
    st.markdown(
        f"<div style='margin-bottom:6px'>"
        f"<span style='display:inline-block;padding:4px 10px;border-radius:999px;"
        f"font-size:12px;font-weight:600;background:{badge[1]};color:{badge[2]};border:1px solid {badge[3]};'>{badge[0]}</span>"
        f"</div>",
        unsafe_allow_html=True,
    )
    st.markdown("**Table image**")

    img_path = IMAGES_DIR / img_name
    if img_path.exists():
        import base64, io
        pil_img = Image.open(img_path)
        buf = io.BytesIO(); pil_img.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")

        img_html = f"""
        <div style="overflow:auto; max-height:{MAX_PREVIEW_H}px;">
          <div style="display:inline-block; border:1px solid #d0d7de; border-radius:6px; background:#ffffff;">
            <img alt="{html_escape(img_name)}"
                 src="data:image/png;base64,{b64}"
                 style="display:block; height:auto; max-width:100%;" />
          </div>
        </div>
        <div style="font-size:12px;color:#64748b;margin-top:4px;">{html_escape(img_name)}</div>
        """
        st.markdown(img_html, unsafe_allow_html=True)
    else:
        st.error(f"Image not found: {img_path}")

with col_prev:
    st.markdown("**Render HTML (normalized + styled)**")
    # Placeholders we will fill after reading AgGrid data
    issues_placeholder = st.empty()
    preview_placeholder = st.empty()



# ---------------- ROW 2: Full-width Table editor (LIVE UPDATES) ----------------
st.subheader("Table editor")

col_ids = ["Row#"] + [c for c in edit_df.columns]
pinned_top = [{col_ids[i]: ("" if i == 0 else col_ids[i]) for i in range(len(col_ids))}]

grid_df = edit_df.copy()
grid_df.insert(0, "Row#", list(range(1, grid_df.shape[0] + 1)))

gob = GridOptionsBuilder.from_dataframe(grid_df)
gob.configure_default_column(editable=True, resizable=True, sortable=False, wrapText=True, autoHeight=True)
gob.configure_grid_options(
    singleClickEdit=True,
    stopEditingWhenCellsLoseFocus=True,
    enableRangeSelection=True,
    rowDragManaged=True,
    domLayout="normal",
    undoRedoCellEditing=True,
    undoRedoCellEditingLimit=200,
    enableFillHandle=True,
    pinnedTopRowData=pinned_top,
    alwaysShowVerticalScroll=True,
)
gob.configure_column("Row#", width=74, pinned="left", editable=False)
gob.configure_grid_options(headerHeight=26, rowHeight=24)  # compact defaults

GRID_KEY = f"grid_{state_key}"
row_px = 26  # smaller since fonts are smaller
grid_height = min(900, 140 + row_px * max(6, grid_df.shape[0] + 1))

# IMPORTANT: grid OUTSIDE any form + MODEL_CHANGED so edits trigger rerun
grid = AgGrid(
    grid_df,
    gridOptions=gob.build(),
    key=f"{GRID_KEY}_{st.session_state[grid_ver_key]}",
    height=grid_height,
    data_return_mode=DataReturnMode.AS_INPUT,
    update_mode=GridUpdateMode.MODEL_CHANGED,  # <- live refresh on value change
    fit_columns_on_grid_load=True,
    allow_unsafe_jscode=True,
    enable_enterprise_modules=False,
    reload_data=False,
    theme="balham",
)

# Pull edits -> drop tech cols, keep only our C* in order, then persist to session
grid_back = pd.DataFrame(grid["data"]).copy()
if "Row#" in grid_back.columns:
    grid_back = grid_back.drop(columns=["Row#"])
grid_back = grid_back[[c for c in grid_back.columns if str(c).startswith("C")]]
grid_back = grid_back.reindex(columns=list(edit_df.columns), fill_value="")
edit_df = grid_back.fillna("")
# --- Build current HTML & preview *after* we have the latest grid data ---
head_matrix = edit_df.iloc[:header_rows].fillna("").astype(str).values.tolist()
body_df     = edit_df.iloc[header_rows:].reset_index(drop=True).fillna("").astype(str)

cur_html = df_to_table_html_with_spans_any(head_matrix, body_df, st.session_state[span_key])
normalized_html = normalize_table_structure(cur_html, use_first_row_as_header=True)
issues, _, _ = validate_table_structure(normalized_html)
styled_preview = styled_preview_html(normalized_html, thicker_every_n=0)

# Fill the placeholders we created earlier (this lives in the same script run)
with col_prev:
    if issues:
        with issues_placeholder.expander(f"{len(issues)} structural issue(s) – click to expand", expanded=False):
            st.markdown("• " + "  \n• ".join(issues))
    else:
        issues_placeholder.empty()
    preview_placeholder.markdown(styled_preview, unsafe_allow_html=True)

st.session_state[state_key] = edit_df.copy()

# Save logic (buttons outside a form so grid loses focus and commits)
def save_current():
    head_matrix = edit_df.iloc[:header_rows].fillna("").astype(str).values.tolist()
    body_df     = edit_df.iloc[header_rows:].reset_index(drop=True).fillna("").astype(str)
    new_table_html = df_to_table_html_with_spans_any(head_matrix, body_df, st.session_state[span_key])
    save_final_html(img_name, new_table_html)
    progress[img_name] = datetime.now().strftime("%Y-%m-%dT%H:%M:%S")
    with open(PROG_JSON, "w", encoding="utf-8") as f:
        json.dump(progress, f, ensure_ascii=False, indent=2)


def use_pre_as_final():
    """Overwrite the final annotation with the current pre-annotation table."""
    global progress

    if not pred_table_html:
        st.warning("No pre-annotation table found for this sample.")
        return

    # Save the pre-annotation table as the final HTML
    save_final_html(img_name, pred_table_html)

    # Mark as saved in progress.json
    progress[img_name] = datetime.now().strftime("%Y-%m-%dT%H:%M:%S")
    with open(PROG_JSON, "w", encoding="utf-8") as f:
        json.dump(progress, f, ensure_ascii=False, indent=2)

    # Force a rerun so the app reloads this sample using the new final HTML
    st.rerun()


def remove_current():
    name = img_name
    stem = Path(name).stem

    # --- 1) Delete image file ---
    img_path = IMAGES_DIR / name
    try:
        if img_path.exists():
            img_path.unlink()
    except Exception as e:
        st.warning(f"Could not delete image file {img_path}: {e}")

    # --- 2) Delete final annotation JSON ---
    final_path = FINAL_DIR / f"{stem}.json"
    try:
        if final_path.exists():
            final_path.unlink()
    except Exception as e:
        st.warning(f"Could not delete final annotation {final_path}: {e}")

    # --- 3) Remove pre-annotation from PRED_JSON ---
    try:
        with open(PRED_JSON, "r", encoding="utf-8") as f:
            preds_map = json.load(f)
    except Exception:
        preds_map = {}

    if name in preds_map:
        del preds_map[name]
        try:
            with open(PRED_JSON, "w", encoding="utf-8") as f:
                json.dump(preds_map, f, ensure_ascii=False, indent=2)
        except Exception as e:
            st.error(f"Could not write updated predictions file: {e}")

    # --- 4) Remove edited pre-annotation from OUT_JSON (if present) ---
    if OUT_JSON.exists():
        try:
            with open(OUT_JSON, "r", encoding="utf-8") as f:
                out_map = json.load(f)
        except Exception:
            out_map = {}
        if name in out_map:
            del out_map[name]
            try:
                with open(OUT_JSON, "w", encoding="utf-8") as f:
                    json.dump(out_map, f, ensure_ascii=False, indent=2)
            except Exception as e:
                st.warning(f"Could not write updated OUT_JSON: {e}")

    # --- 5) Remove from progress.json ---
    if name in progress:
        del progress[name]
        try:
            with open(PROG_JSON, "w", encoding="utf-8") as f:
                json.dump(progress, f, ensure_ascii=False, indent=2)
        except Exception as e:
            st.warning(f"Could not write updated progress file: {e}")

    # --- 6) Move index to "next" sample and rerun ---
    total_before = len(img_names)
    cur_idx = st.session_state.idx

    if total_before <= 1:
        # We just removed the last sample; nothing left
        st.session_state.idx = 0
    else:
        # If we removed the last item, go to previous one,
        # otherwise stay at same index (which becomes the next sample)
        if cur_idx >= total_before - 1:
            st.session_state.idx = total_before - 2
        else:
            st.session_state.idx = cur_idx

    st.session_state.table_idx = 0
    st.rerun()


btns1, btns2, btns3, btns4 = st.columns(4)

if btns1.button("💾 Save", key=f"save_{state_key}"):
    save_current()
    st.rerun()

if btns2.button("💾 Save & Next", key=f"savenext_{state_key}"):
    save_current()
    set_idx(st.session_state.idx + 1)
    st.rerun()

# New: replace final annotation with pre-annotation
use_pre_disabled = not bool(pred_table_html)
if btns3.button("⟲ Use pre-annotation", key=f"use_pre_{state_key}", disabled=use_pre_disabled):
    use_pre_as_final()

if btns4.button("🗑️ Remove sample", key=f"remove_{state_key}"):
    remove_current()



# ---- Row/column operations (unchanged behavior, still updates spans) ----
with st.expander("Row/column operations"):
    with st.form(f"ops_form_{state_key}", clear_on_submit=False):
        c1, c2 = st.columns(2)
        n_rows = int(edit_df.shape[0]); n_cols = int(edit_df.shape[1])
        with c1:
            row_ui = st.number_input("Row (1-based across the whole table)", 1, max(1, n_rows), 1, 1, key=f"row_input_{state_key}")
        with c2:
            col_ui = st.number_input("Col (1-based)", 1, max(1, n_cols), 1, 1, key=f"col_input_{state_key}")

        a1, a2, a3, a4 = st.columns(4)
        with a1:
            add_row_above = st.form_submit_button("➕ Row above")
            add_col_left  = st.form_submit_button("➕ Col left")
        with a2:
            add_row_below = st.form_submit_button("➕ Row below")
            add_col_right = st.form_submit_button("➕ Col right")
        with a3:
            dup_row_up    = st.form_submit_button("⧉ Duplicate row ↑")
            dup_col_left  = st.form_submit_button("⧉ Duplicate col ⇦")
        with a4:
            dup_row_down  = st.form_submit_button("⧉ Duplicate row ↓")
            dup_col_right = st.form_submit_button("⧉ Duplicate col ⇨")

        del_row = st.form_submit_button("🗑️ Delete row")
        del_col = st.form_submit_button("🗑️ Delete col")

        def insert_row_exact(df: pd.DataFrame, at: int, copy_from: Optional[int] = None) -> pd.DataFrame:
            at = max(0, min(int(at), df.shape[0]))
            if df.shape[0] == 0: return pd.DataFrame([[""] * df.shape[1]], columns=df.columns)
            row_data = (df.iloc[int(copy_from)].to_dict() if copy_from is not None else {c: "" for c in df.columns})
            top = df.iloc[:at]; bottom = df.iloc[at:]
            return pd.concat([top, pd.DataFrame([row_data]), bottom], ignore_index=True)

        def insert_col_exact(df: pd.DataFrame, pos: int, copy_from_col: Optional[int], *, right: bool) -> pd.DataFrame:
            pos = int(pos) + (1 if right else 0); pos = max(0, min(pos, df.shape[1]))
            vals = (df.iloc[:, int(copy_from_col)].astype(str).tolist() if copy_from_col is not None else [""] * df.shape[0])
            pre = df.copy(); pre.insert(loc=pos, column="__NEW__", value=vals, allow_duplicates=True)
            pre.columns = [f"C{i}" for i in range(1, pre.shape[1] + 1)]
            return pre

        try: target_row = int(row_ui) - 1
        except: target_row = 0
        target_row = max(0, min(target_row, n_rows - 1))

        try: target_col = int(col_ui) - 1
        except: target_col = 0
        target_col = max(0, min(target_col, n_cols - 1))

        changed = False
        header_before = int(header_rows)

        if del_row:
            n_rows_now = int(edit_df.shape[0]); r = max(0, min(target_row, n_rows_now - 1))
            if n_rows_now <= 1:
                st.warning("Cannot delete the last remaining row.")
            else:
                if r < header_before:
                    spans = adjust_spans_row_delete(spans, "thead", r)
                    header_rows = max(0, header_before - 1)
                else:
                    spans = adjust_spans_row_delete(spans, "tbody", r - header_before)
                keep = [i for i in range(n_rows_now) if i != r]
                if len(keep) != n_rows_now:
                    edit_df = edit_df.iloc[keep].reset_index(drop=True); changed = True

        if del_col:
            n_cols_now = int(edit_df.shape[1]); c = max(0, min(target_col, n_cols_now - 1))
            if n_cols_now <= 1:
                st.warning("Cannot delete the last remaining column.")
            else:
                spans = adjust_spans_col_delete(spans, c)
                keep = [col for i, col in enumerate(edit_df.columns) if i != c]
                if len(keep) != n_cols_now:
                    edit_df = edit_df[keep].copy()
                    edit_df.columns = [f"C{i}" for i in range(1, edit_df.shape[1] + 1)]
                    changed = True

        if add_row_above:
            at = target_row
            if at < header_before:
                spans = adjust_spans_row_insert(spans, "thead", at); header_rows = header_before + 1
            else:
                spans = adjust_spans_row_insert(spans, "tbody", at - header_before)
            edit_df = insert_row_exact(edit_df, at, copy_from=None); changed = True

        if add_row_below:
            at = target_row + 1
            if target_row < header_before:
                spans = adjust_spans_row_insert(spans, "thead", at); header_rows = header_before + 1
            else:
                spans = adjust_spans_row_insert(spans, "tbody", at - header_before)
            edit_df = insert_row_exact(edit_df, at, copy_from=None); changed = True

        if dup_row_up:
            at = target_row
            if at < header_before:
                spans = adjust_spans_row_insert(spans, "thead", at); header_rows = header_before + 1
            else:
                spans = adjust_spans_row_insert(spans, "tbody", at - header_before)
            edit_df = insert_row_exact(edit_df, at, copy_from=target_row); changed = True

        if dup_row_down:
            at = target_row + 1
            if target_row < header_before:
                spans = adjust_spans_row_insert(spans, "thead", at); header_rows = header_before + 1
            else:
                spans = adjust_spans_row_insert(spans, "tbody", at - header_before)
            edit_df = insert_row_exact(edit_df, at, copy_from=target_row); changed = True

        if add_col_left:
            spans = adjust_spans_col_insert(spans, target_col, right=False)
            edit_df = insert_col_exact(edit_df, target_col, copy_from_col=None, right=False); changed = True
        if add_col_right:
            spans = adjust_spans_col_insert(spans, target_col, right=True)
            edit_df = insert_col_exact(edit_df, target_col, copy_from_col=None, right=True); changed = True
        if dup_col_left:
            spans = adjust_spans_col_insert(spans, target_col, right=False)
            edit_df = insert_col_exact(edit_df, target_col, copy_from_col=target_col, right=False); changed = True
        if dup_col_right:
            spans = adjust_spans_col_insert(spans, target_col, right=True)
            edit_df = insert_col_exact(edit_df, target_col, copy_from_col=target_col, right=True); changed = True

        if changed:
            st.session_state[span_key]   = spans
            st.session_state[state_key]  = edit_df.copy()
            st.session_state[hrows_key]  = int(max(0, min(header_rows, edit_df.shape[0])))
            st.session_state[grid_ver_key] += 1
            st.rerun()


# ---- Header rows control (<thead> vs <tbody>) ----
with st.expander("Header rows (<thead>)"):
    st.caption("Choose how many of the top rows are treated as <thead> (header).")

    max_header_rows = int(edit_df.shape[0])
    current_header_rows = int(header_rows)

    new_header_rows = st.number_input(
        "Number of header rows (top rows)",
        min_value=0,
        max_value=max_header_rows,
        value=current_header_rows,
        step=1,
        key=f"header_rows_input_{state_key}",
    )

    apply_hdr = st.button("Apply header rows", key=f"apply_header_rows_{state_key}")

    if apply_hdr and new_header_rows != current_header_rows:
        # remap spans so they stay with the same logical rows
        spans_remapped = remap_spans_for_header_change(
            list(st.session_state[span_key]),
            old_header_rows=current_header_rows,
            new_header_rows=int(new_header_rows),
            total_rows=int(edit_df.shape[0]),
        )
        st.session_state[span_key] = spans_remapped
        st.session_state[hrows_key] = int(new_header_rows)
        st.session_state[grid_ver_key] += 1
        st.rerun()


# ---- Spanning operations (unchanged UI; works now because spans are hydrated) ----
with st.expander("Spanning operations"):
    st.caption(f"Rows are 1-based over the whole table. Top {header_rows} row(s) are header (<thead>).")
    mcol1, mcol2, mcol3, mcol4, mcol5 = st.columns(5)
    total_rows = int(edit_df.shape[0]); total_cols = int(edit_df.shape[1])
    with mcol1: row_ui = st.number_input("Row", 1, max(1, total_rows), 1, 1, key=f"span_row_any_{state_key}")
    with mcol2: col_ui = st.number_input("Col", 1, max(1, total_cols), 1, 1, key=f"span_col_any_{state_key}")
    with mcol3: m_rs = st.number_input("rowspan", 1, max(1, total_rows), 1, 1, key=f"span_rowspan_any_{state_key}")
    with mcol4: m_cs = st.number_input("colspan", 1, max(1, total_cols), 1, 1, key=f"span_colspan_any_{state_key}")
    with mcol5: do_toggle = st.button("Merge/Unmerge", key=f"span_toggle_{state_key}")

    if do_toggle:
        r1 = int(row_ui) - 1; c0 = int(col_ui) - 1
        if r1 < header_rows:
            where, r0 = "thead", r1
        else:
            where, r0 = "tbody", r1 - header_rows
        new_rec = {"where": where, "row": int(r0), "col": int(c0), "rowspan": int(m_rs), "colspan": int(m_cs)}
        spans = list(st.session_state.get(span_key, []))
        def same_pos(sp): return sp.get("where", "tbody") == where and int(sp["row"]) == int(r0) and int(sp["col"]) == int(c0)
        before = len(spans)
        spans = [sp for sp in spans if not same_pos(sp)]
        if len(spans) == before:
            spans.append(new_rec); st.success(f"Merged at {where} (row={row_ui}, col={col_ui}) → rowspan={m_rs}, colspan={m_cs}")
        else:
            st.info(f"Unmerged at {where} (row={row_ui}, col={col_ui})")
        st.session_state[span_key] = spans; st.rerun()

# --- Status badge (reuse cur_html built above) ---
saved_table_html = load_final_html(img_name) or ""
orig_table_html  = (pred_table_html or "")
cur_norm   = normalize_html_min(cur_html)
saved_norm = normalize_html_min(saved_table_html)
orig_norm  = normalize_html_min(orig_table_html)
if cur_norm == saved_norm and saved_norm == orig_norm:
    badge_text, bg, fg, bd = "Original (not saved)", "#fff1f2", "#9f1239", "#fecdd3"
elif cur_norm == saved_norm and saved_norm != orig_norm:
    badge_text, bg, fg, bd = "Saved", "#e6ffed", "#0a5c2d", "#a7f3d0"
else:
    badge_text, bg, fg, bd = "Unsaved changes", "#fffbeb", "#92400e", "#fde68a"
last_saved = progress.get(img_name, "")
st.markdown(
    f"<span style='display:inline-block;padding:4px 10px;border-radius:999px;font-size:12px;font-weight:600;"
    f"background:{bg};color:{fg};border:1px solid {bd};'>{badge_text}</span>"
    + (f"<span style='color:#64748b;font-size:12px;margin-left:8px;'>Last saved: {last_saved}</span>" if last_saved else ""),
    unsafe_allow_html=True
)

# ---------------- Read-only sources ----------------
with st.expander("Source texts (read-only)"):
    st.caption("Final (source of truth)")
    st.text_area("final_html", saved_table_html, height=140, disabled=True)
    st.caption(f"Pre-annotation (table #{st.session_state.table_idx + 1})")
    st.text_area("prediction", preds_orig.get(img_name, ""), height=140, disabled=True)
    if OUT_JSON.exists():
        try:
            with open(OUT_JSON, "r", encoding="utf-8") as f:
                _tmp = json.load(f); _out = _tmp.get(img_name, "")
            if _out:
                st.caption("Legacy edited OUT_JSON entry (if any)")
                st.text_area("out_json_entry", _out, height=120, disabled=True)
        except Exception:
            pass
