from dentab.html_utils import extract_table_html, sanitize_table_html, table_grid_stats, validate_table_html


def test_strict_html():
    h = '<table><thead><tr><td>A</td><td>B</td></tr></thead><tbody><tr><td colspan="2">x</td></tr></tbody></table>'
    ok, issues = validate_table_html(h)
    assert ok, issues


def test_sanitize():
    h = sanitize_table_html(
        '<table><thead><tr><th><strong>A</strong></th></tr></thead><tbody><tr><td style="x">1</td></tr></tbody></table>'
    )
    assert "<th>" not in h and "<th " not in h and "<strong" not in h and "style=" not in h


def test_sanitize_keeps_word_boundaries():
    h = sanitize_table_html("<table><tr><td>Code<br/>GAM</td><td>Soins\ndentaires</td></tr></table>")
    assert "<td>Code GAM</td>" in h
    assert "<td>Soins dentaires</td>" in h


def test_truncated_and_fenced_output_is_kept():
    raw = "```html\n<table><tr><td>A</td></tr><tr><td>B"
    assert extract_table_html(raw).endswith("</table>")
    assert "<td>B</td>" in sanitize_table_html(raw)
    assert extract_table_html("no table here") == "<table></table>"


def test_grid_stats_with_spans():
    h = (
        "<table><thead><tr><td rowspan='2'>A</td><td colspan='2'>B</td></tr><tr><td>b1</td><td>b2</td></tr></thead>"
        "<tbody><tr><td>1</td><td>2</td><td>3</td></tr></tbody></table>"
    )
    assert table_grid_stats(h) == {"rows": 3, "cols": 3, "spanning_cells": 2}
    assert validate_table_html(h)[0]


def test_validate_detects_problems():
    ragged = "<table><thead><tr><td>A</td><td>B</td></tr></thead><tbody><tr><td>1</td></tbody></table>"
    assert not validate_table_html(ragged)[0]
    overlap = (
        "<table><thead><tr><td rowspan='2'>A</td><td>B</td></tr></thead>"
        "<tbody><tr><td colspan='2'>x</td></tr></tbody></table>"
    )
    assert not validate_table_html(overlap)[0]
    assert not validate_table_html("<table><tr><td>A</td></tr></table>")[0]  # no thead/tbody
