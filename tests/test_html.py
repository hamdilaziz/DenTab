from dentab.html_utils import validate_table_html,sanitize_table_html

def test_strict_html():
    h='<table><thead><tr><td>A</td><td>B</td></tr></thead><tbody><tr><td colspan="2">x</td></tr></tbody></table>'
    ok,issues=validate_table_html(h); assert ok,issues

def test_sanitize():
    h=sanitize_table_html('<table><thead><tr><th><strong>A</strong></th></tr></thead><tbody><tr><td style="x">1</td></tr></tbody></table>')
    assert '<th>' not in h and '<th ' not in h and '<strong' not in h and 'style=' not in h
