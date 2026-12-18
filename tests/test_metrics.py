import json

import pytest

from dentab.metrics import adjacency_prf, evaluate_tqa, evaluate_tsr, grits_top_score
from dentab.metrics.tqa import normalize_answer
from dentab.parsing import parse_answers

GT = "<table><thead><tr><td>A</td><td>B</td></tr></thead><tbody><tr><td>1</td><td>2</td></tr></tbody></table>"


def test_teds_identity_and_empty():
    pytest.importorskip("apted")
    from dentab.metrics import teds_score

    assert teds_score(GT, GT) == pytest.approx(1.0)
    assert teds_score(GT, "") == 0.0
    assert teds_score(GT, "<table></table>", structure_only=True) == 0.0
    assert 0.0 < teds_score(GT, GT.replace("<td>2</td>", "<td>3</td>")) < 1.0


def test_grits_and_adjacency():
    assert grits_top_score(GT, GT) == pytest.approx(1.0)
    assert grits_top_score(GT, "") == 0.0
    assert adjacency_prf(GT, GT) == (1.0, 1.0, 1.0)


def test_normalize_answer():
    assert normalize_answer(" 356,00 € ") == normalize_answer("356,00")
    assert normalize_answer("A ,B") == "a,b"
    assert normalize_answer("12,50") != normalize_answer("12.50")


@pytest.mark.parametrize(
    "raw",
    [
        '{"answers": ["1", "2"]}',
        '```json\n{"answers": ["1", "2"]}\n```',
        'Sure! {"answers": ["1", "2"]} Hope it helps.',
        '["1", "2"]',
        "Q1: 1\nQ2: 2",
    ],
)
def test_parse_answers(raw):
    assert parse_answers(raw, 2) == ["1", "2"]


def test_parse_answers_pads_and_truncates():
    assert parse_answers('{"answers": ["x"]}', 3) == ["x", "", ""]
    assert parse_answers('{"answers": ["a", "b", "c"]}', 2) == ["a", "b"]
    assert parse_answers("", 1) == [""]


def _labels():
    return {
        "t1.png": {
            "questions": ["q1", "q2"],
            "answers": ["10,00 €", "x"],
            "categories": ["aggregation_sum", "kth_row_value"],
        }
    }


def test_evaluate_tqa_flat_and_nested(tmp_path):
    flat = {"t1.png": {"answers": ["10,00", "y"]}}
    assert evaluate_tqa(_labels(), flat)["accuracy"] == 0.5
    nested = {"org/model": flat}
    report = evaluate_tqa(_labels(), nested)  # single model: selected automatically
    assert report["accuracy"] == 0.5
    assert report["by_category"]["aggregation_sum"]["correct"] == 1
    with pytest.raises(ValueError):
        evaluate_tqa(_labels(), {"a": flat, "b": flat})
    assert evaluate_tqa(_labels(), {"a": flat, "b": {}}, "a")["accuracy"] == 0.5


def test_evaluate_tsr_reports_missing(tmp_path):
    ann = tmp_path / "ann.csv"
    ann.write_text(f'filename,html\nt1.png,"{GT}"\nt2.png,"{GT}"\n', encoding="utf-8")
    preds = tmp_path / "pred.json"
    preds.write_text(json.dumps({"m": {"t1.png": GT}}), encoding="utf-8")
    report = evaluate_tsr(ann, preds, include_grits=False) if _has_apted() else None
    if report:
        assert report["num_missing"] == 1
        assert report["metrics"]["teds"] == pytest.approx(0.5)


def _has_apted():
    try:
        import apted  # noqa: F401
    except ImportError:
        return False
    return True
