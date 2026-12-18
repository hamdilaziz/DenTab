import json
from pathlib import Path

ROOT = Path(__file__).parents[1]


def test_examples_are_self_consistent():
    qa = json.loads((ROOT / "examples" / "sample_qa_labels.json").read_text(encoding="utf-8"))
    pre = json.loads((ROOT / "examples" / "pre_annotations.json").read_text(encoding="utf-8"))
    images = {p.name for p in (ROOT / "assets" / "samples").glob("*.png")}
    assert set(qa) <= images
    assert set(pre) <= images
    for payload in qa.values():
        assert len(payload["questions"]) == len(payload["answers"]) == len(payload["categories"])


def test_public_links_are_present():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "https://zenodo.org/records/25398008" in readme
    assert "https://link.springer.com/chapter/10.1007/978-3-032-31663-9_18" in readme
