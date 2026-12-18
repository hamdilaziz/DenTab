from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

from dentab.backends.base import Backend
from dentab.tasks.tqa import run_image_tqa, run_oracle_tqa
from dentab.tasks.tsr import run_tsr


class FakeBackend(Backend):
    def generate_text(self, system, user, max_new_tokens=512):
        return '{"answers": ["ok"]}'

    def generate_image(self, image, system, user, max_new_tokens=4096):
        if "TABLE STRUCTURE RECOGNITION" in system:
            return "<table><thead><tr><td>A</td></tr></thead><tbody><tr><td>1</td></tr></tbody></table>"
        return '{"answers": ["ok"]}'


def _fixture(tmp_path: Path):
    image_dir = tmp_path / "images"
    image_dir.mkdir()
    Image.new("RGB", (32, 16), "white").save(image_dir / "table_0001.png")

    qa = {
        "table_0001.png": {
            "questions": ["Example question?"],
            "answers": ["ok"],
            "categories": ["lookup_by_header"],
        }
    }
    qa_path = tmp_path / "qa.json"
    qa_path.write_text(json.dumps(qa), encoding="utf-8")

    ann_path = tmp_path / "annotations.csv"
    ann_path.write_text(
        "filename,html\n"
        'table_0001.png,"<table><thead><tr><td>A</td></tr></thead><tbody><tr><td>1</td></tr></tbody></table>"\n',
        encoding="utf-8",
    )
    return image_dir, qa_path, ann_path


def test_tsr_and_tqa_tasks_end_to_end(tmp_path):
    image_dir, qa_path, ann_path = _fixture(tmp_path)
    backend = FakeBackend("fake/model")

    tsr_out = tmp_path / "tsr"
    predictions = run_tsr(backend, image_dir, tsr_out)
    assert predictions["table_0001.png"].startswith("<table>")
    assert (tsr_out / "meta.json").exists()

    tqa_out = tmp_path / "tqa"
    run_image_tqa(backend, image_dir, qa_path, tqa_out)
    image_pred = json.loads((tqa_out / "predictions.json").read_text(encoding="utf-8"))
    assert image_pred["fake/model"]["table_0001.png"]["answers"] == ["ok"]

    oracle_out = tmp_path / "oracle"
    run_oracle_tqa(backend, ann_path, qa_path, oracle_out)
    oracle_pred = json.loads((oracle_out / "predictions.json").read_text(encoding="utf-8"))
    assert oracle_pred["fake/model"]["table_0001.png"]["answers"] == ["ok"]
    assert (oracle_out / "meta.json").exists()


def test_router_html_smoke():
    from dentab.router import run_router_on_html

    backend = FakeBackend("fake/model")
    html = (
        "<table><thead><tr><td>Item</td><td>Amount</td></tr></thead>"
        "<tbody><tr><td>A</td><td>1</td></tr><tr><td>B</td><td>2</td></tr></tbody></table>"
    )
    result = run_router_on_html(
        backend,
        html,
        ["What is the sum of “Amount”?"],
        allowed_categories=["aggregation_sum"],
        config={"use_model_router": False, "use_model_planner": False},
    )
    assert result["answers"] == ["3,00"]
    assert result["debug"][0]["chosen"] == "router"
