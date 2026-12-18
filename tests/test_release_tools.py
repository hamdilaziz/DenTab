import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
from PIL import Image

from dentab.release import (
    MAX_SIDE,
    annotation_record,
    check_release,
    release_size,
    to_release_image,
    write_release_metadata,
)

ROOT = Path(__file__).parents[1]
HTML = "<table><thead><tr><td>A</td><td>B</td></tr></thead><tbody><tr><td colspan='2'>1</td></tr></tbody></table>"


def test_release_size_caps_longest_side():
    assert release_size(3508, 662) == (2048, 386)
    assert release_size(1248, 549) == (1248, 549)
    assert max(release_size(1000, 5000)) == MAX_SIDE


def test_to_release_image_is_rgb_and_capped():
    out = to_release_image(Image.new("L", (4096, 100)))
    assert out.mode == "RGB" and out.size == (2048, 50)


def _release(tmp_path):
    root = tmp_path / "release"
    (root / "images").mkdir(parents=True)
    rows = []
    for name, split in [("table_0001.png", "train"), ("table_0002.png", "test")]:
        Image.new("RGB", (300, 120), "white").save(root / "images" / name)
        rows.append(annotation_record(name, HTML, split, (300, 120)))
    qa = {"table_0002.png": {"questions": ["q"], "answers": ["1"], "categories": ["kth_row_value"]}}
    write_release_metadata(root, pd.DataFrame(rows), qa)
    return root


def test_release_metadata_roundtrip(tmp_path):
    root = _release(tmp_path)
    assert check_release(root) == []
    ann = pd.read_csv(root / "annotations.csv")
    assert ann.loc[0, "width"] == 300 and ann.loc[0, "height"] == 120
    assert (root / "train.csv").exists() and (root / "test.csv").exists()
    stats = json.loads((root / "dataset_stats.json").read_text())
    assert stats["num_tables"] == 2 and stats["qa_pairs"] == 1 and stats["tables_with_spans"] == 2
    assert "images/table_0002.png" in (root / "SHA256SUMS.txt").read_text()


def test_replace_release_samples(tmp_path):
    root = _release(tmp_path)
    src = tmp_path / "new.jpeg"
    Image.new("RGB", (4000, 1000), "white").save(src)
    new_html = "<table><thead><tr><td>X</td></tr></thead><tbody><tr><td>9</td></tr></tbody></table>"
    plan = tmp_path / "plan.json"
    plan.write_text(
        json.dumps(
            [
                {
                    "filename": "table_0002.png",
                    "source_image": str(src),
                    "html": new_html,
                    "qa": {"questions": ["q?"], "answers": ["9"], "categories": ["kth_row_value"]},
                }
            ]
        )
    )
    script = ROOT / "scripts" / "replace_release_samples.py"
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(ROOT / "src"), os.environ.get("PYTHONPATH", "")])}
    subprocess.run([sys.executable, str(script), "--release", str(root), "--plan", str(plan)], check=True, env=env)
    ann = pd.read_csv(root / "annotations.csv").set_index("filename")
    assert ann.loc["table_0002.png", "html"] == new_html
    assert (ann.loc["table_0002.png", "width"], ann.loc["table_0002.png", "height"]) == (2048, 512)
    assert ann.loc["table_0002.png", "set_name"] == "test"
    with Image.open(root / "images" / "table_0002.png") as image:
        assert image.size == (2048, 512)
    qa = json.loads((root / "qa_labels.json").read_text())
    assert qa["table_0002.png"]["answers"] == ["9"]
    assert check_release(root) == []
