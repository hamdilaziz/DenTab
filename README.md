<p align="center">
  <img src="assets/header.svg" alt="DenTab — real-world table recognition and visual QA" width="100%" />
</p>

<p align="center">
  <a href="https://link.springer.com/chapter/10.1007/978-3-032-31663-9_18"><img src="https://img.shields.io/badge/Paper-Springer%20PR%202027-1f6f43?style=for-the-badge&logo=springer&logoColor=white" alt="Springer paper"/></a>
  <a href="https://zenodo.org/records/25398008"><img src="https://img.shields.io/badge/Dataset-Zenodo-1682D4?style=for-the-badge&logo=zenodo&logoColor=white" alt="Zenodo dataset"/></a>
  <a href="https://github.com/hamdilaziz/DenTab/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/hamdilaziz/DenTab/ci.yml?branch=main&style=for-the-badge&label=CI&logo=githubactions&logoColor=white" alt="CI status"/></a>
</p>
<p align="center">
  <img src="https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-3776AB?logo=python&logoColor=white" alt="Python 3.10–3.12"/>
  <a href="LICENSE"><img src="https://img.shields.io/badge/code-Apache%202.0-4c1" alt="Apache 2.0"/></a>
  <img src="https://img.shields.io/badge/backends-vLLM%20%7C%20🤗%20Transformers-orange" alt="vLLM and Transformers backends"/>
  <a href="https://github.com/astral-sh/ruff"><img src="https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json" alt="Ruff"/></a>
</p>

<p align="center">
  <a href="#-quick-start"><b>Quick start</b></a> ·
  <a href="#-the-dataset"><b>Dataset</b></a> ·
  <a href="#-benchmarks"><b>Benchmarks</b></a> ·
  <a href="#-table-router"><b>Table Router</b></a> ·
  <a href="#%EF%B8%8F-annotation-studio"><b>Annotation Studio</b></a> ·
  <a href="#-citation"><b>Citation</b></a>
</p>

**DenTab** is a benchmark for **Table Structure Recognition (TSR)** and **Table Visual Question Answering (TableVQA)** on real-world French dental estimates (*devis dentaires*). Perception and reasoning are evaluated on the *same* noisy administrative table crops, so you can measure when an accurate table reconstruction does — or does not — translate into correct answers.

> [!NOTE]
> **News**
> - **2026-12** — Dataset **v1.1** on Zenodo ([DOI 10.5281/zenodo.25398008](https://doi.org/10.5281/zenodo.25398008)): tables showing personal information were replaced, and image metadata (`width`/`height`) and checksums were corrected. See the [changelog](CHANGELOG.md).
> - **2026** — DenTab is published in *Pattern Recognition* (Springer, LNCS), pp. 265–279.

---

## 🚀 Quick start

```bash
git clone https://github.com/hamdilaziz/DenTab.git && cd DenTab
pip install -e '.[vllm,eval]'          # or '.[hf,eval]' for 🤗 Transformers

# download and unzip the dataset from Zenodo into data/
dentab tsr      --backend vllm --model Qwen/Qwen3-VL-8B-Instruct --images data/images --output outputs/tsr
dentab eval-tsr --annotations data/test.csv --predictions outputs/tsr/predictions.json
```

Every experiment of the paper is one `dentab <command>` away — run `dentab --help` for the full list.

```mermaid
flowchart LR
    I[🖼️ table image] -->|dentab tsr| H[HTML table]
    I -->|dentab tqa| A[answers]
    G[📄 ground-truth HTML] -->|dentab oracle-tqa| A
    I -->|dentab robustness| D[TSR under<br/>6 degradations]
    I & G -->|dentab router| R[Table Router<br/>answers]
    H -->|dentab eval-tsr| M1[(TEDS · S-TEDS<br/>GriTS-Top · Adjacency)]
    A & R -->|dentab eval-tqa| M2[(exact-match<br/>per category)]
```

---

## 📊 The dataset

<table>
<tr>
<td width="46%" valign="top">

| | DenTab |
|---|---:|
| Table images | **2,000** |
| Train / test | **1,600 / 400** |
| TableVQA pairs (test) | **2,208** |
| QA categories | **11** |
| Median table size | **11 columns × 5 rows** |
| Tables with merged cells | **66.3 %** |
| Max image side | **2048 px** |

</td>
<td width="54%" valign="top">

**Download:** [zenodo.org/records/25398008](https://zenodo.org/records/25398008) · DOI [10.5281/zenodo.25398008](https://doi.org/10.5281/zenodo.25398008)

```text
DenTab/
├── images/              table_0001.png … table_2000.png
├── annotations.csv      strict HTML for all tables
├── train.csv / test.csv the official split
├── qa_labels.json       2,208 TableVQA pairs (test)
├── dataset_stats.json
└── SHA256SUMS.txt
```

Verify a download with `dentab check-release data/`.

</td>
</tr>
</table>

<p align="center">
  <img src="assets/figures/devis_samples.svg" width="92%" alt="Representative DenTab tables"/>
</p>

Ground truth follows a **strict HTML grammar**: only `<table>`, `<thead>`, `<tbody>`, `<tr>`, `<td>`, with positive-integer `rowspan`/`colspan`. Images are RGB PNGs; images whose longest side exceeded 2048 px were downscaled (Lanczos) to 2048 px. Details: [`docs/DATASET.md`](docs/DATASET.md).

<details>
<summary><b>📈 Structure statistics</b></summary>
<br/>
<p align="center">
  <img src="assets/figures/column_distribution.png" width="49%" alt="Column distribution"/>
  <img src="assets/figures/spanning_cells.png" width="49%" alt="Merged-cell distribution"/>
</p>
</details>

<details>
<summary><b>❓ The 11 TableVQA categories</b></summary>
<br/>
<p align="center"><img src="assets/figures/qa_categories.png" width="88%" alt="QA category distribution"/></p>

| Category | What it tests | Count |
|---|---|---:|
| `lookup_by_header` | Retrieve one cell using another column as the row key | 250 |
| `lookup_list_by_header` | Retrieve all matching cells in table order | 220 |
| `kth_row_value` | Retrieve a value from an indexed data row | 250 |
| `aggregation_sum` | Sum a numeric column | 220 |
| `aggregation_sum_conditional` | Sum after a row condition | 200 |
| `comparison_argmax` | Return the row/cell associated with a maximum | 190 |
| `comparison_argmax_rows` | Return all rows tied for a maximum | 90 |
| `consistency_diff_total` | Compute the difference between two totals | 210 |
| `count_equals` | Count rows matching a value | 250 |
| `na_from_empty` | Resolve an explicitly empty target cell | 128 |
| `total_row_value` | Read a value from a total/subtotal row | 200 |

</details>

---

## 🧪 Benchmarks

Hugging Face and vLLM backends share the same prompts, parsing and output format. Runs are **resumable**: re-running a command skips samples already in the output.

| Experiment | Command | Input |
|---|---|---|
| Table Structure Recognition | `dentab tsr` | image |
| Image-based TableVQA | `dentab tqa` | image + questions |
| Oracle-HTML TableVQA | `dentab oracle-tqa` | ground-truth HTML + questions |
| TSR robustness | `dentab robustness` | degraded images |
| Table Router | `dentab router` | image or ground-truth HTML |
| TSR evaluation | `dentab eval-tsr` | `test.csv` + predictions |
| TableVQA evaluation | `dentab eval-tqa` | `qa_labels.json` + predictions |
| Robustness evaluation | `dentab eval-robustness` | `test.csv` + prediction folder |

<details open>
<summary><b>Example commands</b></summary>

```bash
# TableVQA from images
dentab tqa --backend vllm --model Qwen/Qwen3-VL-8B-Instruct \
  --images data/images --qa data/qa_labels.json --output outputs/tqa/qwen3vl8b
dentab eval-tqa --labels data/qa_labels.json --predictions outputs/tqa/qwen3vl8b/predictions.json

# TableVQA from ground-truth HTML (perception removed)
dentab oracle-tqa --backend hf --model google/gemma-3-12b-it \
  --annotations data/test.csv --qa data/qa_labels.json --output outputs/oracle/gemma3_12b

# Robustness: JPEG, downscaling, blur, noise, rotation and occlusion (deterministic per image)
dentab robustness --backend vllm --model Qwen/Qwen3-VL-8B-Instruct \
  --images data/images --output outputs/robustness/qwen3vl8b --seed 2025
dentab eval-robustness --annotations data/test.csv --predictions-dir outputs/robustness/qwen3vl8b
```

</details>

> [!TIP]
> Evaluate TSR on **`test.csv`** (not `annotations.csv`): tables without a prediction count as empty, and `eval-tsr` warns when that happens. Predictions are nested by model ID; pass `--model` when a file holds several models.

The models evaluated in the paper are listed in [`configs/models.yaml`](configs/models.yaml); full commands are in [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md).

---

## 🧭 Table Router

Arithmetic and consistency errors persist even when a model is given the **ground-truth** HTML. The Table Router adds a constrained, deterministic execution path for the questions where free-form arithmetic fails.

<p align="center">
  <img src="assets/table_router.svg" width="94%" alt="Table Router pipeline"/>
</p>

```mermaid
flowchart LR
    Q[questions] --> B[baseline answer]
    Q --> C{route category}
    T[table] --> J[TABLE_JSON<br/>with row roles]
    C -->|arithmetic| P[DSL program] --> X[exact decimal<br/>execution]
    J --> P
    X -->|grounded?| F[final answer]
    B -->|otherwise| F
```

```bash
dentab router --backend vllm --model Qwen/Qwen3-VL-8B-Instruct \
  --source image --images data/images --qa data/qa_labels.json --output outputs/router/qwen3vl8b.json
```

Use `--source html --annotations data/test.csv` for the oracle setting. Configuration: [`configs/router.yaml`](configs/router.yaml) · details: [`docs/TABLE_ROUTER.md`](docs/TABLE_ROUTER.md).

---

## ✏️ Annotation Studio

A Streamlit app for reviewing and editing table annotations: cell editing, header-row control, `rowspan`/`colspan` editing, live HTML preview, progress tracking and source/final comparison.

<p align="center">▶️ <a href="assets/ui/web_app.mp4"><b>Watch the Annotation Studio demo</b></a></p>

```bash
pip install -e '.[app]'
streamlit run apps/annotator.py                       # bundled demo

DENTAB_IMAGES_DIR=/path/to/images \
DENTAB_PREANNOTATIONS=/path/to/pre_annotations.json \
DENTAB_ANNOTATOR_WORKDIR=/path/to/workdir \
streamlit run apps/annotator.py                       # your own data
```

See [`docs/ANNOTATION_STUDIO.md`](docs/ANNOTATION_STUDIO.md).

---

## 🗂️ Repository layout

<details>
<summary>Show</summary>

```text
DenTab/
├── src/dentab/           # the Python package
│   ├── cli.py            #   `dentab` command line
│   ├── backends/         #   vLLM and 🤗 Transformers adapters
│   ├── tasks/            #   TSR, TableVQA and robustness runners
│   ├── metrics/          #   TEDS, S-TEDS, GriTS-Top, adjacency, TQA exact match
│   ├── router/           #   Table Router (routing, DSL, executor)
│   ├── html_utils.py     #   strict-HTML sanitizer, validator, grid layout
│   └── release.py        #   dataset release tooling
├── scripts/              # thin wrappers + release-maintenance scripts
├── apps/                 # Streamlit Annotation Studio
├── configs/              # models and Table Router configuration
├── docs/                 # dataset, experiments, reproducibility
├── examples/             # small runnable examples
├── assets/               # figures, samples, demo video
└── tests/                # CPU-only tests (no GPU or model download needed)
```

</details>

## 🤝 Contributing

Bug reports and reproducibility fixes are welcome — see [CONTRIBUTING.md](CONTRIBUTING.md).

```bash
pip install -e '.[dev]' && pytest -q && ruff check src scripts tests
```

## 📝 Citation

**DenTab: A Dataset for Table Recognition and Visual QA on Real-World Dental Estimates**<br/>
Laziz Hamdi, Amine Tamasna, Thierry Paquet. *Pattern Recognition*, Springer Nature Switzerland, 2027, pp. 265–279.
[Paper](https://link.springer.com/chapter/10.1007/978-3-032-31663-9_18) · [Dataset](https://zenodo.org/records/25398008)

```bibtex
@inproceedings{hamdi2027dentab,
  author    = {Hamdi, Laziz and Tamasna, Amine and Paquet, Thierry},
  title     = {DenTab: A Dataset for Table Recognition and Visual QA on Real-World Dental Estimates},
  booktitle = {Pattern Recognition},
  pages     = {265--279},
  year      = {2027},
  publisher = {Springer Nature Switzerland},
  doi       = {10.1007/978-3-032-31663-9_18},
  isbn      = {978-3-032-31663-9}
}
```

## 📄 License

Code: [Apache License 2.0](LICENSE). Dataset: see the [Zenodo record](https://zenodo.org/records/25398008).
