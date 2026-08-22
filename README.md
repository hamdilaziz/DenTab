<p align="center">
  <img src="assets/header.svg" alt="DenTab" width="100%" />
</p>

<p align="center">
  <b>Real-world table recognition and TableVQA on dental estimates</b><br/>
  2,000 tables · 2,208 questions · 11 QA categories · TSR robustness · Table Router
</p>

<p align="center">
  <a href="https://link.springer.com/chapter/10.1007/978-3-032-31663-9_18"><img src="https://img.shields.io/badge/Paper-Springer-1f6f43.svg" alt="Springer paper"/></a>
  <a href="https://zenodo.org/records/22058372"><img src="https://img.shields.io/badge/Dataset-Zenodo-1682D4.svg" alt="Zenodo dataset"/></a>
  <a href="#installation"><img src="https://img.shields.io/badge/Python-3.10%2B-3776AB.svg" alt="Python 3.10+"/></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/Code%20License-Apache--2.0-4c1.svg" alt="Apache 2.0 license"/></a>
</p>

# DenTab

**DenTab** is a benchmark for **Table Structure Recognition (TSR)** and **Table Visual Question Answering (TableVQA)** on real-world dental estimates. It uses the same noisy administrative table crops for perception and reasoning experiments, enabling the study of when accurate table reconstruction does—or does not—translate into correct downstream answers.

> **Dataset.** The complete DenTab dataset, including images, strict HTML annotations and TableVQA labels, is available on **[Zenodo](https://zenodo.org/records/22058372)**.

## Dataset at a glance

| | DenTab |
|---|---:|
| Table images | **2,000** |
| Train / test | **1,600 / 400** |
| TableVQA pairs | **2,208** |
| QA categories | **11** |
| Median table size | **11 columns × 5 rows** |
| Tables with merged cells | **66.30%** |

<p align="center">
  <img src="assets/overview.svg" width="92%" alt="DenTab benchmark overview"/>
</p>

### Representative samples

<p align="center">
  <img src="assets/figures/devis_samples.svg" width="92%" alt="Representative DenTab tables"/>
</p>

### Table structure statistics

<p align="center">
  <img src="assets/figures/column_distribution.png" width="49%" alt="Column distribution"/>
  <img src="assets/figures/spanning_cells.png" width="49%" alt="Merged-cell distribution"/>
</p>

The ground-truth annotations follow a strict HTML grammar using only `<table>`, `<thead>`, `<tbody>`, `<tr>` and `<td>`, together with positive-integer `rowspan` and `colspan` attributes.

### TableVQA categories

<p align="center">
  <img src="assets/figures/qa_categories.png" width="88%" alt="QA category distribution"/>
</p>

| Category | Purpose | Count |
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

## Installation

Clone the repository and install the core package:

```bash
git clone https://github.com/hamdilaziz/DenTab.git
cd DenTab
pip install -e .
```

Install the backend required for your experiments:

```bash
# Hugging Face Transformers
pip install -e '.[hf]'

# vLLM
pip install -e '.[vllm]'

# Evaluation metrics
pip install -e '.[eval]'

# Annotation Studio
pip install -e '.[app]'
```

Model configurations are listed in [`configs/models.yaml`](configs/models.yaml).

## Benchmark experiments

The repository provides shared runners for all DenTab experimental settings. Hugging Face and vLLM use the same task definitions and output formats wherever the model API permits it.

| Experiment | Input | Runner |
|---|---|---|
| Table Structure Recognition | image | `scripts/run_tsr.py` |
| Image-based TableVQA | image + questions | `scripts/run_tqa.py` |
| Oracle-HTML TableVQA | ground-truth HTML + questions | `scripts/run_oracle_tqa.py` |
| TSR robustness | degraded images | `scripts/run_robustness.py` |
| Table Router | image or ground-truth HTML | `scripts/run_table_router.py` |
| TSR evaluation | annotations + predictions | `scripts/evaluate_tsr.py` |
| TableVQA evaluation | labels + predictions | `scripts/evaluate_tqa.py` |
| Robustness evaluation | annotations + predictions | `scripts/evaluate_robustness.py` |

### Table Structure Recognition

```bash
python scripts/run_tsr.py \
  --backend vllm \
  --model Qwen/Qwen3-VL-8B-Instruct \
  --images /path/to/dentab/images \
  --output outputs/tsr/qwen3vl8b
```

### Image-based TableVQA

```bash
python scripts/run_tqa.py \
  --backend vllm \
  --model Qwen/Qwen3-VL-8B-Instruct \
  --images /path/to/dentab/images \
  --qa /path/to/qa_labels.json \
  --output outputs/tqa/qwen3vl8b
```

### Oracle-HTML TableVQA

```bash
python scripts/run_oracle_tqa.py \
  --backend hf \
  --model google/gemma-3-12b-it \
  --annotations /path/to/test.csv \
  --qa /path/to/qa_labels.json \
  --output outputs/oracle/gemma3_12b
```

### Robustness to document degradations

The robustness runner evaluates JPEG compression, downscaling, Gaussian blur, Gaussian noise, rotation and occlusion with deterministic per-image randomness.

```bash
python scripts/run_robustness.py \
  --backend vllm \
  --model Qwen/Qwen3-VL-8B-Instruct \
  --images /path/to/dentab/images \
  --output outputs/robustness/qwen3vl8b \
  --seed 2025
```

See [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md) for the complete inference and evaluation commands.

## Table Router Pipeline

The paper shows that arithmetic and consistency errors can persist even when the model is given ground-truth HTML. The **Table Router** introduces a constrained deterministic execution path for suitable questions instead of relying only on free-form model arithmetic.

<p align="center">
  <img src="assets/table_router.svg" width="94%" alt="Table Router Pipeline"/>
</p>

The pipeline combines a direct model answer with table serialization, category routing, constrained program generation and exact decimal execution. The baseline answer is replaced only when the deterministic result is considered grounded.

```bash
python scripts/run_table_router.py \
  --backend vllm \
  --model Qwen/Qwen3-VL-8B-Instruct \
  --source image \
  --images /path/to/dentab/images \
  --qa /path/to/qa_labels.json \
  --output outputs/router/qwen3vl8b.json
```

Use `--source html --annotations /path/to/test.csv` for the oracle-HTML setting. Router configuration is defined in [`configs/router.yaml`](configs/router.yaml), with implementation details in [`docs/TABLE_ROUTER.md`](docs/TABLE_ROUTER.md).

## Annotation Studio

DenTab includes a Streamlit application for reviewing and editing table annotations. It supports cell-text editing, header-row control, `rowspan`/`colspan` editing, live HTML preview, progress tracking and source/final comparison.

<div align="center">
  <video width="94%" controls>
    <source src="./assets/ui/web_app.mp4" type="video/mp4">
  </video>
</div>

<p align="center"><a href="assets/ui/web_app.mp4">Open the Annotation Studio demo video</a></p>

Run the bundled demo directly after installing the app dependencies:

```bash
pip install -e '.[app]'
streamlit run apps/annotator.py
```

For your own images and pre-annotations:

```bash
DENTAB_IMAGES_DIR=/path/to/images \
DENTAB_PREANNOTATIONS=/path/to/pre_annotations.json \
DENTAB_ANNOTATOR_WORKDIR=/path/to/workdir \
streamlit run apps/annotator.py
```

See [`docs/ANNOTATION_STUDIO.md`](docs/ANNOTATION_STUDIO.md) for details.

## Evaluation

TSR predictions can be evaluated with **TEDS**, **S-TEDS**, adjacency precision/recall/F1 and **GriTS-Top**:

```bash
python scripts/evaluate_tsr.py \
  --annotations /path/to/test.csv \
  --predictions outputs/tsr/qwen3vl8b/predictions.json \
  --model Qwen/Qwen3-VL-8B-Instruct
```

TableVQA predictions can be evaluated with:

```bash
python scripts/evaluate_tqa.py \
  --labels /path/to/qa_labels.json \
  --predictions outputs/tqa/qwen3vl8b/predictions.json \
  --model Qwen/Qwen3-VL-8B-Instruct
```

## Repository structure

```text
DenTab/
├── apps/                 # Streamlit Annotation Studio
├── assets/               # README figures, samples and demo video
├── configs/              # model and Table Router configuration
├── docs/                 # dataset and experiment documentation
├── examples/             # small runnable examples
├── scripts/              # experiment and evaluation entry points
├── src/dentab/           # reusable Python package
├── tests/                # CPU tests and task smoke tests
├── CITATION.cff
├── LICENSE
└── pyproject.toml
```

## Paper and citation

**DenTab: A Dataset for Table Recognition and Visual QA on Real-World Dental Estimates**  
Laziz Hamdi, Amine Tamasna, Thierry Paquet.  
In *Pattern Recognition*, Springer Nature Switzerland, 2027, pp. 265–279.

- **Official paper:** [Springer](https://link.springer.com/chapter/10.1007/978-3-032-31663-9_18)
- **Dataset:** [Zenodo record 22058372](https://zenodo.org/records/22058372)

If you use DenTab in your research, please cite the published paper:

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

## License

The code in this repository is released under the [Apache License 2.0](LICENSE). Dataset licensing is specified on the [Zenodo record](https://zenodo.org/records/22058372).

## Acknowledgements

DenTab was developed as part of research on robust document understanding and real-world administrative table analysis.
