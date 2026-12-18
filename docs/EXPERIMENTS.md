# Experiments

All experiments run through the `dentab` command line (installed with the package). Hugging Face Transformers (`--backend hf`) and vLLM (`--backend vllm`) share the same prompts, parsing and output format. The older `python scripts/run_*.py` / `scripts/evaluate_*.py` entry points still work and simply forward to `dentab`.

## Installation

```bash
pip install -e .
pip install -e '.[hf]'      # Hugging Face backend
pip install -e '.[vllm]'    # vLLM backend
pip install -e '.[eval]'    # TEDS (apted); GriTS ships with the package
```

Model identifiers evaluated in the paper are listed in [`../configs/models.yaml`](../configs/models.yaml). Below, `data/` is the unzipped Zenodo record.

## Output format and resuming

Every runner writes to its `--output` folder:

| File | Content |
|---|---|
| `predictions.json` | `{model_id: {filename: prediction}}` — sanitized HTML (TSR) or `{"answers": [...]}` (TableVQA) |
| `raw.json` | raw model outputs, same nesting |
| `meta.json` | model, timing and environment |

Runs are resumable: samples already present in `predictions.json` are skipped. Pass `--no-resume` to recompute them. Several models can share one output folder; evaluators then need `--model`.

## Table Structure Recognition

```bash
dentab tsr --backend vllm --model Qwen/Qwen3-VL-8B-Instruct \
  --images data/images --output outputs/tsr/qwen3vl8b

dentab eval-tsr --annotations data/test.csv \
  --predictions outputs/tsr/qwen3vl8b/predictions.json \
  --output outputs/tsr/qwen3vl8b/report.json
```

`eval-tsr` reports TEDS, S-TEDS, GriTS-Top and a cell-adjacency F1 (see [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for how these relate to the paper). Missing predictions are scored as empty tables and counted in `num_missing`. To evaluate only the test split, run TSR on the test images or evaluate against `test.csv`.

## Image-based TableVQA

```bash
dentab tqa --backend vllm --model Qwen/Qwen3-VL-8B-Instruct \
  --images data/images --qa data/qa_labels.json --output outputs/tqa/qwen3vl8b

dentab eval-tqa --labels data/qa_labels.json --predictions outputs/tqa/qwen3vl8b/predictions.json
```

Accuracy is exact match after normalization (case, whitespace, currency symbols, spaces before `,`/`.`), overall and per category.

## Oracle-HTML TableVQA

Removes perception errors: the model reads the ground-truth HTML instead of the image.

```bash
dentab oracle-tqa --backend hf --model google/gemma-3-12b-it \
  --annotations data/test.csv --qa data/qa_labels.json --output outputs/oracle/gemma3_12b

dentab eval-tqa --labels data/qa_labels.json --predictions outputs/oracle/gemma3_12b/predictions.json
```

## Robustness

JPEG compression, downscaling, Gaussian blur, Gaussian noise, rotation and occlusion, with deterministic per-image randomness (`--seed`).

```bash
dentab robustness --backend vllm --model Qwen/Qwen3-VL-8B-Instruct \
  --images data/images --output outputs/robustness/qwen3vl8b --seed 2025

dentab eval-robustness --annotations data/test.csv --predictions-dir outputs/robustness/qwen3vl8b
```

## Table Router

```bash
# image setting: baseline answer + TSR + routed deterministic execution
dentab router --backend vllm --model Qwen/Qwen3-VL-8B-Instruct \
  --source image --images data/images --qa data/qa_labels.json --output outputs/router/qwen3vl8b.json

# oracle-HTML setting
dentab router --backend hf --model google/gemma-3-12b-it \
  --source html --annotations data/test.csv --qa data/qa_labels.json --output outputs/router/gemma3_12b.json
```

The router output is resumable too. Each entry holds the final `answers`, the `baseline_answers` and a per-question `debug` trace. Settings live in [`../configs/router.yaml`](../configs/router.yaml).
