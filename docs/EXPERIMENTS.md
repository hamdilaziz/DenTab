# Experiments

DenTab provides shared command-line runners for the benchmark experiments. Hugging Face Transformers and vLLM use the same task prompts and output formats wherever the model API permits it.

## Installation

```bash
pip install -e .
pip install -e '.[hf]'      # Hugging Face backend
pip install -e '.[vllm]'    # vLLM backend
pip install -e '.[eval]'    # TSR evaluation metrics
```

Model identifiers used by the benchmark code are listed in [`../configs/models.yaml`](../configs/models.yaml).

## Table Structure Recognition

```bash
python scripts/run_tsr.py \
  --backend vllm \
  --model Qwen/Qwen3-VL-8B-Instruct \
  --images /path/to/images \
  --output outputs/tsr/qwen3vl8b
```

Evaluate predictions with TEDS, S-TEDS, adjacency precision/recall/F1 and GriTS-Top:

```bash
python scripts/evaluate_tsr.py \
  --annotations /path/to/test.csv \
  --predictions outputs/tsr/qwen3vl8b/predictions.json \
  --model Qwen/Qwen3-VL-8B-Instruct
```

## Image-based TableVQA

```bash
python scripts/run_tqa.py \
  --backend vllm \
  --model Qwen/Qwen3-VL-8B-Instruct \
  --images /path/to/images \
  --qa /path/to/qa_labels.json \
  --output outputs/tqa/qwen3vl8b
```

Evaluate TableVQA predictions:

```bash
python scripts/evaluate_tqa.py \
  --labels /path/to/qa_labels.json \
  --predictions outputs/tqa/qwen3vl8b/predictions.json \
  --model Qwen/Qwen3-VL-8B-Instruct
```

## Oracle-HTML TableVQA

This setting removes visual perception errors and tests reasoning directly from ground-truth HTML.

```bash
python scripts/run_oracle_tqa.py \
  --backend hf \
  --model google/gemma-3-12b-it \
  --annotations /path/to/test.csv \
  --qa /path/to/qa_labels.json \
  --output outputs/oracle/gemma3_12b
```

The output can be evaluated with `scripts/evaluate_tqa.py` in the same way as image-based TableVQA predictions.

## Robustness

```bash
python scripts/run_robustness.py \
  --backend vllm \
  --model Qwen/Qwen3-VL-8B-Instruct \
  --images /path/to/images \
  --output outputs/robustness/qwen3vl8b \
  --seed 2025
```

The suite covers JPEG compression, downscaling, Gaussian blur, Gaussian noise, rotation and occlusion using deterministic per-image randomness.

Evaluate the generated robustness predictions with:

```bash
python scripts/evaluate_robustness.py \
  --annotations /path/to/test.csv \
  --predictions-dir outputs/robustness/qwen3vl8b \
  --model Qwen/Qwen3-VL-8B-Instruct
```

## Table Router

Image-based setting:

```bash
python scripts/run_table_router.py \
  --backend vllm \
  --model Qwen/Qwen3-VL-8B-Instruct \
  --source image \
  --images /path/to/images \
  --qa /path/to/qa_labels.json \
  --output outputs/router/qwen3vl8b.json
```

Oracle-HTML setting:

```bash
python scripts/run_table_router.py \
  --backend hf \
  --model google/gemma-3-12b-it \
  --source html \
  --annotations /path/to/test.csv \
  --qa /path/to/qa_labels.json \
  --output outputs/router/gemma3_12b.json
```

Router settings are defined in [`../configs/router.yaml`](../configs/router.yaml). The output `answers` can be evaluated against `qa_labels.json` with the TableVQA evaluation utilities.
