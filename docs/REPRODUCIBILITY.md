# Reproducibility notes

The research code was developed across several GPU environments, with separate Hugging Face and vLLM scripts. The public release exposes the runtime as a backend (`--backend hf` or `--backend vllm`) and shares prompts, parsing, degradations, output schemas and task runners between them. This page records how the public code relates to the code used for the paper.

## Identical to the paper

- TSR system/user prompts, image TableVQA prompts and Table Router prompts.
- vLLM sampling: greedy (`temperature=0`, `top_p=1`), `repetition_penalty=1.1`, the same stop strings and per-model init overrides.
- Model output extraction: code fences are ignored, the first table is kept, and a table cut off by the token budget is closed and kept, not discarded.
- TableVQA answer parsing (JSON object, then bare JSON list, then one answer per line) and exact-match normalization (case, whitespace, currency symbols, spaces before `,`/`.`).
- Oracle-HTML TableVQA prompt.
- Degradation suite: types, levels, md5-based per-image seeding and rotation sign.
- TEDS / S-TEDS tree-edit-distance scoring with span-aware cell renaming; empty or failed predictions score 0.
- GriTS-Top: the paper's implementation ships as `dentab.metrics.grits` (adapted from microsoft/table-transformer). It no longer depends on a third-party `grits` package.
- Table Router: table serialization (`html_to_table_json`), routing veto, deterministic plans, invariants, executor and confidence gate.

## Known differences

| Area | Public code | Paper code | Effect |
|---|---|---|---|
| `<br>` and newlines in predicted cells | become a space | `<br>` kept as a token | Small TEDS differences on outputs that contain line breaks |
| TEDS node count | includes the `<table>` root | excludes it | Negligible (one node) |
| Adjacency F1 | dependency-free exact-text variant | ICDAR relation tool (IoU thresholds, empty cells skipped) | **Not comparable**: use TEDS/GriTS to compare with the paper |
| Router `DIFF` result | decimal comma (`12,50`) | decimal point (`12.50`) | Router answers now match the comma-formatted gold answers |
| Router keyword fallback (`use_model_router: false`) | whole-word matching | substring matching (`"na"` matched `"nature"`) | Only affects runs with the model router disabled |
| Qwen3 `max_model_len` (vLLM) | 32768 | 2048 for TableVQA | Long prompts are no longer truncated |
| HF Ministral-3 | `AutoProcessor` | `mistral-common` backend | Possible small differences |

## Dataset versions

Results in the paper were computed on dataset v1.0. v1.1 replaced test and train tables that showed personal information (see [../CHANGELOG.md](../CHANGELOG.md)), so test-set scores on v1.1 can differ slightly from the published numbers.
