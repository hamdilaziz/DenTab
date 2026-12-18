# Changelog

## 1.1.0 — 2026-12

### Dataset (Zenodo v1.1, [10.5281/zenodo.25398008](https://doi.org/10.5281/zenodo.25398008))
- Published as a new Zenodo record with its own DOI; it supersedes record 22058372, which used the paper's DOI.
- **Privacy:** five training tables that showed personal information (a beneficiary's name, a date of birth, names with social-security numbers, a social-security "matricule", private e-mail addresses) were replaced by tables without personal information: `table_0299`, `table_0634`, `table_1129`, `table_1268`, `table_1296`. The replacements are new real tables (not in v1.0), processed with the same rule as every release image. Test images and the 2,208 QA pairs are unchanged.
- `width`/`height` in the CSV files were swapped in v1.0; they now match the PNG files.
- `train.csv` and `test.csv` are shipped; `dataset_stats.json`, `qa_category_summary.csv` and `SHA256SUMS.txt` (now covering the images too) were regenerated.

### Toolkit
- New `dentab` command line (`dentab tsr|tqa|oracle-tqa|robustness|router|eval-*|validate|check-release`); `scripts/*.py` remain as wrappers.
- Evaluation: nested runner output (`{model: {...}}`) is unwrapped automatically, or an error lists the models. Previously `evaluate_tqa` without `--model` silently scored every answer as wrong. `eval-tsr` reports predictions that are missing.
- Fidelity with the paper's evaluation code: truncated model tables are kept, empty predictions score 0 for TEDS, the paper's GriTS implementation ships in `dentab.metrics.grits` (the `grits-metric` dependency is gone), exact-match normalization ignores currency symbols, answer parsing accepts bare JSON lists, the oracle-HTML prompt matches the paper, and the system prompt is placed *before* the user text for models without a system role.
- HTML sanitizer: line breaks and `<br>` become spaces instead of gluing words together.
- Validator: also detects overlapping spans, holes and rowspans running past the table.
- Table Router: keyword fallback uses whole words (`"na"` no longer matches `"Nature"`), and runs are resumable.
- 🤗 backend: floating-point inputs are cast to the model dtype (bf16 Gemma-3/Molmo).
- Release tooling: `dentab.release`, `scripts/prepare_zenodo_release.py` (now applies the 2048 px rule and takes geometry from the images) and `scripts/replace_release_samples.py`.
- Tests grew from 8 to 30+; CI runs ruff and pytest on Python 3.10–3.12.

See [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) for the remaining differences from the research code.

## 1.0.0
- Initial public release.
