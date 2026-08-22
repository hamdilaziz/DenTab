# Migration from the research scripts

The public repository replaces duplicated one-off experiment scripts with task runners plus interchangeable backends.

| Research script | Public equivalent |
|---|---|
| `tsr_bench.py` | `scripts/run_tsr.py --backend vllm` |
| `tsr_degradation.py` | `scripts/run_robustness.py --backend vllm` |
| `hf_tsr_degradation.py` | `scripts/run_robustness.py --backend hf` |
| `hf_tqa.py` | `scripts/run_tqa.py --backend hf` |
| `hf_from_gt.py` | `scripts/run_oracle_tqa.py --backend hf` |
| `hf_tqa_html_rooter.py` | `scripts/run_table_router.py --source html` |
| image Table Router workflow | `scripts/run_table_router.py --source image` |
| `app.py` | `apps/annotator.py` |

Shared prompts, parsing, HTML sanitization, deterministic degradations and persistence logic now live under `src/dentab/`, so the experimental task is no longer duplicated just because the model runtime changes.
