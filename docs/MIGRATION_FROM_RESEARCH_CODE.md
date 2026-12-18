# Migration from the research scripts

The public repository replaces duplicated one-off experiment scripts with task runners, interchangeable backends and a single `dentab` command line.

| Research script | Public equivalent |
|---|---|
| `tsr_bench.py` | `dentab tsr --backend vllm` |
| `tsr_degradation.py` | `dentab robustness --backend vllm` |
| `hf_tsr_degradation.py` | `dentab robustness --backend hf` |
| `hf_tqa.py` / `tqa_bench.py` | `dentab tqa --backend hf` / `--backend vllm` |
| `hf_from_gt.py` / `tqa_from_gt.py` | `dentab oracle-tqa` |
| `hf_tqa_html_rooter.py` | `dentab router --source html` |
| `tqa_img_rooter.py` | `dentab router --source image` |
| `html_metrics.py`, `basic/grits.py` | `dentab eval-tsr` (`dentab.metrics`) |
| `app.py` | `apps/annotator.py` |

Shared prompts, parsing, HTML sanitization, deterministic degradations and persistence logic live under `src/dentab/`, so a task is no longer duplicated just because the model runtime changes. Behavioural differences from the research code are listed in [REPRODUCIBILITY.md](REPRODUCIBILITY.md).
