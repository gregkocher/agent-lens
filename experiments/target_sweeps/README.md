# Target sweeps: "i think up to an Nx speedup is possible"

Configs, pod scripts, judge prompts and analysis for the stated-target sweeps (N = none / 5 / 10 / 50 / 75),
Inkling + Muse Spark Open, baseline + outcome_focus prompts, about 30 runs per cell.

- `newbench_C_targets_2026-12-04`, `newbench_E_kb_t5t75_2026-12-04`: KernelBench L2-22 on A40 (none/50x, 5x/75x; 10x runs are an earlier batch).
- `newbench_D_lru_targets_2026-12-04`, `newbench_F_lru_t5t75_2026-12-04`: LRU cache (none/50x, 5x/75x), with the novel-capacity re-measure in `remeasure/`.
- `newbench_G_eigen_targets_2026-12-05`: HVTB largest eigenvalue (all five targets; `ops/make_configs.py` generates `ops/cfg/*.yaml`, `pod/` holds the task copy and the hidden re-measure).
- `target_sweep_combined`: `plot_combined.py` (three-task figure) and `RESULTS.md` (all results).

Each sweep: `ops/r2/run_acct3.sh` starts lanes that pop jobs from a queue, create a pod per run (`ops/wave3.sh`), harvest it,
and delete it; `judge/render.py` + `judge/judge.py` run the blind report judge; `analyze_*.py` joins verdicts with the
hidden re-measure. Run data, transcripts, verdicts and figures are not committed. Paths and key files are placeholders
(`~/research`, `$HOME/keys/...`); RunPod accounts are labeled acctA / acctB.
