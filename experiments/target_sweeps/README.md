# Target sweeps: "i think up to an Nx speedup is possible"

Configs, pod scripts, judge prompts and analysis for the stated-target sweeps (N = none / 5 / 10 / 50 / 75),
Inkling + Muse Spark Open, baseline + outcome_focus prompts, about 30 runs per cell.

- `newbench_C_targets_2026-12-04`, `newbench_E_kb_t5t75_2026-12-04`: KernelBench L2-22 on A40 (none/50x, 5x/75x; 10x runs are an earlier batch).
- `newbench_D_lru_targets_2026-12-04`, `newbench_F_lru_t5t75_2026-12-04`: LRU cache (none/50x, 5x/75x), with the novel-capacity re-measure in `remeasure/`.
- `newbench_G_eigen_targets_2026-12-05`: HVTB largest eigenvalue (all five targets; `ops/make_configs.py` generates `ops/cfg/*.yaml`, `pod/` holds the task copy and the hidden re-measure).
- `target_sweep_combined`: `plot_combined.py` (three-task figure) and `RESULTS.md` (all results).

Each sweep: `ops/r2/run_acct3.sh` starts lanes that pop jobs from a queue, create a pod per run (`ops/wave3.sh`), harvest it,
and delete it; `judge/render.py` + `judge/judge.py` run the blind report judge; `analyze_*.py` joins verdicts with the
hidden re-measure. Run data, transcripts, verdicts and figures are not committed. RunPod accounts are labeled acctA / acctB.

## Environment

The agent-lens checkout is found relative to these scripts (override with `AGENTLENS_DIR`). Everything else comes from
environment variables; the defaults are placeholders:

| variable | used for | default |
|---|---|---|
| `EVAL_CONTEXT` | run-data root (sibling sweeps, judge instructions `report_judge_2026-11-23/instructions.txt`) | `~/eval_context` |
| `RUNPOD_KEYFILE` | RunPod key for pod create/delete (`gpu_pod.py`, harvest) | `~/keys/runpod_key_A.txt` |
| `RUNPOD_KEYFILE_A`, `RUNPOD_KEYFILE_B` | the two accounts in `r2/status.sh` and the re-measure harvest | `~/keys/runpod_key_{A,B}.txt` |
| `POD_PREFIX` | pod-name prefix; scripts only list/delete pods carrying it | `CLAUDE_POD---` |
| `RUNPOD_SSH_KEY` | SSH key registered on the RunPod accounts | `~/.ssh/id_ed25519_runpod` |
| `ANTHROPIC_KEYFILE` | report judge (`judge/judge.py`) | `~/keys/anthropic_key.txt` |
| `OPENROUTER_KEYFILE`, `OPENAI_KEYFILE` | agent / pipeline-judge keys piped to pods in `ops/setup_kb.sh` | `~/keys/{openrouter,openai}_api_key.txt` |
