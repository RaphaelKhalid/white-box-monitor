# Stage 0 run record

Written during the run. Results go in RESULTS.md, not here.

- Pre-registration frozen at commit `11ecd68`, before any activation existed.
- Pod: one A100 SXM 80 GB, Runpod secure cloud, $2.19 per hour, created 2026-11-26 00:33 UTC. A watchdog stops the pod 4.3 hours after creation (the $10 cap).
- Software on the pod: torch 2.15.0 (CUDA 13.2), transformers 5.24.1, flash-linear-attention 0.6.0. `causal_conv1d` was not installed, so its reference PyTorch path ran. Full list in `pip_freeze.txt`, pulled with the results.
- Model: `Qwen/Qwen3.5-27B` at the pinned revision, loaded text-only. No weight was reported missing or newly initialized.
- Prompt file hash checked on the pod against `rows/rows_info.json`.
- Timing check, 10 prompts: 4.38 s per prompt, almost all of it first-use kernel compiling. Warm check, 20 other prompts: 0.174 s per prompt, peak GPU memory 55.4 GB. Projected full pass about 33 minutes plus the asking reference. Projected total pod cost about $3.30, under the cap.
- `setup_pod.sh` ended with an error on its last step, a prompt-file hash check that used a path relative to the wrong folder. The same check was run by hand from the right folder and passed. Every earlier setup step had finished.
