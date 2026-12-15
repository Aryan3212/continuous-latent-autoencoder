Use `CODEBASE.md` as the quick reference; avoid rescanning the repo unless necessary.
Don't run any local commands for training or python scripts without asking the user first, so you know the local machine has the right hardware and environment. Remote Kaggle GPU kernels may be pushed, monitored, and pulled via the `kaggle` CLI.
After major changes update `CODEBASE.md` and `CHANGELOG.md`.
Push directly to `main` unless the user explicitly requests a different branch (current active research branch: `v2-50hz-vocos-visreg`).

## Research Mission & Guiding Light
- **Goal:** Build a Bengali speech foundation model using **continuous latents and isotropic regularization**, building on ideas from Kyutai CALM (`arXiv:2509.06926`) and LeCun's LeJEPA (`arXiv:2511.08544`), similar to GLaS-JEPA (`arXiv:2609.37798`).
- **Stage-1 Non-Goals:** No EMA teacher, no discrete codebooks / VQ / k-means / BEST-RQ, no teacher distillation, no GAN in Stage 1.
- **Primary Metric (Guiding Light):** Offline Bengali ASR **CER** (and WER) on the fixed 400-clip unseen `seed=42` dev set (`aryanrahman/clae-evals`: converged Linear, L8 BiLSTM, L4 BiLSTM, and SUPERB All-Layer `L1–L8` weighted-sum BiLSTM CTC probes). Target: beat `WavLM-base+` (`BiCER < 0.375`, `LinCER < 0.442`, `BiWER < 0.871`).
- **Training Diagnostics:** Use W&B metrics (`effective_rank`, `lag3_corr`, `grad_norm`, `top_eigenvalue_fraction`, `online_ctc_loss`, SUPERB layer weights) to diagnose training dynamics, collapse, or shortcuts.

## Experiment Loop (Kaggle + W&B + `pro` Audit)
1. **Run experiments on Kaggle (`GPU T4 x2`):** Use `kaggle` CLI (`~/.local/bin/kaggle`, `kaggle==2.2.5`) to check quota (`kaggle quota`), push notebooks (`kaggle kernels push -p <dir> --accelerator NvidiaTeslaT4`), monitor (`kaggle kernels status <slug>`), and pull outputs/logs (`kaggle kernels output` / `kaggle kernels logs`). Reuse existing training slugs (`aryanrahman/v3-1-mel-visreg-10k`, `aryanrahman/v3-1-glasjepa-repr-lowsig-10k`) that already have `WANDB_API_KEY` and `HF_TOKEN` Secrets attached in Kaggle.
2. **Monitor W&B & HF:** Query W&B (`rahman-aryan07-e/continuous-latent-ae`) read-only via `curl` + `jq` against `https://api.wandb.ai/graphql` using `WANDB_API_KEY` from `.env` / `~/.netrc` (never print keys). Check public checkpoints at `aryan3212/clae-checkpoints`.
3. **Evaluate offline:** Push `aryanrahman/clae-evals` (with `RUN_BASELINES = False` so only new checkpoints run) and pull `asr_eval_summary.json`.
4. **Consult `Model="pro"` subagent (only when requested by the user):** When the user asks, hand the full evidence (W&B trajectories, offline CER/WER, SUPERB layer weights, and code) to a `Model="pro"` `research` subagent to critique and propose creative directions aligned with our continuous-latent + isotropic-regularization mission. Do not invoke `Model="pro"` automatically.
5. **Iterate:** Implement the tweaks, push to the active branch, and launch the next parallel Kaggle runs.
