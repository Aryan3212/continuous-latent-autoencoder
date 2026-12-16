# CLAE Research Manifesto: Principled Speech SSL Under Limited Compute

## 1. Mission & Non-Goals
- **Mission:** Build a Bengali speech foundation model using **continuous latents and isotropic regularization** (inspired by Kyutai CALM, LeCun's LeJEPA, and GLaS-JEPA) on ~1,200h of Bengali.AI speech.
- **Stage-1 Non-Goals:** No EMA teacher, no discrete codebooks / VQ / k-means / BEST-RQ, no teacher distillation, and no GAN in Stage 1.
- **Stage-2 Codec:** Only *after* Stage-1 representations excel at ASR, freeze the winning encoder and train a Vocos + MPD GAN decoder (or residual acoustic branch) for natural speech reconstruction with zero ASR degradation.

## 2. The First Law: Find the Signal Threshold Before Judging Ideas
Comparing novel objectives below the **Minimum Viable Compute Threshold (MVCT)** produces noise, not science:
- If faithful reproductions of known SOTA frameworks (**GLaS-JEPA** and **continuous wav2vec 2.0**) are still near-random or stuck at `L1` at `N` steps, then `N` steps is **below the signal threshold** — you cannot conclude whether a new idea works or fails at `N` steps.
- **Our First Job:** Scale our faithful SOTA reproductions (`10k → 25k → 50k` steps) on our exact Bengali.AI dataset and 8L Conformer until they clearly break away from raw `mel_80` (`LinCER < 0.65`, `BiCER < 0.50`, SUPERB peaking in `L5–L8`).
- **Once the threshold `N*` is found:** Every new hypothesis is tested apples-to-apples at `N*` steps against those exact SOTA baselines.

## 3. Guiding Light & Diagnostics
- **Primary Metric (Truth):** Converged offline Bengali ASR on the fixed 400-clip unseen `seed=42` dev set (`aryanrahman/clae-evals`):
  - **`LinCER`** (pure linear separability of frame representations — primary measure of how informative our vectors are)
  - **`BiCER` / `AllBiC` / `BiWER`** (contextual phonetic & word-level accuracy)
  - **`SUPERB L1–L8` layer weights** (healthy SSL peaks in `L4–L8`, never `L1`)
  - **Target:** Beat `WavLM-base+` (`LinCER < 0.442`, `BiCER < 0.375`, `BiWER < 0.871`).
- **Training Diagnostics (Health Only, Not Truth):** W&B metrics (`grad_norm`, `lag3_corr`, `p_rank`, `online_ctc_loss`) catch collapse, white noise (`lag3 → 0`), and positional shortcuts (`jepa → 0.001`) early, but never replace offline CER.

## 4. Experimental Discipline
1. **No premature scaling:** Never scale an unvalidated tweak; only scale once a baseline or hypothesis proves signal.
2. **One controlled variable per A/B:** Keep architecture, data, and step budget fixed when testing an objective change.
3. **Never confuse early speed with asymptotic ceiling:** Unmasked reconstruction learns fast at 10k steps (`0.74` epochs), while harder SSL objectives (masking, GLaS-JEPA, InfoNCE) start slower and cross over at higher exposure.
4. **Honest falsification:** Record every failed run and shortcut — isolating *why* something fails is as valuable as a new record.
