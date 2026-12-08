# HYPOTHESIS_TREE — HEAR360 geometry prior (updated 2026-12-08)

Root H: geometry-prior learning (stage 1, no audio) and acoustic->geometry identification
(stage 2) are separable, and separating them improves pair efficiency.

- **L1 decoder weights as the prior** (A1 scratch / A2 frozen / A3 fine-tuned / A4 shuffled) — running
  - L1a plain depth autoencoder — DEAD: latent has as many numbers as the depth map -> identity
    (ae_val 0.049 m). Not a prior.
  - L1b latent masking 0.75 — WEAK: ae_val 0.052 m, still near identity (encoder spreads
    information over latent positions). Used by the running Phase A; its result is read as
    "decoder initialisation", not "geometry prior".
  - L1c input-patch masking (standard MAE) — implemented, not run; run only if L1b shows a
    decoder effect.
- **L2 range support as the interface (method D V3)** — implemented, not run
  - stage 1: depth-only decoder from direction-wise range histograms under echo-like corruption;
    stage 2: echo -> q with the decoder frozen. Arms d / dshuf / dscr / dft.
  - known risk (physics check): the magnitude input resolves direction at hemisphere scale, so
    per-cell q is mostly prior-filled.
  - fallback L2b if echo -> q fails while the ceiling holds: per-observation range profile +
    first-harmonic direction as the evidence object.
- **Process failures (not hypothesis failures), fixed:** equal epochs at 10% pairs = 10x fewer
  steps (under-trained); nondeterminism 9.26% > 5% bar; 4-scene data copy broke the split.

Separate lineage, not mixed in: CDR (capture-defect randomisation) = robustness contribution.
Closed: AFM / backbone swaps (no further repeats).
