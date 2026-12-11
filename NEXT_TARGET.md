# NEXT_TARGET — one bottleneck (updated 2026-12-11)

Baseline: `geoF_ctrlw4_det_s0` 0.2377 (deterministic, warmup 4, = published 0.2368). Noise floor 0.014 m.

**Bottleneck: the 11-90 degree placement error (0.099 m of 0.265 m val). Open: the short-window arm (+0.0073 m on
seed 0, inside the seed spread) - seed-1 pair running; the other cues and relative-pose attention did not move it.**
Clip-level probes show the cue exists (weighted phase + magnitude: left-right R^2 0.83, front-back 0.63),
so the open question is architectural: how the model turns per-channel direction evidence into
per-pixel placement. Candidates to register next (cheapest check first, on existing checkpoints):
H-c learned assignment (HQ: learned, not analytic DOA), or an explicit per-direction readout.
