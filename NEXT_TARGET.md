# NEXT_TARGET — one bottleneck (updated 2026-12-11)

Baseline: deterministic warmup-4 scratch, two seeds 0.2377 / 0.2560 (seed spread 0.018 m). Any claim needs
two seed pairs agreeing; a single pair below ~0.02 m is not readable.

Phase F is closed: no input cue (phase raw / weighted, short window) nor relative-pose attention helps at
full pairs. The model already places ranges at hemisphere / 45-degree scale (R^2 0.96 / 0.91); the residual
11-90 degree error is structure INSIDE sectors. No registered candidate addresses it. Next step is a
decision, not a run: either a method that adds information about within-sector structure (e.g. scene
priors learned from many rooms, which is what the original geometry-prior idea was about, now at full
pairs), or reporting the diagnosis as the contribution. Needs HQ / Changwoo input.

Update 2026-12-12: Phase G closed (oracle second-heading headroom 0.011-0.015 m exists, a first-echo selector does not reach it). HEAR360 A has no open experiment; the diagnosis section and these negative results are the deliverable until a new information source is identified.
