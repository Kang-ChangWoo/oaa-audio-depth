# NEXT_TARGET — one bottleneck (updated 2026-12-10)

**Fix the baseline before reading any arm: why is this harness's deterministic scratch 0.2504 (warmup 8)
while Developer B's is 0.2376 (warmup 4)?** `geoF_ctrlw4_det_s0` (running) decides warmup vs trainer fork.
Every Phase F arm that beats ctrl is on hold until then. Noise floor: 0.010 m between two deterministic runs.

Then the placement bottleneck stands (error at 11-90 deg, VERIFIED_KNOWLEDGE): phase planes as-is hurt,
relative-pose attention is not measurable on this four-yaw rig, short-window STFT arm `geoF_dual_det_s0`
is finishing. Next candidate: weighted phase (H-d), CPU check first.
