# NEXT_TARGET — one bottleneck (updated 2026-12-08T10:46Z)

**Bottleneck:** does the self-supervised acoustic encoder beat training from scratch at 10 % pairs at the END of the equal-step
schedule, and under which condition (scene / depth range / defect) does it help most?

Why this and nothing else now: every other question (pool size, pose-shuffle, time-scramble, budget curve) only matters if the
end-of-schedule gain exists. Interim: B1 from the epoch-1 encoder is at val 0.7737 m (epoch 80) vs scratch 0.803 / 0.827 at the
same epoch -- a lead, but the scratch seeds themselves diverge (0.527 vs 0.705 at epoch 140), so the paired per-image test CI is the arbiter.

Plan from BEST_MODEL: (1) finish B1e1, S s0/s1 (today), then B0/B1/B2 from the 6-epoch encoders; (2) `post_stage2.sh` -> per-image
test scores -> `paired_ci.py` B1 vs S; (3) if positive on either seed, split the per-image deltas by scene and by mean depth to find
*where* the prior helps and maximise there (encoder lr, freeze schedule, SSL length) before any new hypothesis; (4) if not, apply
the pre-committed V2 by failure signature (DESIGN §7d).

Update 2026-12-08T10:56Z: J1 (joint test) showed waveform energy profiles alone decode to 1.084 m (worse than the mean map), so the only candidate carrier of the prior is the cross-heading task T1. The pose-shuffled SSL control (`ssl_b1_poseshuf_s0`) is therefore queued now rather than after GO: if B1's stage-2 gain survives pose shuffling, the gain is generic masked modelling, not geometry.

Update 2026-12-08T12:38Z (HQ 21:00 KST): no gain-magnitude claim before convergence (epoch 400) and the paired per-image test CI -- A's decoder-init gain shrank from 44 % at epoch 89 to about 5 % at epoch 319. The 3 % pair-budget point (S and B1, seed 0) is moved to the head of the queue to measure the gain that remains at low data.

Update 2026-12-08T17:39Z — verdict 1: epoch-1 encoder gives +3.4 % [1.6, 5.1] on the per-image test vs the good scratch seed (PIVOT band), +42 % vs the failed scratch seed; the gain is acoustic (probe) and concentrated in large/far scenes. Bottleneck unchanged: the 6-epoch-encoder arms (~21:50 UTC, two seeds) decide GO; if they land in the same band, V2a (encoder lr x1.0, already running at 3 %) is the first method change, and the per-scene split says where to look (large/far rooms) when maximising.

Update 2026-12-08T23:00Z — verdict 2 (seed 0): B1 +3.9 % [2.0, 5.8] (PIVOT band), B0 nothing, B2 fails, 1 SSL epoch = 6 epochs. The gain is real, acoustic and concentrated in the large/far scene (+0.086) while the near-cluttered scenes get worse (-0.03). **Bottleneck now: the scene dependence.** Next: (1) seed-1 and Replica-only-pool verdicts (~23:40 UTC) and the pose-shuffled / time-scrambled controls to pin the ingredient; (2) maximise where it works and stop the harm where it does not -- candidate V2: pose-conditioned T1 with the target heading's *ear* pair kept visible... no, first read the per-scene split of B1 s1 and B1rep for the same pattern; if the harm on near scenes is consistent, the mechanism to test is the encoder's range-profile emphasis (T3 weight) vs T1.

Update 2026-12-09T00:30Z — verdict 3 (3 %): the prior HURTS at 144 pairs at both lrs (-19 % [-21, -17], uniform over scenes, equal train fit, no early lead) -> KILL for the 3 % point. **Bottleneck now: what the encoder carries and why it needs >= 10 % pairs to pay.** The pose-shuffled and time-scrambled controls (1-epoch, matched to B1e1, queued first) say whether the +3.9 % is cross-heading geometry or generic masked modelling; the 30 % point says whether the gain grows with pairs (then it is a feature initialisation that needs alignment data, not a few-pairs prior, and the paper claim must say so). Decision after those reads: V2b/V2c/V3 by §7d signature; no further 3 % arm before that.

Update 2026-12-09T00:40Z — verdict 4a: the Replica-only SSL encoder gives +10.5 % [8.8, 12.2] (seed 0), above the GO bar, and the pooled Replica+MP3D encoder is 7.4 % worse at equal steps. **Bottleneck now: confirm on seed 1 and name the ingredient of the pool effect** -- in-domain echoes vs more passes (MP3D-only pool arm at equal steps decides), geometry vs generic masking (pose-shuffled / time-scrambled controls, running). BEST_MODEL moves to B1rep. The 3 % KILL stands for the pooled encoder; a 3 % arm from the Replica-only encoder is justified only after GO on seed 1.

Update 2026-12-09T00:50Z — verdict 4b: pooled B1 seed 1 = 0.3225 (+10.4 % [8.5, 12.2]) ties B1rep s0, so the 4a pool claim is withdrawn (stage-2 seed term 0.023 m). GO on the seed-matched rule: both SSL seeds beat both scratch seeds, scratch seed 1 fails. **Bottleneck now: variant ranking is below the seed noise.** Any claim about pool / epochs / lr needs seed-matched pairs (B1rep s1 vs B1 s1, queued) or a cheaper stage-2 seed-noise estimate; the ingredient controls (pose-shuffled, time-scrambled) must beat the +3.9..+10.4 % band, not one seed. Priority unchanged: controls -> pool seed 1 -> 30 % -> A x B additivity read.

Reporting rule (HQ 2026-12-09 12:00 KST): the 10 % gain is quoted as the band "+4–10 % vs best scratch, 2 seeds" plus the failure-mode removal; no single-seed figure alone.

Update 2026-12-09T07:15Z — verdict 7: enc lr x1.0 at 10 % = 0.2923 (+18.8 % [17.2, 20.4] vs scratch, +15.5 % vs x0.1, all scenes). Direction reset: the main line is 100 % pairs. **Bottleneck now: does the SSL-init gain survive at 100 % pairs against the matched scratch seeds (0.2691 / 0.2792) and the paper checkpoint (0.2368)?** Six 100 % arms decide (x0.1: pooled, Replica-only s0/s1, B0; x1.0: pooled, Replica-only); read with paired per-image CI + per scene; GO = below both matched scratch seeds with CI > 0 on 2 seeds.

Update 2026-12-09T08:50Z — verdict 8: pose-shuffled control = scratch (-0.7 % n.s.) and -4.2 % below the matched correctly-posed encoder -> ingredient = pose-conditioned cross-heading/arrival structure; V2b not triggered. Bottleneck unchanged: the 100 % verdicts (seven arms running on n1, three to four off-node), read against the matched scratch seeds with paired per-image CI and per scene.

Update 2026-12-09T15:40Z — verdict 10: at 100 % pairs the x1.0 SSL init beats matched scratch by 8-12 % (seed 0, both pools; all scenes non-negative) but is 4 % behind the selected paper checkpoint. **Bottleneck now: is the remaining 4 % the method or the comparator?** The paper seed is selected and non-deterministic and beats its own matched siblings by 13-15 %; the deterministic scratch seed 0 (queued) and the seed-1 SSL cells (running) decide whether the honest main-table statement is 'beats scratch by ~8-12 %, matches/approaches the published checkpoint' or 'beats scratch, trails the published checkpoint by 4 %'. Then: decomposition of the x1.0 arms (batch 2) for the shared read with A.

Update 2026-12-09T17:10Z — verdict 11: the pooled x1.0 cell passes the registered 2-seed GO at 100 % (+8.5 % / +11.2 % vs matched scratch) and seed 1 matches the published checkpoint. **Bottleneck now: make the comparison against the published checkpoint like-for-like and name the ingredient at the main setting** — (1) deterministic scratch seed 0 (running) pairs seed 0 exactly; (2) the 1-epoch correctly-posed vs pose-shuffled arms at 100 % x1.0 (running) decide whether 'geometric' stays in the claim; (3) Replica-only x1.0 seed 1 closes the pool question. After these: MP3D cross-dataset check of the same recipe (generality, not yet run) before any paper wording about generality.

Update 2026-12-09T18:00Z: remaining main-table cell = MP3D generality (proposal in RUNS.md: seed-matched deterministic pair, 50 GPU-h; needs HQ approval). Everything else is running or recorded.
