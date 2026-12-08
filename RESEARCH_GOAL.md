# RESEARCH_GOAL — HEAR360 geometry-prior lineage (fixed question; 2026-12-08)

1. We study panoramic depth from multi-heading binaural echoes (no RGB or depth at inference),
2. to find out whether scene-geometry knowledge learned WITHOUT audio can be separated from the
   acoustic identification of that geometry, and what the echo itself contributes,
3. so that readers understand how much of an "audio depth" result is acoustic evidence and how
   much is a learned room prior, and can train such models with few audio-depth pairs.

**Problem = state + cost.** State: audio-depth models learn geometry and acoustic reading jointly
from paired data. Cost (measured here): accuracy at a 10% pair budget, and accuracy retained
under shuffled echo / silence (a model that keeps its score is generating plausible rooms).

**Claim allowed only if:** at 10% pairs the method beats decoder pretraining by a paired CI, and
the gain disappears under shuffled echo, same-scene echo swap and silence. Otherwise the
honest result is the measured split between prior and evidence.

Scope: Replica off3 scene-disjoint split first; one dataset does not support "general".
Details and pre-registration: `experiments/geoprior_20261208/README.md`.
