# HQ_QUEUE — OAA / HEAR360 — 상태: **휴식 중(mgrep 4런은 HQ가 n11에서 재개 중) → 재개 시 검증 필요**
> HQ 2026-12-07 저녁 (창우 지시). 공통 원칙: `~/research_guide/directive_20261207/CONCEPT_COMMON.md`(컨테이너는 `/root/research_guide/...`) — 구조가 아니라 개념으로 승부, Prior+Ours≠Ours 실패, 공통 평가 양식(Prior Work·Ours·Main Comparison·Generalizability·Ablation·Novelty·AC Verdict·Next Action). 아래 항목은 확정 방법이 아니라 검증할 가설이다. 사전등록 후 실행하고, 결과는 PAPER_STATUS.md에 반영한다.

- 긍정 재평가: Capture Defect Randomization(CDR)을 BatVision에도 적용해 강건성이 개선되면, 우리 모델의 필요성과 별개로 **CDR 자체의 범용성** = 독립 contribution(Prior + Ours 관점).
- 약점: 증거가 시뮬레이션 결함 주입 위주. 실측에서 다른 domain adaptation보다 효과적인지 미입증, 물리 기반 augmentation 대비 차별성 부족.
- **재개 시 검증(저투자)**: y(t) = s(t) * h(t) + n(t). Farina swept-sine IR 측정(AES 2000)처럼 실제 캡처 시스템 전달 특성에서 augmentation/보정 범위를 정하는 Capture-conditioned Augmentation. 일반 역컨볼루션은 기여 아님. 실측 녹음이 부족하므로 큰 자원 투자 안 함.
- 운영 메모: n4 카드 0–3을 창우 지시로 비우면서 0820_mgrep m18_s2·m24_s1·m14_s1·m20_s1을 n11 카드 0–3에서 --resume(ep22/18/30/20) 중, 로그 comparison_0820/<run>/resume_n11_20261207.log.

## 추가 (창우 2026-12-08): GitHub 검토 피드백 — HEAR360 (ICCV), 활성
기준: 단순 성능 향상이 아니라 선행연구로 해결되지 않는 문제를 특정하고 새 방법의 필요성을 증명. 모듈 이름 바꾸기·실험 범위 확대는 개선책이 아니다. (검토 시점 main 261fe9b)
- **최우선 선행연구 V2E-CCL (CVPR 2026 Findings, Ismail et al.):** 시각·재질 teacher와 음향 latent 정렬, 보고 RMSE 개선 Replica 28% / MP3D 48%, 공개 train_ccl.py에 RGB teacher depth distillation·material distillation·cross-modal contrastive. → "시각 지식을 쓰고 추론은 에코만"은 독창적이지 않다. **우리 차별점은 음향과 짝지어지지 않은 대규모 기하 데이터로 독립 학습한 깊이 복원 능력**이어야 한다. 그 외 BatVision(ICRA 2020, 필수 baseline), EchoDiffusion(AAAI 2025, 생성 기반 — 사전학습 decoder와도 차이 입증 필요), SAGENet(IROS 2025, 반사 방향·거리 단서).
- **기존 증거 정리:** AFM은 hop을 맞추면 CNN 대비 7셀 3승 4무(Replica 4ch 0.2496 동률) → AFM 도입만으로 강한 기여 아님(analysis/report_final_benchmark.md). CDR은 Cycle 16D 3-seed: clean 0.2211→0.2275(−2.9%), sweep 0.5ms 0.9717→0.3827(60.6%↓), 3ms 1.1272→0.8731(22.5%↓), noise −30dB 0.7582→0.4445(41.4%↓), reverb +12dB 0.6879→0.3290(52.2%↓). 단 시뮬 결함 주입이고 A/B 사전등록 종합 gate는 실패 → tail 증강만의 효과로 해석 금지. **CDR은 robustness contribution으로 유지, 실측 개선 전까지 메인 기여로 확정 안 함.**
- **Ours 후보 (우선순위 1): Acoustic Evidence-Guided Geometry Prior.** Acoustic evidence(어느 방향·거리에서 반사가 났는가)와 Geometry prior(부분 관측에서 전체 벽면·배치를 어떻게 잇는가)를 실제로 분리 학습. 인터페이스를 물리적으로 해석 가능하게: 방향 r에 대한 거리 d의 음향 지지도 q_θ(d | r, e, p) (e 에코, p 마이크 pose). 반사 경로 길이 ≠ 표면 깊이이므로 확정 sparse depth가 아니라 불확실성 있는 관측으로 취급. 코드: model/oaa.py — ViewEncoder·InterMicAttn 재사용, RayMicAttn을 방향별 evidence 추출에, OAAv2Depth._decode()에서 독립 학습 geometry decoder 실험, train_oaa.py 기본 경로 유지·별도 config. 기존 range-bin 확률→기대 깊이 경로가 있으므로 대형 신규 네트워크 불필요.
- **Main comparison (같은 paired 예산):** A 기존 HEAR360(geometry-only 학습 X) / B decoder pretraining + 전체 FT / C frozen decoder + audio encoder·latent mapping / **D Ours(acoustic evidence + 제약 기반 복원)**. D가 B·C를 못 이기면 새 방법의 필요성 없음. (12/8 집중 지시의 4조건 feasibility와 합쳐 A·B·C·D + audio-free/shuffled 대조로 진행)
- **결정적 실험 1 — 독립 기하 학습의 가치:** 기존 Replica·MP3D depth만(추가 시뮬 없음). paired 예산 10%·100%, 미학습 장면, 2/4/8채널. GO: 10% 예산에서 최강 baseline 대비 MAE 5% 이상 감소, paired CI 하한 양수. KILL: 단순 decoder pretraining과 차이 없음, 또는 음향 교환 시에도 정확도 유지. 소규모 subset, 초기 2 seeds.
- **결정적 실험 2 — 실제 음향을 쓰는가:** 올바른 에코 / 같은 장소 다른 에코 / 무음 / 마이크 pose 교란, 마이크 수 증가에 따른 개선 폭. 그럴듯한 방 생성 ≠ 실제 공간 복원.
- **논문 핵심 그림:** 더 적은 음향–깊이 paired data로 더 정확한 360° 복원 — 성능-데이터 곡선.
- **중단:** backbone(음향 encoder) 교체 반복.
- **AC verdict(검토자):** ICCV Accept Score 50/100(새 방법 검증 필요), Research Potential 8.0/10.
- GPU: HQ가 n12 카드 3·4를 예약해 둠 — 실행 스크립트를 NFS hq_launch/에 쓰고 HQ에 알리면 n12에서 띄움.
