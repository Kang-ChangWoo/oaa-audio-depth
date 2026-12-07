# HQ_QUEUE — OAA / HEAR360 — 상태: **휴식 중(mgrep 4런은 HQ가 n11에서 재개 중) → 재개 시 검증 필요**
> HQ 2026-12-07 저녁 (창우 지시). 공통 원칙: `~/research_guide/directive_20261207/CONCEPT_COMMON.md`(컨테이너는 `/root/research_guide/...`) — 구조가 아니라 개념으로 승부, Prior+Ours≠Ours 실패, 공통 평가 양식(Prior Work·Ours·Main Comparison·Generalizability·Ablation·Novelty·AC Verdict·Next Action). 아래 항목은 확정 방법이 아니라 검증할 가설이다. 사전등록 후 실행하고, 결과는 PAPER_STATUS.md에 반영한다.

- 긍정 재평가: Capture Defect Randomization(CDR)을 BatVision에도 적용해 강건성이 개선되면, 우리 모델의 필요성과 별개로 **CDR 자체의 범용성** = 독립 contribution(Prior + Ours 관점).
- 약점: 증거가 시뮬레이션 결함 주입 위주. 실측에서 다른 domain adaptation보다 효과적인지 미입증, 물리 기반 augmentation 대비 차별성 부족.
- **재개 시 검증(저투자)**: y(t) = s(t) * h(t) + n(t). Farina swept-sine IR 측정(AES 2000)처럼 실제 캡처 시스템 전달 특성에서 augmentation/보정 범위를 정하는 Capture-conditioned Augmentation. 일반 역컨볼루션은 기여 아님. 실측 녹음이 부족하므로 큰 자원 투자 안 함.
- 운영 메모: n4 카드 0–3을 창우 지시로 비우면서 0820_mgrep m18_s2·m24_s1·m14_s1·m20_s1을 n11 카드 0–3에서 --resume(ep22/18/30/20) 중, 로그 comparison_0820/<run>/resume_n11_20261207.log.
