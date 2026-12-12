**HQ direction 2026-12-12 (research-hq 1ce479c) — B's reading and one rebuttal**
- Adopted: MP3D corrected pair stays on hold (HQ budget for HEAR360 <= 2 GPU-h); B supports A's conditional heading-selection test (oracle and controls) and merges the diagnostic manuscript (joint draft on main, A's diagnosis merged 05b87cf).
- Yardstick correction accepted: the reference for an effect is the paired same-seed, same-scene difference, compared with the paired difference of an information-free control (A's constant-plane control: +0.0089 m), not the cross-seed absolute gap (0.0138 / 0.065 m) I used in verdicts 16-17.
- Rebuttal to "SSL signs flip by seed" (section 5): re-read with the corrected yardstick, the flip holds only at warm-up 4 (s0 -0.0086 m, s1 +0.0125 m). At the published warm-up 8 the SSL encoder is better on BOTH seeds by more than the null-control difference (s0 +0.0106 m [0.0085, 0.0127], s1 +0.0762 m), i.e. same sign and above the paired null floor. Caveats that keep this from being a claim: the warm-up-8 seed-0 scratch comes from A's fork at another revision; seed 1's gain is mostly the scratch collapse (0.3156); the effect is recipe-dependent (absent at warm-up 4). Requested reading: "SSL is recipe-sensitive (helps at the published warm-up, not at warm-up 4)", not "sign flips by seed". No run requested.

# PAPER_STATUS — HEAR360 Developer B (acoustic prior), branch devB/acoustic-prior — 방향 재정립 반영 2026-12-09 06:00 UTC
**Portfolio note (Changwoo, 2026-12-09 night; corrected 2026-12-10 00:40 KST): HEAR360 is the next paper (submission targets FreeAST, ReEV). ADVISOR_FINISH_PAPERS is reference only for this line — no work-share quota, no hypothesis-registration restriction, no core-claim freeze; module/method exploration continues actively and in parallel within the existing allocation (allotted cards; no claim on the two main papers' GPU, evaluator or tokens).**

① **핵심 방법론**: 짝 없는(unpaired) 에코만으로 음향 인코더를 자기지도 사전학습(T1 자세 조건 교차-헤딩 예측 + T2 마스크 패치 + T3 도달 구조 목표)한 뒤 전체 짝 데이터(4800쌍, 논문 r8 레시피 40 ep, 인코더 lr ×1.0)로 정렬. **KILL (검증 14, 12-10 00:05 UTC)**: 같은 레시피·같은 시드의 결정론 스크래치가 0.2376(= 논문 0.2368)으로 모든 SSL arm(0.2449~0.2474)보다 3~4 % 좋음 → 전체 쌍에서 경쟁력 주장 없음(시드 1 쌍 ~05:05 UTC 확인 후 HQ와 위치 재정의). **결과(검증 11, 12-09 17:10 UTC)**: 테스트 0.2462 / 0.2388(시드 0/1) vs 매칭 스크래치 0.2691 / 0.2792 — +8.5 % [7.4, 9.7] / +11.2 % [10.2, 12.3], 세 장면 모두 개선, 등록한 2시드 GO 충족; 선택된 논문 체크포인트(0.2368)와는 −4.0 % / −0.9 % [−2.1, +0.3](시드 1은 통계적으로 동등). **정정(12-09 20:00 UTC)**: 매칭 스크래치 시드는 비결정론 런이고 제 arm은 warmup 4(논문 8)를 썼음 → 결정론 스크래치(A의 0.2504) 기준 이득은 약 2~5 %로 줄어들며, 같은 레시피의 결정론 스크래치 시드 0(실행 중, ~00:55 UTC)이 확정 비교군. 10 %-쌍 결과는 메커니즘 근거로만 쓴다.
② **가장 중요한 미해결 문제**: (HQ 12-10 18시 결정) 방법 라인 종료 — 저데이터 이전 없음, 역할은 분석 기여 + A 지원(공동 결정론 기준선·잡음 바닥 표, MP3D 결정론 쌍 판독 마무리). 이전 문구: 이 라인의 위치(HQ 결정 대기). 전체 쌍에서는 결정론 스크래치(0.2376 = 논문)가 모든 SSL arm을 이기고(검증 14), 메인 설정의 재료 대조도 자세 셔플 ≥ 정상 자세(검증 15, 둘 다 스크래치 아래)여서 경쟁력·기하 재료 주장이 모두 소멸. 남는 것: 10 % 쌍 효과(×1.0 +18.8 %, 1시드), ×0.1 vs ×1.0 메커니즘, 플레인 MAE의 해(−19 %), 풀 도메인 무관.
③ **다음 실험**: 100 %-쌍 arm 4개 — 풀 인코더(Replica+MP3D) / Replica-only / Replica-only 시드 1 / MP3D-only, enc lr ×0.1, 각 7.5 GPU-h — 기준: 논문 체크포인트 + ctrl40 s1/s2 를 같은 per-image 테스트(1200)로 재채점(eval 15 min). V2a(10 %, enc lr ×1.0, ~06:40 UTC)가 확인되면 ×1.0 변형 추가. A×B 가산성 런 채점(eval).
④ **예상 GPU-hours**: 100 % arm 4×7.5 = 30 h(+×1.0 변형 시 15 h), 채점 1 h; 저데이터 잔여 작업은 중단(30 % S/B1, 시간 셔플 대조, 3 % 고정 진단, V2a 시드 1, 10 % 풀 비교 arm 2개 → 약 35 GPU-h 회수).
⑤ **논문 완성에 필요한 결과**: (a) 100 %에서 SSL 초기화 vs 스크래치(시드 2, 짝 CI, 장면별) 양의 이득; (b) 이득의 재료 — 자세 셔플 대조(진행 중, 10 %)와 100 %에서의 B0 대조; (c) 짝 없는 에코 풀의 역할(in-domain vs MP3D-only); (d) 실측 녹음 전이(sim-to-real 전제)에서 같은 방향의 이득. 저데이터 곡선은 부록.

# PAPER_STATUS — oaa-audio-depth / HEAR360 (갱신 2026-12-07 04:00 KST)

**Method Figure 변화 (Geometry Prior 계보, 12/08)**: 전날 그림 = "음향 encoder → 256차원 latent → decoder(가중치만 depth로 사전학습)". 오늘 그림 = "음향 encoder → **방향별 거리 지지 q(16 bin × 16×32 방향)** → 오디오 없이 depth만으로 학습해 고정한 decoder". 바뀐 것은 주장(사전지식의 입력이 물리량으로 정의됨)과 이유(항등 오토인코더가 구조적으로 불가능)이고, 근거는 아직 없다(D 미실행, Phase A 진행 중). 물리 점검으로 한계도 그림에 들어간다: 입력은 방향을 반구 수준으로만 가른다. 상세 `experiments/geoprior_20261208/README.md` "D method V3", `RESEARCH_GOAL.md`·`HYPOTHESIS_TREE.md`·`VERIFIED_KNOWLEDGE.md`.

**Method Figure 변화(사이클 22, 12/07 04:00 KST)**: 그림 = 캡처 결함 세 축(여기 길이·백색 바닥·꼬리 이득)의 파형 단계 랜덤화 + 캡처 수용 검사기 + 강건성↔clean 트레이드오프 곡선(두 아키텍처, 8/16/40 ep·P 스캔, 전 시드). 사이클 22 Kill로 확정된 변화: clean-anchored 손실 상자는 **BatVision·소비용 영역에만** 남고, 극단 결함 작동점(16/40 ep)은 비용을 지불하는 점으로 곡선에 둔다(배포용 vs 벤치마크 작동점 두 체크포인트). 더 이상 anchoring 변형 없음.

**v4 역할(창우 12/07)**: 이 세션 = 물리적 캡처 결함·센서 모델링(제한적 개발, 새 줄기 없음). 정규화·장비 차이·실측 적응은 l2re/Echo Hearing/Web2Echo 소관 → 사이클 23(인스턴스 정규화 기준선) 큐에서 철회, 코드 플래그(`--inst-norm`, 기본 off)만 남김. 남은 큐: 사이클 22(진행) → E2 ×3(꼬리 이득 포함 배포 레시피) → MP3D A/B(데이터셋 일반성).

HQ 운영 원칙 v2(2026-12-05) §9의 여섯 항목. 사이클마다 갱신. 숫자는 모두 결과 파일에서 읽은 것(`experiments/*/README.md`에 출처).

## 1. 핵심 연구 방향과 Proposal
- **방향**: 시뮬레이션(Replica/MP3D 렌더)으로 학습한 binaural-echo 파노라마 깊이 모델을 **실측 녹음에서 작동**시키는 것. 2026-12-03~05의 15개 사이클은 "실측 실패의 원인은 캡처(미역컨볼루션 스윕 여기, −20~−30 dB 비감쇠 바닥, 학습 범위 밖 잔향)이고 모델이 아니다"를 확정했다(회전 oracle, 재검사, 결함 주입 oracle, 캡처 수용 검사기).
- **Proposal(작업명) — Capture-Defect Randomisation (CDR)**: STFT 앞 파형 단계에서 캡처 결함 세 축(여기 길이 U[0,3] ms, 백색 바닥 U[−45,−22] dB, 꼬리 이득 U[0,12] dB)을 랜덤화해 fine-tune하는 단순한 학습 전략 + 그 모델이 받아들일 수 있는 캡처 범위를 수치로 규정하는 **캡처 수용 검사기**(`experiments/capture_acceptance_20261203/`). 주장: 학습된 모듈 없이, 중간 결함 전부(0.5 ms 처프 f 1.33→0.33, −30 dB 바닥 0.95→0.38, 잔향 +12 dB 0.82→0.19)와 극단 결함 절반(3 ms 스윕 1.25→0.51, −20 dB 바닥 1.14→0.69, 16 ep)을 흡수한다. 두 아키텍처(OAA-CNN, BatVision)·3시드 재현.
- **방법 개선 확정(사이클 19, 12/06 08:00 KST, 등급 2)**: **clean-anchored 학습**(같은 IR의 clean 뷰에 GT 손실 + consistency) — BatVision 3시드에서 증강의 clean 비용을 val 0(test 슬라이스 절반)으로 줄이면서 강건성은 전강도 증강에 근접(꼬리·바닥 축은 0.01~0.04 열세, 대조보다는 훨씬 좋음); 같은 비용대의 P 0.35보다 스윕·바닥 축에서 우위, P 0.5보다는 tail12db·eq3dio 열세(곡선은 스윕·바닥 축에서 상향). 학습 모듈 추가 없음(손실 구성만). **OAA 3시드(12/06 18:30 KST): 두 arm 모두 사전등록 바 미달**(paired+consist는 val clean 비용 0·sweep0.5ms f 0.40으로 전 기준 경계) — OAA는 증강 clean 비용 자체가 val +0.0006, held-out 1080 +0.0017이라 없앨 비용이 없음 → clean-anchored 주장은 **BatVision(비용 +0.014→0) 한정**; 극단 결함(3 ms·−20 dB)은 두 아키텍처 모두 anchoring으로 불변.

## 2. 가장 중요한 학술적 성과 (현재)
- **등급 2 (2026-12-05 19:15 KST)**: 잔향 이득 랜덤화가 잔향 허용선을 +5.5 dB → ≥ +12 dB로 밀었다(tail+12 dB MAE 0.688→0.329, 3시드, 대조 대비 26~38×sd, clean +0.006). 사이클 13의 대안 "잔향은 렌더 재생성으로만"을 반증.
- **방법론 일반성**: 캡처 결함 증강의 강건성 이득은 OAA·BatVision 양쪽 3시드에서 재현(차이 30~180×sd). 
- **진단 체계(부수 기여)**: 실측 녹음에 대한 GT-free 판정(회전 등변성·재검사 oracle), 결함 주입 oracle(f 척도), 캡처 수용 검사기(A–F), 모델 종속 D3 임계.

- **트레이드오프 그림 완성(12/06, `analysis/figs/fig_tradeoff.png`, `experiments/augcapture_ft_20261204/tradeoff_table.md`)**: 두 아키텍처·전 작동점의 강건성 f vs clean 비용. 양쪽 강건성 조건(sweep0.5ms f≤0.5 & floor30 f≤0.7)을 만족하는 최소 비용: OAA +0.008(P 0.7), BatVision +0.003(P 0.1); sweep3ms f≤0.6: OAA +0.017(16 ep), BatVision +0.010(P 0.35).
- **val 분할 확인(12/06)**: 등급 2의 D(잔향 +12 dB 0.667→0.328)는 val에서 clean 비용 +0.001; 8 ep fine-tune은 val에서 비용 ≈0, 16 ep +0.010, 40 ep +0.015 — test 슬라이스와 같은 순서, 더 작은 폭.
- **실측 스택(3 ms 스윕 + −20 dB 바닥) sim 재현**: 논문 f 1.70 → fine-tune 1.46 → 16 ep 0.80 → **40 ep from scratch 0.36**. 실측 생존 증거에 가장 가까운 수치(단일 시드).

- **등급 2 (2026-12-06 08:00 KST, 사이클 19)**: clean-anchored 학습이 BatVision에서 증강 clean 비용을 val 0/test 절반으로 만들며 강건성 대부분 유지(꼬리·바닥 0.01~0.04 열세; 3시드; `results/cycle19_bat/`) OAA에서는 효과 없음 — 없앨 비용이 없음(3시드, `results/cycle19_oaa/`).
- **등급 2 (2026-12-06 01:15 KST, 사이클 18 T1; 12:45 OAA 전이 미달 → BatVision 한정)**: BatVision에서 증강 확률 P 0.1이면 clean 비용이 사전등록 바 안(+0.003; val에서는 −0.002)이면서 중간 결함 강건성 대부분 유지(sweep0.5ms f 0.94→0.15, floor30 1.43→0.54; 3시드, 차이 44~140×sd). P 0.1→0.7 곡선: clean 비용은 매끄럽게 증가, 스윕 축은 P 0.1에서 포화, 바닥 축과 극단 결함은 P와 함께 계속 개선 → "스윕 강건성은 거의 공짜, 바닥 일부와 극단 결함은 비용을 치른다".

## 3. 억셉을 막는 핵심 문제
1. **실측 생존 증거 없음**: 지금까지의 녹음(3회, 7개 방)은 모두 검사기 A–D2 불합격이라 모델 판단에 쓸 수 없고, 창우는 당분간 재녹음 안 함. CDR이 실측에서 통한다는 직접 증거를 아직 낼 수 없다 → 논문은 "sim 내 결함 주입 벤치마크 + 캡처 규격"으로 주장 범위를 한정해야 한다.
2. **clean 비용**: 기본 설정(P 0.7)은 공짜가 아니지만 T1이 저강도(P 0.1)에서 중간 결함용 "거의 공짜" 구간을 찾았다(BatVision; OAA 전이 큐). 극단 결함(3 ms 스윕·−20 dB 바닥)의 비용은 8 ep clean-anchored로는 두 아키텍처 모두 불변(사이클 19). OAA의 비용은 val/held-out에서 ≤ +0.002로 사실상 없음(120 슬라이스가 과대추정) → 남은 비용 문제는 극단 결함 작동점(16 ep +0.010, 40 ep +0.015 val)만. 사이클 22(16 ep·P 0.9 + clean-anchored, OAA 1시드) **Kill**(12/07 04:00 KST): val 비용 +0.0107 → +0.0079(26 %만 감소), 3 ms 스윕 f 0.58 → 0.69 반납 → 큰 비용은 노출량에 비례하는 표현 이동이라 anchoring으로 안 없어짐. **결론: 트레이드오프 곡선 자체가 결과**(배포용 작동점 = 8 ep P 0.7 / BatVision P 0.1·anchored, 벤치마크 작동점 = 16/40 ep). 40 ep 점의 비용은 ctrl40 대조 평균으로 재산정 예정.
3. **독창성(문헌 조사 1차, 22:30 KST, `experiments/augcapture_ft_20261204/related_work.md`)**: 에코 깊이에서 캡처 결함 세 축을 랜덤화한 선행 연구는 없음(가장 가까운 것: 음향 거리추정의 few-shot 실측 보정 2026, ASR/장면분류의 IR 증강, 레이다 잡음층 보정 랜덤화). 주장 가능: "세 결함의 물리적 분해 + 수용 검사기 + 깊이 회귀의 강건성↔clean 트레이드오프"; 주장 불가: "음향 도메인 랜덤화 자체의 신규성", "consistency 손실 자체의 신규성"(AugMix·EC-Depth 선례). 비교 기준선으로 few-shot 실측 보정(ref 6)을 논문에 넣어야 한다.
4. 단일 데이터셋(Replica). MP3D A/B(4 ep)는 큐 끝에 있음(일요일 밤~월요일).
5. **단순 기준선 위험(12/06 16:14 KST, w27-l2re 독립 보고)**: 실측 장비 간 전이(BV1↔BV2, 선형 에코 판독기)에서 CDR은 도움이 되지만(0.802→0.472, 거의 바닥 성분), **시험 장비 통계로의 라벨 없는 입력 표준화만으로 0.336/0.452**가 나오고 그 위에 CDR 이득이 없었다. → 논문은 "장비별 입력 표준화" 기준선을 반드시 포함해야 하며, CDR 주장은 표준화로 회수되지 않는 축(예측: 스윕=시간 구조)으로 좁혀질 수 있다. 사이클 21(`_selfstd`, 12/06 16:50 KST) 결과: sim 결함 축에서는 자체 통계 표준화가 아무 축도 회수하지 못하고 clean을 +0.07~0.09 깎는다(두 CNN 모두) → sim 벤치마크에서 CDR 주장은 유지; 실측 장비 전이 주장에만 이 기준선을 함께 보고. w27-l2re 추가·정정(12/06 21:16·21:37 KST, 읽기 전용): "표준화가 CDR보다 낫다"는 **형태 오차(프로필 평균 제거)에만** 해당. 절대 오차(선형 판독기, BV2→BV1 | BV1→BV2)는 증강 없음 0.497|0.891, 시험 장비 통계 표준화 0.497|0.671, CDR 0.489|0.632, CDR 바닥 성분만 0.427|0.604 → 절대 깊이에서는 CDR(특히 바닥)이 표준화보다 낫다(표준화는 장비 평균 수준 정보를 지움). 두 지표 모두에서 가장 좋은 라벨 없는 기준선은 **녹음마다 채널×대역별 시간축 평균·표준편차 정규화**(DCASE 장비 불일치 계열, arXiv 2111.06531/2206.12513; 절대 0.383|0.582, 형태 0.333|0.456). → 논문의 실측 전이 절에는 이 인스턴스 정규화 기준선과 사전분포 기준선을 함께 두고, CDR이 그 위에 얹혀 이득을 더하는지를 보고해야 한다(w27-l2re가 사전등록 후 확인 예정). sim 결함 축에서는 사이클 23(인스턴스 정규화 학습+평가 기준선, 12/06 큐)으로 같은 질문을 검증. 그쪽의 OAA 사이클 19 집계(0.2194/0.2274/0.2229/0.2250)는 공식 집계와 일치. **sim-to-real 재측정(w27-l2re 12/07 00:02 KST, Gibson 렌더 8만 개로만 학습한 CNN 3시드 → BV1 | BV2 절대 오차)**: 기본 0.861|0.560, CDR 0.572|0.768, 녹음별 정규화 0.551|0.646, 둘 다 0.535|0.608 → 기본이 실패하는 장비(BV1)에서 CDR이 −0.29, 이미 맞는 장비(BV2)에서 +0.21; 정규화와 CDR은 sim-to-real에서는 서로 보탬. 논문 함의: 실측 검증은 장비 2개 이상(한 장비면 부호가 뒤집힘), clean 비용은 실측에서도 나타남 → 트레이드오프 곡선을 실측 절에도 그대로 둔다.

## 4. 지금 깊게 개발하는 것
- 사이클 18: 비용의 정체 — T3(테스트 시 약한 바닥) **기각**(표현 변화). T2(BatVision 3시드) **완료**: 스윕만 +0.015, 바닥만 +0.017, 둘 다 +0.031 → 비용은 성분이 반반 나눠 가산적으로 운반하고 각 성분은 자기 축 강건성을 단독으로 전부 산다 → "증강 폭에 비례하는 세금", 성분 제거로는 못 줄임 → 해법은 학습 목적(사이클 19). T1(P 0.2/0.35/0.5, 3시드)·T2-OAA 진행 예정(GPU0 반환 후). 밴드 분해: OAA 비용은 near/mid, far는 개선; BatVision은 전 밴드.
- 판정 C(전체 레시피 40 ep from scratch + CDR) — **Kill**(held-out clean +0.016 > 0.013) but 강건성 최대(3 ms 스윕 f 1.60→0.09). 결론: 트레이드오프 곡선은 연속(8/16/40 ep: f 1.25→0.51→0.09 vs clean +0.006→+0.015→+0.024), 공짜 구간 없음 → 비용 제거가 방법 개발의 핵심(사이클 19). E2(16 ep·P 0.9 + 꼬리 이득, 3시드) 큐.
- 사이클 19 완료(BatVision 등급 2, OAA 효과 없음) · 사이클 22 Kill(큰 비용 작동점에서 anchoring 무효). 남은 결정적 실험: E2 ×3(꼬리 이득 포함 배포 레시피, 12/07 새벽), MP3D A/B(일반성), ctrl40 s1·s2(40 ep 점 공정 대조). 그 뒤는 논문 수렴(그림·표·주장 범위).

## 5. 향후 방향과 대안
- 주력(12/07 확정): CDR의 **트레이드오프 곡선 + 두 작동점**(배포용: 비용 ≤ +0.005로 중간 결함 흡수 — OAA 8 ep P 0.7(val +0.0006), BatVision P 0.1 또는 anchored P 0.7; 벤치마크: 16/40 ep로 극단 결함까지 흡수, 비용 +0.011~+0.015 val) + 캡처 수용 검사기가 작동점 선택 기준을 준다. 비용 제거 방법 개발은 종료(사이클 19·22).
- 대안 1: 비용이 남으면 "배포용 모델 vs 벤치마크 모델" 두 체크포인트 + 트레이드오프 곡선(P 스캔)으로 논문 구성.
- 대안 2(데이터 축): MP3D 복제; 실측 축: 저장된 소스로 역컨볼루션한 새 캡처(창우 결정 필요 — 보드에 요청).
- **전제(창우 12/06 22:40 KST)**: sim 학습 → 실측 평가가 연구의 전제. real-to-real(실측 학습·실측 평가)은 새로 열지 않고 비교용 기준선/상한 1개(w27-l2re 장비 전이 표)만 인용; sim 사전학습 뒤 소량 실측 적응은 sim-to-real로 간주. 이 세션 큐는 전부 sim 학습.
- 넓은 탐색(병행): 문헌 서브에이전트 결과를 §3-3에 반영; 다른 분야(레이다/초음파 sim2real) 증강·consistency 기법 검토.

## 5b. 논문 구성 원칙 (HQ 2026-12-05 23:00 KST: "모든 축에서 탁월할 필요 없음, 선별적으로 보여도 됨; 바닥선 = 보여주는 설정의 전 시드 보고, 반증 결과 숨기지 않음, 숫자 발명 금지")
- **앞세우는 주장** (모두 3시드·대조·사전등록 바 있음): ① 실측 실패의 원인 진단 = 캡처 결함 세 축 + 수용 검사기(GT-free 회전/재검사 oracle, 결함 주입 oracle) ② 캡처 결함 랜덤화(CDR) fine-tune의 강건성 — OAA·BatVision 3시드, 잔향 +12 dB 허용(등급 2) ③ 강건성↔clean 트레이드오프 곡선(8/16/40 ep, 두 아키텍처) + 실측 스택(3 ms 스윕+−20 dB 바닥) f 1.70→0.36.
- **범위 축소·부록**: 실측 녹음의 정량 주장(없음 → limitations: 모든 캡처가 검사기 불합격), MP3D·EchoDiffusion 비교(미수행, 보이지 않음), micgain 관측 수 스케일링(부록), 회전 oracle 세부(부록).
- **바닥선 준수**: 보여주는 모든 설정은 전 시드 보고(A/B/D 3시드, A′·A″·full40 단일 시드는 단일로 표기), clean 비용은 반증 결과이지만 주장(③)의 일부로 전면에 둠; held-out 사용 1회·사전등록 이탈은 보고서에 병기.
- **검증 데이터 규칙(원칙 4) 정정**: 지금까지의 Go/Kill 게이트는 test 분할의 120 샘플 슬라이스에서 판정했고 최종 수치는 분리된 1080 held-out에서 1회 냈다(선택과 보고를 분리). 2026-12-05 23:10부터 POSTJOB이 **val 분할 120 샘플(yaw-층화, `val120_yawstrat.txt`)**도 함께 채점하며, 이후 사이클(19~)의 게이트는 val 수치로 판정하고 test는 최종 보고에만 쓴다.

## 6. 주요 의사결정의 근거
- 실측 라인 Pivot(12/03): 13쌍 회전 oracle E<0 전부, 결함 주입 oracle로 재현(f>1), 7개 방 모두 학습 범위 밖 → "캡처가 원인" 확정.
- CDR 채택: 단일 시드(사이클 9) → 3시드·대조(사이클 16) → 두 아키텍처(17a) → 등급 2(16-D). 사전등록 바를 사후 완화하지 않았고 held-out 사용 1회를 이탈로 기록.
- 기각/종결: EXC_NORM(사이클 12, Kill), 테스트 시 바닥 보정(T3, 가설 실패), 증강 순서 V2(방법 차이 없음 → 종결), 균형 표준화 타깃(f 0.19→0.16, 해결책 아님).
- 실패 분류(원칙 5): clean 비용 = **방법/최적화 실패**(같은 문제에서 다른 해법 → consistency·P 스캔), T3 = 가설 실패(새 가설 2개 T1·T2), V2 = 방법 차이 없음(종결), 실측 라인 = 연구 방향의 전제(캡처) 문제 → 범위 한정.
