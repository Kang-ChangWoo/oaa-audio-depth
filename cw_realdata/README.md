# cw_realdata — 리얼 녹음 추론 파이프라인 (synthetic→real zero-shot)

## 폴더 구조
```
data/<scene>/               # 원본 녹음 (room / corner / hall) + zip 보관
  clipped_audio/            #   mono_{45..360}deg_clip_1s.wav (44.1kHz, 8마이크 45° 링)
  batvision_XX_YY/          #   180° 마주보는 마이크 페어의 스테레오 캘리브레이션 (corner/hall)
data/corner_new/<rig>/      # 2026-10-23 corner 재녹음: 3dio / 3dio_sm (hear360_XX_YY 캘리브레이션 + mono_audio + clipped_audio)
results/<scene>/            # 추론 결과: pred_{replica|mp3d}_{oaa|bat|eco}.npy/.png (oaa: room/corner/hall=AFM, corner_new=논문 oaa_r8_fin)
  summary.png               #   모델 3종 × 데이터셋 2종 그리드
  summary_horizon.png       #   수평선 프로파일 오버레이
  extra/                    #   mirror 변형, 정렬된 파형(_wav48.npy), 구버전 산출물
results/audit/              # 입력 감사 산출물 (input_audit.png, TDR 보정 실험)
infer_realdata.py           # OAA/BatVision/EchoScan 추론 (--scene, --run, --data-module, --highpass, --match-tdr, --save-wav48, --tta-rot)
paper_grid.py               # results/paper/<scene>/grid.png + Rep↔MP3D 합의 표 (논문 체크포인트 × 전처리 [× rotTTA])
infer_realdata_eco.py       # EchoDiffusion 추론 ($ECHODIFF_PY 전용 env, extra/_wav48.npy 사용)
results_summary.py          # summary 그림/수치 재생성
input_audit.py              # sim-to-real 입력 감사
```
모델: oaa = 캠페인 최고 8ch(Replica판 `0820_sslam_llrd_r8vd_rep` 0.2363 / MP3D판
`0820_eatllrd_r8novd_mp3d` 0.7306), bat = BatVision `bat_r8_fin`, eco = EchoDiffusion
`eco_r8_fin`/`eco_r8`.

## 실행
```
python3 cw_realdata/infer_realdata.py --scene room --tag _replica_oaa                       # 기본(Replica OAA)
python3 cw_realdata/infer_realdata.py --scene hall --run comparison/bat_r8_fin --data-module data_0422 --tag _replica_bat
$ECHODIFF_PY cw_realdata/infer_realdata_eco.py --run comparison/eco_r8_fin --data-module data_0422 \
    --wav48 results/room/extra/_wav48.npy --out-dir results/room --tag replica_eco
python3 cw_realdata/results_summary.py && python3 cw_realdata/input_audit.py
```

## 학습 계약으로의 매핑 (가정 전부 infer_realdata.py docstring에)
- 학습 r8 = binaural(L/R=yaw±90°) × yaw 4방향. 8마이크 링을 명목 귀 방위각 최근접으로 배정
  — 리얼 리그의 180° 스테레오 페어(45/225 등)가 모델의 yaw-페어와 정확히 일치.
- 직접음을 학습 계약(49번째 샘플)에 정렬. **정렬 기준은 전역 피크가 아니라
  onset(>50% max 첫 교차 후 1ms 내 국소 피크)** — hall/215°에서 늦은 반사음(25ms)이
  직접음(3.6ms)보다 커서 argmax 정렬이 -21ms 오염을 만드는 사례를 발견해 수정(2026-09-08).
- 44.1→48kHz 폴리페이즈, WINDOW(2799/2823) 절단, yaw-페어 단위 피크 1.0 정규화(학습 계약 검증됨).
- 출력 파노라마는 45° 배수 회전 + 미러까지만 정의(리얼 리그 0점/손방향 미상).

## 입력 감사 결과 (input_audit.py, results/audit/input_audit.png)
| 항목 | REAL (24ch) | TRAIN sim | 판정 |
|---|---|---|---|
| tail/direct 에너지비 | **10.0** (2.9–27.9) | **1.1** (0.2–4.3) | ⚠️ 최대 갭 — real 직접음이 상대적으로 ~9배 약함 |
| direct 폭 | 0.20ms (–0.40) | 0.07ms | 스피커/마이크 대역 제한, ~3배 넓음 |
| 노이즈 플로어 | 0.042 | 0.002 | ~20배 (관측창이 58ms라 영향 제한적) |
| 페어 내 도착차 | −0.36~−0.75ms 일관 | 両귀 0 (계약) | per-채널 정렬이 계약에 부합 |
| hall 45/215 | −21ms 이상치 | — | 원인=argmax 정렬 버그 → onset 정렬로 해결 |

**TDR 보정 실험** (`--match-tdr 1.1`: tail을 감쇠해 sim 비율로): 레이아웃은 거의 불변
(r=0.94–0.97), 절대 거리만 +0.4~0.5m 이동(med 2.6→3.0m). 결론: **방위 레이아웃 판독은
진폭 도메인 갭에 강건하고, 절대 스케일에는 ±0.5m급 계통 편향 가능** — 실측 해석 시
uncorrected와 tdr-corrected 사이를 신뢰구간으로 볼 것.

## 씬별 결과 요약 (canonical, oaa 기준)
- **room**: 한 방향 0.3–0.5m 근접면 + 2.5–3m 벽 + 최원방 4.1m. 방 스팬 ~3.3×5.5m.
- **corner**: 90–135° 호에 0.7–1.4m 인접 벽 2면(코너 시그니처) + 반대 반구 3.8–4.7m.
- **hall**: 최근접 1.0m/최원방 4.3–5.1m, 모델 간 합의 가장 낮음(r≈0.49) — 10m 관측창을
  넘는 공간일 가능성.
- 모델 강건성 순위(제로샷): **OAA-AFM > BatVision ≫ EchoDiffusion**(Replica판 eco는 전 씬에서
  ~1m 평탄 텍스처로 붕괴, 장면 반응 없음).

## 전처리 권고 (2026-09-09 그리드 실험, results/audit/pred_*_{rep,mp}_{none,hp,tdr,hptdr}.npy)
GT가 없으므로 "독립 학습된 두 모델(Replica판 vs MP3D판)의 수평선 합의도"를 기준으로
{없음, 하이패스 200Hz, TDR 보정, 둘 다}를 3씬에서 비교했다.
- **권고 = 현행 최소 처리 유지**(onset→49 정렬 + 페어 피크 정규화 + 계약 STFT). 평균 합의 r=0.50으로 최고.
- **하이패스 기각**: 저주파 웨이브를 제거하자 예측 스케일이 붕괴(중앙값 2.6→0.5-0.7m).
  모델의 거리 판독이 저주파 잔향 에너지에 크게 의존한다는 뜻 — sim에도 LF 밴드가 있어
  "sim에 없는 성분"이라는 가정이 틀렸다.
- **TDR 보정은 기본값으로 채택하지 않음**: hall에서는 합의를 0.49→0.80으로 올리지만
  corner에서는 -0.66으로 불안정. 절대 스케일의 불확실성 구간(±0.5m) 추정용으로만 사용.

## 논문 체크포인트 × 전처리 3종 전수 비교 (results/paper/<scene>/grid.png)
논문 최종 pt(oaa_r8_fin, bat_r8_fin, eco_r8_fin/eco_r8) × {현행, 하이패스200Hz, TDR} × 3씬.
- **논문 모델들에서는 하이패스가 명확한 승자**: OAA Rep↔MP3D판 합의 r가 none 0.02/0.31/-0.63
  → hp 0.74/0.57/0.60 (room/corner/hall). 육안으로도 OAA·BatVision의 MP3D판에서 none의
  포화 아티팩트(>6m 붉은 덩어리)가 hp에서 사라지고 방 구조가 정리됨.
- AFM(0820) 모델들은 반대로 hp에서 스케일이 줄었음(위 절 참조) — 전처리 효과가 모델 계열
  의존적. 해석: 논문 CNN/BatVision은 실측 저주파 웨이브를 노이즈로 오독해 아티팩트를 만들고,
  sslam 계열은 저주파 잔향 에너지를 거리 단서로 사용.
- 실무 권고(수정): 논문 계열 모델로 실측 추론 시 hp200 적용, AFM 계열은 현행 유지 + 두 판 병렬
  확인. 최종 확정은 실측 GT 대조가 필요.

## corner_new (2026-10-23 재녹음, 2026-10-26 추론) — **논문 체크포인트만** (AFM 없음)
`data/hear360_3dio_corner.zip` / `data/hear360_3dio_sm_corner.zip` → `data/corner_new/3dio`, `data/corner_new/3dio_sm`.
`results/corner_new/<rig>/`의 `oaa`는 room/corner/hall과 달리 **논문 OAA-CNN**(`comparison/oaa_r8_fin`,
`comparison_mp3d/oaa_r8_fin`)이다. 캠페인 AFM 산출물은 2026-10-26에 corner_new에서 삭제했다. bat/eco는 동일(`bat_r8_fin`, `eco_r8_fin`/`eco_r8`).
```
python3 cw_realdata/infer_realdata.py --scene corner_new/3dio --run comparison/oaa_r8_fin --data-module data_0422 --tag _replica_oaa --save-wav48
python3 cw_realdata/infer_realdata.py --scene corner_new/3dio --run comparison_mp3d/oaa_r8_fin --data-module data_mp3d --tag _mp3d_oaa
python3 cw_realdata/results_summary.py corner_new/3dio corner_new/3dio_sm corner_new/3dio_sm_reclip   # 캡션 OAA-CNN 자동
```
- 코드 호환 수정: 9월 이후 `model/oaa.py`의 `_decode`가 `obs_valid` 인자를 받게 바뀌어 AFM 체크포인트가 TypeError로 죽음 →
  `model/audio_backbones_0820.py` 오버라이드에 같은 인자 추가(회귀: 9월 corner AFM 재실행 max|Δ| 6.5e-4 m, r=1.000,
  `results/audit/pred_corner_replica_oaa_regress20261026.npy`). 논문 CNN 경로는 영향 없음.
- 추가 파일: `mono_0deg`(0_180 페어)와 `mono_360deg`(180_360 페어)는 별개 녹음(corr 0.02). 스크립트는 기존대로 360만 사용.

### 입력 품질
| rig | clipped 피크 | 비고 |
|---|---|---|
| 3dio | 0.22–0.55 | 정상. 9월 corner(0.17–0.50)와 동급 |
| 3dio_sm | **0.001–0.002** (0deg만 0.055) | 제공된 1 s 클립 대부분이 펄스를 놓침. 원본 5 s에서도 L 채널 0.04–0.07, R 채널 0.005–0.008로 **R이 ~10배 약함**, 135/315 페어는 0.0015/0.0009로 사실상 무신호 |

3dio_sm은 (a) 제공 클립 그대로(`3dio_sm`)와 (b) 원본 5 s에서 전역 피크 8 ms 앞을 시작점으로 재클립(`3dio_sm_reclip`,
`data/corner_new/3dio_sm/clipped_audio_reclip/`) 두 가지로 돌렸다. **둘 다 신뢰 불가** — 마이크/게인 문제로 재녹음 권고.

### 결과 요약 (results/<rig>/summary.png, 현행 전처리, OAA는 `--erp-circular`(2026-10-26 재생성), 수평선 r은 oaa/replica 기준)
| rig | oaa/rep med | oaa/mp3d med | oaa Rep↔MP3D r | bat/rep r | bat/mp3d r | eco/rep r | eco/mp3d r | vs 9월 corner (45° 회전·미러 최적) |
|---|---|---|---|---|---|---|---|---|
| 3dio | 1.13 m | 4.31 m | **0.45** | −0.34 | 0.62 | 0.70 | 0.51 | 0.66 (mirror, 225°) |
| 3dio_sm | 2.12 m | 3.04 m | −0.42 | −0.02 | −0.75 | −0.22 | 0.35 | 0.51 |
| 3dio_sm_reclip | 1.02 m | 4.88 m | 0.53 | 0.67 | 0.30 | 0.08 | 0.30 | 0.52 |

- **3dio**: oaa/rep은 인접 벽 0.4 m + 반대편 3.7 m의 코너 레이아웃. oaa/mp3d는 현행 전처리에서 >5 m 포화 띠(med 4.33 m)가
  끼어 있음 — 9월 corner와 같은 증상이며 아래 hp200으로 해소. bat/replica는 전면 0.3 m 평탄(붕괴).
- **3dio_sm**: 모델 간 합의 부호가 제각각, bat/mp3d는 9.99 m 포화. 입력이 노이즈 수준이라 예측은 의미 없음. reclip도 마찬가지.

### corner_new/3dio — 전처리 × 회전 TTA (results/paper/corner_new/3dio/grid.png, 2026-10-26)
논문 모델(`comparison/oaa_r8_fin`, `comparison_mp3d/oaa_r8_fin`,
`bat_r8_fin`, `eco_r8_fin`/`eco_r8`) × {현행, hp200, TDR} 와, 새로 추가한 **리그 회전 TTA**(`--tta-rot`: 마이크 배정을
45°씩 8회 돌려 예측 → 파노라마 되돌려 평균)를 같은 씬에 돌렸다. 5 s 원본에 펄스가 채널당 1개뿐이라 펄스 평균은 불가.
```
python3 cw_realdata/infer_realdata.py --scene corner_new/3dio --out-dir results/paper/corner_new/3dio \
    --run comparison/oaa_r8_fin --data-module data_0422 --highpass 200 --tta-rot --tag _replica_oaa_hp_tta
python3 cw_realdata/paper_grid.py corner_new/3dio --cols none,hp,tdr,none_tta,hp_tta
```
| 모델 | Rep↔MP3D 수평선 합의 r: 현행 / hp / tdr / 현행+TTA / **hp+TTA** | 회전 자기일관성 r (Rep, MP3D; hp) |
|---|---|---|
| OAA-CNN (논문) | 0.47 / 0.51 / −0.03 / 0.66 / **0.78** | 0.63, 0.53 |
| BatVision | −0.51 / −0.46 / −0.46 / 0.47 / 0.53 | **0.02**, 0.13 |
| EchoDiffusion | 0.33 / −0.63 / −0.52 / – / – | – |

- **hp200** = `--highpass 200`: 48 kHz 파형에 200 Hz 4차 Butterworth 하이패스(영위상). 실측에 섞인 저주파 웨이브(룸 모드·핸들링)를
  제거. 논문 CNN 계열은 이를 "먼 벽"으로 오독해 >5 m 포화를 만들므로 필요하고, AFM 계열은 저주파 잔향을 거리 단서로 써서 역효과(상단 전처리 절).
- **hp200 + 회전 TTA가 최선**: 논문 OAA의 두 판 합의가 0.51→0.78. MP3D판의 >5 m 포화 띠는 9월 corner처럼 hp200으로 사라짐.
- **BatVision이 "좋아 보이는" 건 매끈함 때문**: 리그를 45° 돌렸을 때 Replica판 레이아웃이 전혀 재현되지 않는다(r≈0.02, OAA는
  0.5–0.75). Rep판은 전면 0.6 m 평탄 텍스처, MP3D판은 반대편 포화 덩어리로, TTA 평균하면 구조가 거의 사라진다.
  Rep↔MP3D 합의도 TTA 없이는 음수(−0.5). 회전 자기일관성을 "모델이 장면을 읽는가"의 지표로 쓰면 OAA > BatVision ≫ EchoDiff.
- 레이아웃(OAA hp+TTA 기준): 인접 벽 2면 0.3–0.6 m + 반대 반구 3–5 m, med 0.65 m(Rep) / 1.06 m(MP3D). 절대 스케일 차이는
  ±0.5 m 계통 편향 범위(README 상단 TDR 절) 안.

### 파노라마 좌우 끝단(0°/360° 이음새) 불연속 진단 (2026-10-26)
논문 체크포인트의 예측은 방위각 0°와 360° 열이 이어지지 않는다(이음새 점프 / 인접 열 평균 점프 = 3–17배, GT는 ≈1).
원인은 **디코더 conv의 zero padding**: `model/oaa.py`의 ray-lift·fine-skip은 주기적(torch.roll)이지만, 디코더
(ConvTranspose2d + ResBlk 3×3 + head)는 방위축을 0으로 채워서 양 끝 ~16열이 편향된다. 10월에 추가된 `erp_circular`
스위치(원형 패딩, 파라미터·키 동일)가 이를 고치지만 논문 체크포인트는 그 이전 학습이라 `args`에 없음(=False).
같은 가중치에 추론 시 `--erp-circular`만 켜면:
| | 이음새 비율 (실측 3dio hp) | 이음새 비율 (sim test, n=24) | sim MAE |
|---|---|---|---|
| Replica oaa_r8_fin: zero-pad → circular | 5.8 → 1.2 | 3.16 → 0.74 | 0.1731 → 0.1727 m |
| MP3D oaa_r8_fin: zero-pad → circular | 2.5 → 1.1 | 5.64 → 0.96 | 0.6640 → 0.6633 m |
내부(32–480열)는 r=1.000·평균 차 0.01 m로 동일, 양 끝 16열만 0.05 m 수준 변화. 즉 **모델이 고장 난 것이 아니라 학습 시
없던 경계 처리의 문제**이며, 추론에서 circular로 바꿔도 정확도 손실 없음(sim MAE 동일). 실측 그림용으로는
`--erp-circular` 권장(`results/paper/corner_new/3dio/pred_*_oaa_hp_circ.*`).
`--erp-circular`로 OAA 10런(전처리 3 + TTA 2 × 두 판)을 다시 돌린 그리드: `results/paper/corner_new/3dio/grid_circ.png`
(`paper_grid.py corner_new/3dio --cols none,hp,tdr,none_tta,hp_tta --oaa-suffix circ`). 이음새 비율은 전 열에서 ≈1
(현행 9.0/16.1 → 1.2/0.9, hp 5.8/2.5 → 1.2/1.1, tdr 13.2/11.6 → 1.6/0.9), Rep↔MP3D 합의는 zero-pad와 동일
(현행 0.45 / hp 0.51 / tdr −0.03 / 현행+TTA 0.65 / hp+TTA 0.76). 회전 TTA만으로도 이음새가 거의 평균되어 사라지므로
(hp+TTA 1.4/1.0), 둘을 같이 쓰면 끝단 처리는 더 이상 문제가 아니다.

### corner_new — hp200 + 회전 TTA summary (results/corner_new/<rig>/hp_tta/summary.png, 2026-10-26)
OAA = `--highpass 200 --tta-rot --erp-circular`, BatVision = `--highpass 200 --tta-rot`, EchoDiffusion = hp200만(`extra/_wav48_hp.npy`,
회전 TTA 미지원). 현행 summary(`results/corner_new/<rig>/summary.png`)는 그대로 둠.
| rig | oaa/rep med | oaa/mp3d med | **oaa Rep↔MP3D r** | bat/rep r | bat/mp3d r | eco/rep r | eco/mp3d r | 회전 자기일관성 (oaa rep/mp3d, bat rep/mp3d) |
|---|---|---|---|---|---|---|---|---|
| 3dio | 0.64 m | 1.06 m | **0.77** | −0.75 | −0.65 | −0.24 | −0.15 | 0.63/0.52, 0.02/0.13 |
| 3dio_sm | 1.01 m | 5.85 m | −0.71 | −0.30 | 0.25 | −0.39 | −0.18 | 0.08/0.04, 0.04/−0.12 |
| 3dio_sm_reclip | 0.71 m | 1.22 m | 0.76 | 0.59 | 0.07 | 0.49 | 0.03 | 0.13/0.31, 0.37/– |
- **3dio**: OAA 두 판이 같은 레이아웃(한쪽 반구 0.2–0.5 m 인접 벽, 반대쪽 1–1.5 m)으로 수렴(r 0.45→0.77). 반면 BatVision은
  회전 자기일관성이 ~0이라 TTA 평균이 레이아웃을 지워 버리고(Rep판 전면 평탄, MP3D판 4–6 m 띠), OAA와는 음의 상관.
  → 이 세팅에서 BatVision/EchoDiff는 비교 기준으로 쓰지 말 것.
- **3dio_sm(_reclip)**: 회전 자기일관성 0.04–0.3으로 OAA조차 리그 회전을 못 따라감 = 입력 무신호 확인. reclip의 r 0.76은 TTA 평균이
  만든 평탄 지도끼리의 우연한 일치(med 0.71/1.22 m, 구조 없음)로 해석.
