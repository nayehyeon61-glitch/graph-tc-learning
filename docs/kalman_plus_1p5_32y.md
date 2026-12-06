# Kalman graph + : 1.5° 32년 세계를 Kalman graph로 잇기 (GPU)

4년 5.625° 실험의 Kalman graph(`docs/results_worlds_cpu.md`)를 기존 연구의 1.5° 32년 모델들로 넓힌 판입니다. 세계를
새로 학습하지 않고, 기존 연구가 GPU에서 학습한 모델들을 고정된 가능 세계로 두고 그 사이의 graph만 맞춥니다.

## 1. 세계와 계약

| 세계 | 내용 (기존 연구 `runs/kaiplus_1p5_daily_32y`) | 파라미터 |
| --- | --- | --- |
| `kai` | KAI-alpha, 1980~2011 학습 | 7.57 M |
| `kai_ro` | 같은 KAI를 2~3일 rollout으로 미세조정 | 7.57 M |
| `core_plus_u64` | 다중 해상도 tendency core: 물리항 G(x), GRU 기억(8일), MZ loss, 하루 4 substep | 2.88 M |
| `core_plus_u64_s1` | 같은 core, seed 1 | 2.88 M |
| `clim` | 기후값 세계 (학습 기간 일 기후값, 31일 평활) | 0 |

계약은 기존 연구 그대로입니다: 1.5° 일평균(121×240, 극 포함), 67채널, 혼합의 맞춤은 2016년, 시험은 2017년 IC 119개(3일
간격), 선행 1~10일, 65채널 nRMSE(가중치 cos 위도). 같은 IC에서 채점하므로 기존 연구의 점수(`score_pp.json`)와 IC별로 짝지어
비교할 수 있습니다. 거기에 정보 항과 진폭 비용으로 나눈 이득(`gtc/scores.py`)을 더합니다.

## 2. V 단계: 극이 있는 격자

V 단계는 구면조화 절단입니다(`gtc/vnet.py`). 위도별 투영은 면적 가중치로 직교해야 하는데, 5.625° 격자(극 없음)에서 쓰던
cos 위도는 1.5° 격자의 극 행에서 0이 되어 나눗셈이 무너집니다. 그래서 격자 칸의 면적, 즉 sin(위 경계) − sin(아래 경계)를
씁니다. 극 행에서도 작은 양수이고, 극이 없는 5.625° 격자에서는 cos 위도에 비례하므로 이전 실험의 V는 바뀌지 않습니다(시험으로
확인). 121행에서 단계는 다음과 같습니다(`--vnet 3`).

| 단계 | 전체 파수 | 대략의 규모 |
| --- | --- | --- |
| 0 | 41 이상 | 1,000 km 미만 |
| 1 | 21~40 | 1,000~2,000 km |
| 2 | 11~20 | 2,000~4,000 km |
| 3 (하단) | 10 이하 | 4,000 km 이상 |

## 3. 두 가지 잇기

**혼합 (`--blends`, C = 단위행렬).** 세계마다 자기 예측을 따로 굴립니다. 2016년에서 세계들의 오차 공분산을 선행 × V 단계 ×
채널별로 재고, Kalman graph의 BLUE(ridge 0.05, 음수 가중치 0)로 섞습니다. 기존 연구의 혼합은 선행 × 채널별로 KAI 하나에
다른 둘을 더하는 최소제곱 가중치였습니다. 여기서는 규모마다 가중치가 다르고, 기후값 세계를 하나의 세계로 넣을 수 있습니다.

기본 혼합 네 가지:

| 이름 | 세계 | 비교 대상 |
| --- | --- | --- |
| `blend:kai+core_plus_u64+core_plus_u64_s1` | KAI + core 둘 | 기존 혼합 (원본 KAI + core 둘): 0.094 / 0.184 / 0.280 / 0.449 |
| `blend:kai_ro+core_plus_u64+core_plus_u64_s1` | 미세조정 KAI + core 둘 | 기존 ++ blend: 0.096 / 0.183 / 0.277 / 0.448 |
| `blend:kai+kai_ro+core_plus_u64+core_plus_u64_s1` | 네 세계 | |
| `blend:kai+kai_ro+core_plus_u64+core_plus_u64_s1+clim` | 네 세계 + 기후값 | 기존 미세조정 KAI의 기후값 감쇠 |

(nRMSE 1 / 3 / 5 / 10일, 기존 연구 문서 3절)

**cover (`--covers`).** 세계들이 매일 Kalman graph로 message를 주고받습니다. 세계 k는 x^k = w^k + g_k(y − w^k)에서 다음 날을
시작하고(y는 그날의 BLUE), 필터는 세계들의 오차 공분산을 예보에 따라 운반합니다. V 단계 × 채널마다 필터가 하나씩
있습니다(네 세계면 4 × 67 × 25 = 6,700개의 수). 학습은 4년 실험의 고정 core cover(`train.py --init-cores --freeze-cores`)와
같습니다.

- 손실: 2~5일 rollout에서 예측 세계의 오차 + 0.5 × 세계들의 오차 + 세계들의 오차 우도. 앞의 둘의 gradient는 고정된 세계를
  지나 gain g로 가고, 우도는 noise 모델(p0, 성장 a, 잡음 N)을 맞춥니다. 가중치 s에는 gradient가 없습니다.
- 학습 연도: 2012~2015년. 세계들이 학습한 1980~2011년 뒤이고, 맞춤(2016)과 시험(2017) 앞입니다. 세계들이 본 연도에서는
  KAI의 오차가 작게 나와(기존 연구의 gap 진단: KAI +9 %, core +1.6 %) 가중치가 KAI 쪽으로 기웁니다. 자료에 없는 연도는
  빠지고, 하나도 없으면 2016년에서 학습합니다.
- 하루의 오차로만 gain을 맞추지 않는 이유: 예측 세계가 BLUE이면 P s = v · 1(v는 y의 오차 분산)이라 혁신(y − w^k)이
  y의 오차와 상관이 없고, 분석 직후 각 세계의 오차는 g = 1에서 가장 작습니다. 그러면 모든 세계가 매일 y에서 다시
  출발하고(기존 연구의 loop), 기존 연구에서 loop는 10일에 혼합보다 나빴습니다(0.508 대 0.448). 세계가 서로 달라야 정보가
  남으므로 여러 날의 오차로 gain을 맞춥니다.

기본 cover 두 가지: `kai_ro+core_plus_u64+core_plus_u64_s1`(기존 ++ loop의 세계들), `kai+kai_ro+core_plus_u64+core_plus_u64_s1`.
cover는 두 출력을 냅니다: 예측 세계(BLUE, RMSE의 출력)와 가능 세계들(강한 장, `cover:<이름>/<세계>`).

## 4. 실행

GPU 기계에서 기존 연구의 checkout(32년 세계와 `data/era5_1p5_daily`가 있는 곳)을 가리킵니다.

```bash
PGCFM=/path/to/physical_guide_flowmatching bash scripts/run_kalman_plus.sh
# 결과: runs/kalman_plus_1p5_32y/{score.json, score_raw.npz, weights.npz, cover_*.pt, cover_log.json, *.log}
COVERS= bash scripts/run_kalman_plus.sh           # 혼합만
CURRICULUM="2 3 4" bash scripts/run_kalman_plus.sh  # GPU 메모리가 작을 때
DRYRUN=1 bash scripts/run_kalman_plus.sh          # 명령만 출력
```

직접 실행할 때:

```bash
python scripts/kalman_plus.py --pgcfm ../physical_guide_flowmatching --run runs/kaiplus_1p5_daily_32y \
    --out runs/kalman_plus_1p5_32y --device cuda
python scripts/compare_scores.py --stats runs/kalman_plus_1p5_32y/stats.npz \
    kai_ro=runs/kalman_plus_1p5_32y/score.json:kai_ro \
    "blend:kai_ro+core_plus_u64+core_plus_u64_s1=runs/kalman_plus_1p5_32y/score.json:blend:kai_ro+core_plus_u64+core_plus_u64_s1"
python scripts/compare_plus.py runs/kalman_plus_1p5_32y/score.json \
    --study ../physical_guide_flowmatching/runs/kaiplus_1p5_daily_32y/score_pp.json
```

`compare_plus.py`는 기존 연구의 KAI, 미세조정 KAI, core, 혼합, ++ blend, ++ loop 옆에 우리 arm의 nRMSE를 놓고, 기존
++ blend에 대해 IC 짝 bootstrap으로 650칸(65채널 × 10일) 중 좋아진 칸과 나빠진 칸을 셉니다(기존 연구의 방식).
`score_pp_raw.npz`가 없으면 표만 냅니다.

**시간과 메모리 (추정).** 기존 연구의 학습 기록에서 하루 예측 하나의 계산은 KAI와 core 모두 GPU에서 약 0.04초입니다(KAI
미세조정 1,000 it 0.4시간, core 48,000 it 110시간에서 역산). 그러면 자유 예측(2년 × 119 IC × 10일 × 4세계)이 약 10분,
cover 하나의 학습(600 it, 평균 3.5일, 4세계, 역전파와 재계산 포함)이 약 25분, 시험 예측이 약 5분입니다. 기본 설정 전체는
약 1~2시간입니다. 학습 중 활성값은 checkpoint를 써도 KAI가 표본 · 하루당 약 2 GB, core가 약 1.6~3 GB여서, 5일 rollout의
네 세계는 약 40~50 GB를 씁니다. 96 GB GPU에서는 기본값으로, 그보다 작으면 `CURRICULUM="2 3 4"`로 돌립니다. 시간은 기존 연구
기록으로 추정한 값이고 실측이 아닙니다.

## 5. 결과를 읽는 법

1. 세계 하나의 점수(`kai`, `kai_ro`, `core_plus_u64`)가 기존 연구 문서 3절과 같아야 합니다(같은 모델, 같은 IC). 다르면
   자료나 통계가 다른 것입니다.
2. 혼합: 기존 혼합 대비 이득이 V 단계에서 오는지(가중치는 `weights.npz`, 출력의 "mean weight of each world by level").
   기후값 세계를 넣은 혼합의 이득은 주로 진폭 비용이어야 하고, 정보 항의 이득이 종류가 다른 세계에서 왔는지가 핵심입니다
   (4년 실험의 결론: 정보는 종류가 다른 세계에서 옴).
3. cover: 예측 세계가 혼합보다 정보 항에서 나은지, 가능 세계들이 기존 ++ loop보다 강한 장(활동도)을 유지하는지.
   학습된 gain(`cover_log.json`)이 1 아래에 머무는지가 세계들이 서로 다르게 남았는지를 보여 줍니다.

## 6. CPU 축소 시험

이 컨테이너에는 GPU와 32년 세계가 없어 실제 실행은 하지 않았습니다. 대신 기존 연구의 SMOKE 설정(1.5° 격자, 연도마다 24일,
작은 KAI와 작은 u64 core 둘, 몇 iteration)으로 같은 명령이 끝까지 도는지 확인했습니다.

```bash
cd ../physical_guide_flowmatching
SMOKE=1 CORE=0 DEVICE=cpu bash scripts/run_kai_plus.sh
SMOKE=1 PLUS=0 ARCH=u64 SCORE=0 GAP=0 DEVICE=cpu OUT=runs/kaiplus_1p5_smoke DATA=data/era5_1p5_smoke \
    bash scripts/run_kai_plusplus.sh
cd -
SMOKE=1 DEVICE=cpu bash scripts/run_kalman_plus.sh
```

결과(2026-12-06, CPU 4코어): 세계 넷과 기후값 세계를 불러 자유 예측(2016, 2017), 혼합 네 가지, cover 두 가지의 학습
(4 iteration, 1~2일 rollout, gradient가 고정된 세계를 지나 gain에 도달함을 확인)과 채점, 이득 분해, 기존 연구 점수와의
짝 비교가 모두 끝까지 돌았습니다(`kalman_plus.py` 5분). 세계 하나의 nRMSE는 기존 연구의 채점(`score_pp.json`, 같은 SMOKE
폴더)과 소수 셋째 자리까지 같습니다(KAI 0.921 / 0.962 / 0.988 / 1.008, core 0.412 / 0.556 / 0.593 / 0.620, 1~4일). 작은
세계를 몇 iteration만 학습한 것이라 점수 자체에는 뜻이 없습니다.

## 7. 남은 일

- GPU에서 기본 설정으로 실행하고, 결과를 이 문서에 추가 (세계별, 혼합, cover, 기존 ++ blend와의 650칸 비교)
- cover의 학습이 기존 ++ loop보다 나은 gain을 찾으면, 세계를 함께 미세조정하는 단계(`--freeze-cores` 없이)
