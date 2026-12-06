# Tendency core 세계 + : 1.5° 32년으로 학습한 우리 세계와 그 Kalman graph (GPU)

[docs/results_worlds_cpu.md](results_worlds_cpu.md)의 세계들(5.625°, 4년, CPU)을 기존 연구의 1.5° 32년 자료로 GPU에서 다시
학습하고, Kalman graph로 잇는 판입니다. [Kalman graph +](kalman_plus_1p5_32y.md)가 기존 연구가 학습한 세계(KAI, core +)를
고정해서 잇는다면, 이 판은 우리 tendency core 세계 자체를 키워서 잇습니다. 두 판은 같은 스크립트(`scripts/kalman_plus.py`),
같은 계약(2016년에 맞춤, 2017년 IC 119개로 시험), 같은 정규화를 쓰므로 두 연구의 세계를 섞을 수도 있습니다.

## 1. 세계

| 세계 | 학습 (`scripts/train.py`) | 5.625° 4년의 nRMSE (1 / 3 / 5 / 7 / 10일) |
| --- | --- | --- |
| T | `--net conv`: tendency core의 residual CNN + 물리항 96개, rollout 1 → 4일 | 0.210 / 0.355 / 0.443 / 0.501 / 0.551 |
| T1 | T와 같고 seed 1 | 0.210 / 0.354 / 0.441 / 0.502 / 0.558 |
| N | 물리항 없이 (`--no-gterms`) | 0.225 / 0.363 / 0.451 / 0.510 / 0.563 |
| K8 | rollout 1 → 8일 (`--curriculum 1 2 4 8`) | 0.223 / 0.367 / 0.438 / 0.480 / 0.515 |
| G | graph core (`--net graph --width 8 --batch 2`) | 0.302 / 0.460 / 0.503 / 0.524 / 0.545 |
| clim | 기후값 세계 (학습 기간 일 기후값, 31일 평활) | |

5.625°에서 다섯 세계 + 기후값 세계의 혼합은 0.206 / 0.336 / 0.406 / 0.444 / 0.469였습니다.

공통 설정: 학습 1980~2011년(32년, 기존 연구의 KAI와 같은 연도), 검증 2016년, 24,000 iteration(아래 2절), batch 8, 하루 4
substep, 날 단위 gradient checkpoint(`--ckpt-day`), 기존 연구 32년 run의 통계. G는 5.625°의 처방(폭 8, batch 2, 1500
iteration)을 같은 비율로 늘려 12,000 iteration이고, 층 단위 checkpoint를 더합니다(5절).

## 2. 1.5°에서 바꾼 것

5.625° 코드는 세 가지를 전제했습니다: 극이 없는 격자, 메모리에 모두 올라가는 연도, 하루 한 번의 Heun 단계. 각각을 바꿨고,
5.625°의 결과는 그대로입니다(단위 테스트로 확인).

- **자료 연결** (`scripts/link_pgcfm_data.py`). 기존 연구의 `data/era5_1p5_daily/kaiday/<연도>.npy`((일, 67, 121, 240),
  우리와 같은 채널 배치)를 `data/era5_1p5_daily/<연도>.npy`로 symlink합니다(복사 없음, 연도당 2.9 GB). `constants.npz`는
  `era5_data/constants/constants_1.5deg.nc`에서 만듭니다. 기존 연구의 orography는 m 단위라 g를 곱해 지오퍼텐셜로 바꿉니다
  (상태의 orog 채널과 물리항이 쓰는 단위).
- **디스크의 연도** (`gtc/data.py`). 32년은 93 GB라 메모리에 올리지 않습니다. 1 GB가 넘는 연도는 memmap으로 두고 읽을 때
  정규화합니다(`ZYear`). batch는 표본마다 연속한 K + 1일만 읽습니다(K8의 8일 rollout이면 표본당 9일, 70 MB).
- **통계** (`--stats-from`). 기존 연구 32년 run의 `stats.npz`(평균, 표준편차, 하루 증분, 일 기후값)를 씁니다. 93 GB를 다시
  읽지 않고, 두 연구의 세계가 같은 정규화를 가집니다. 직접 계산할 때는 slab의 합으로 계산하며(`stats_stream`), 메모리에서
  계산한 값과 같습니다(시험). 세계 폴더의 `stats.npz`는 기후값(2.9 GB) 대신 그 파일의 경로만 가집니다.
- **극이 있는 격자의 물리항** (`gtc/operator.py`). 원시방정식의 잔차는 극 행(cos 위도 = 0)에서 정의되지 않습니다. 극 행을
  뺀 격자에서 계산하고 극 행에는 0을 두며, 물리항의 크기(scale)는 위도 85° 안쪽에서 맞춥니다. 극 행의 이웃 행을 빼면 극 없는
  격자에서 계산한 값과 같습니다(시험).
- **하루 여러 Heun 단계** (`--substeps`, `gtc/model.py`). 1.5° 격자 칸은 5.625°의 1/3.75입니다. 하루 한 단계면 한 단계에
  바람이 건너는 칸 수가 3.75배가 됩니다. 하루 4단계(6시간)면 5.625°의 한 단계와 비슷하고, 기존 연구의 core +도 4단계입니다.
  각 단계에서 물리항 G(x)를 다시 계산합니다. `substeps 1`은 이전의 하루 한 단계와 같고, 단계를 늘리면 하루의 ODE 해로
  수렴합니다(Heun의 2차 정확도, 시험).
- **반복 수.** 기존 연구의 시간 확장처럼 iteration을 연도 수 / 4배로 늘립니다: 3000 → 24,000(`ITERS`를 주면 그대로).
  물리항 scale을 맞추는 상태는 연도당 4개(최대 128개)입니다.
- **V 단계.** Kalman graph +에서 바꾼 격자 칸 면적 가중치를 그대로 씁니다(121행에서 T40 / T20 / T10).

## 3. Kalman graph

`scripts/kalman_plus.py --worlds 이름=경로/core.pt`로 우리 세계를 넣습니다. 우리 세계는 자기 `stats.npz`로 정규화된 상태를
다루고, 기존 연구 세계의 정규화와 다르면 그 사이를 변환합니다(`--stats-from`을 쓰면 변환은 항등입니다). 나머지는 Kalman
graph +와 같습니다: 혼합은 2016년의 오차 공분산으로 선행 × V 단계 × 채널별 BLUE, cover는 고정된 세계를 지나는 2~5일
rollout의 오차와 오차 우도로 필터만 학습합니다(2012~2015년, 세계들이 보지 않은 연도).

| | 이름 | 무엇을 보나 |
| --- | --- | --- |
| 혼합 | `T+T1+N+K8`, `T+T1+N+K8+clim` | 같은 종류 세계 넷: 5.625°의 순서(물리항, seed, 긴 rollout)가 1.5° 32년에서도 그대로인지 |
| 혼합 | `T+T1+N+K8+G`, `T+T1+N+K8+G+clim` | 종류가 다른 세계(graph core)가 정보를 더하는지 |
| cover | `T+T1+N+K8`, `T+T1+N+K8+G` | 매일 message를 주고받는 세계들이 혼합보다 정보 항에서 나은지 |
| 혼합 | `kai_ro+T+T1+N+K8+clim` | 우리 세계가 기존 연구의 미세조정 KAI에 없는 정보를 가졌는지 |
| 혼합 | `kai_ro+core_plus_u64+core_plus_u64_s1+T+T1+N+K8+clim` | 두 연구의 세계 모두 |
| cover | `kai_ro+T+T1+N+K8` | 미세조정 KAI와 우리 세계의 cover |

표의 마지막 셋은 기존 연구의 32년 run 폴더에 `kai_ro.pt`(와 두 core)가 있을 때만 들어갑니다(`MIX=1`, 기본). 마지막 단계에서
`compare_scores.py`가 T에 대한 각 arm의 이득을 정보 항과 진폭 비용으로 나누고, `compare_plus.py`가 기존 연구의 ++ blend와
IC별로 짝지어 650칸(65채널 × 10일) 중 좋아진 칸과 나빠진 칸을 셉니다.

## 4. 실행

GPU 기계에서, 기존 연구의 checkout(32년 run과 `data/era5_1p5_daily`가 있는 곳)을 가리킵니다.

```bash
PGCFM=/path/to/physical_guide_flowmatching bash scripts/run_tc_plus.sh
# 결과: runs/tc_plus_1p5_32y/{T,T1,N,K8,G}/core.pt, <단계>.log, 그리고 세계 묶음마다 한 폴더
#       kalman_T-T1-N-K8-G/{score.json, score_raw.npz, weights.npz, cover_*.pt, compare.log (T에 대한 이득의 분해),
#       compare_study.log (기존 연구의 ++ blend와의 짝 비교)}
WORLDS="T T1 N K8" bash scripts/run_tc_plus.sh   # graph core 없이 (가장 느린 세계)
TRAIN=0 bash scripts/run_tc_plus.sh              # 세계는 학습됨: Kalman graph와 비교만
KALMAN=0 bash scripts/run_tc_plus.sh             # 세계만 학습
DRYRUN=1 bash scripts/run_tc_plus.sh             # 명령만 출력
```

각 단계는 결과 파일이 있으면 건너뛰고, 끊긴 학습은 `last.pt`에서 이어집니다(`--resume`). 그래서 같은 명령을 다시 실행하면
남은 일만 합니다. 기존 연구의 checkout이 다른 곳에 있으면 `PGCFM`, 자료만 다른 곳에 있으면 `SRC`를 줍니다.

## 5. 시간과 메모리 (추정)

CPU에서 1.5° 격자로 잰 값과 그로부터의 추정입니다(`--substeps 4`: 하루 = Heun 호출 8번 + 물리항 4번, 표본 하나).

| | 망 호출 하나 (순전파 + 역전파) | 하루 (표본 하나) | 하루를 다시 계산할 때 쥐는 활성값 |
| --- | --- | --- | --- |
| T, T1, K8 (conv, 230 k) | 40 GFLOP, CPU 1.3초 | 320 GFLOP, CPU 11초 | 1.9 GB |
| N (물리항 없음) | 같음 | 같음 (물리항 계산 없음) | 1.9 GB |
| G (graph core, 폭 4) | 82 GFLOP, CPU 37초 | 660 GFLOP, CPU 5분 | 40 GB, `--ckpt`면 약 4 GB (추정) |

- **메모리.** `--ckpt-day`는 날 경계의 상태만 두고 역전파 때 하루를 다시 계산하므로, 최대 메모리는 batch × 하루의 활성값입니다.
  T 계열은 batch 8에서 약 15 GB이고, 24 GB GPU에 들어갑니다. graph core는 162개 node × 격자점마다 은닉값을 두므로 1.5°에서
  하루가 폭 4에서도 표본당 40 GB였습니다(CPU 축소 시험에서 15 GB 컨테이너가 메모리 부족으로 멈춤). 그래서 G는 층 단위
  checkpoint(`--ckpt`)를 함께 씁니다: 하루를 다시 계산할 때도 각 층의 입력만 두고 층을 한 번 더 계산합니다(같은 gradient,
  시험). 폭 8, batch 2에서 약 15 GB로 추정합니다(폭 4의 측정에서 폭에 비례해 계산).
- **시간 (추정, 실측 아님).** A100급 GPU에서 conv의 실효 20~40 TFLOP/s와 물리항(float64) 계산을 가정하면 T 한 iteration
  (batch 8, 평균 2.5일, 재계산 포함 약 8.5 TFLOP)이 약 0.4~0.8초입니다. 세계마다 24,000 iteration이면 T와 T1이 각 약
  3~5시간, N이 약 2~3시간, K8(평균 3.75일)이 약 4~8시간입니다. G는 CPU에서 같은 하루에 T의 약 29배였고 GPU에서는 그보다
  덜 벌어질 것이지만, batch 2와 12,000 iteration으로 표본-날 수가 T의 1/8이라 약 5~20시간으로 봅니다(가장 불확실한 값).
  Kalman graph는 [Kalman graph +](kalman_plus_1p5_32y.md)의 추정(세계 넷에 1~2시간)에서 세계 수에 비례해 약 2~4시간입니다.
  모두 합해 하루에서 이틀입니다. 처음 몇 iteration의 로그(`sec`)로 실제 속도를 보고, 너무 길면 `WORLDS="T T1 N K8"`로 먼저
  돌리고 G는 나중에 더합니다(같은 명령을 다시 실행하면 G만 학습하고 Kalman graph는 새 폴더에 만듭니다).
- **자료 읽기.** 연도가 디스크에 있으므로 iteration마다 표본 8개 × 평균 3.5일 × 7.8 MB, 약 220 MB를 읽습니다. 32년(93 GB)이
  page cache에 다 들어가지 않으면 NVMe 같은 빠른 로컬 디스크에 두어야 GPU가 기다리지 않습니다.

## 6. CPU 축소 시험

이 컨테이너에는 GPU와 32년 자료가 없어 실제 실행은 하지 않았습니다. 대신 기존 연구의 SMOKE 폴더(1.5° 격자, 연도마다
24일, 작은 KAI와 u64 core 둘; 만드는 법은 [Kalman graph +](kalman_plus_1p5_32y.md) 6절)로 같은 명령이 끝까지 도는지
확인했습니다.

```bash
SMOKE=1 DEVICE=cpu PGCFM=../physical_guide_flowmatching bash scripts/run_tc_plus.sh
```

SMOKE 설정은 세계마다 2 iteration(2015년 하나로 학습), G는 폭 2와 처리층 1, Kalman graph는 선행 4일과 cover 2 iteration
(1~2일 rollout)입니다. 결과(2026-12-06, CPU 4코어):

- 자료 연결, 세계 다섯의 학습(T, T1, N, K8 각 1~3분, G 2분), Kalman graph(혼합 6가지, cover 3가지, 11분), 이득의 분해, 기존
  연구 점수와의 짝 비교(260칸)가 모두 끝까지 돌았습니다.
- cover 학습에서 gain이 0.500에서 0.504로 움직였습니다: gradient가 고정된 우리 세계(G 포함, 하루 checkpoint 안에 층
  checkpoint)를 지나 필터에 닿습니다.
- 처음 시도에서 G(폭 4, batch 1)가 15 GB 컨테이너의 메모리를 넘어 멈췄고(5절), 층 단위 checkpoint를 더한 뒤 통과했습니다.
  Kalman graph도 처음에는 우리 세계의 경로를 기존 연구의 checkout으로 옮긴 뒤 풀어서 실패했고, 옮기기 전에 풀도록 고쳤습니다.
- 세계들은 2 iteration만 학습해 지속성과 거의 같습니다(T 0.411 / 0.555 / 0.592 / 0.618, 지속성 0.412 / 0.557 / 0.594 /
  0.621, 1~4일). 점수 자체에는 뜻이 없고, 기후값 세계를 넣은 혼합의 이득(4일 +16.8 %)이 거의 모두 진폭 비용(+15.9 %)으로
  나오는 것은 약한 세계에서 예상되는 모습입니다.

## 7. 남은 일

- GPU에서 기본 설정으로 실행하고, 결과를 이 문서에 추가 (세계별, 혼합, cover, 기존 연구의 ++ blend와의 650칸 비교)
- 5.625°의 결론(정보는 종류가 다른 세계에서 옴, 기후값 세계의 이득은 진폭 비용)이 1.5° 32년에서도 서는지 확인
