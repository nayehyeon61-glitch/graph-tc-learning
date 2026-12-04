# graph-tc-learning

Tendency core를 graph로 만드는 연구 코드입니다. 두 층으로 되어 있습니다.

1. **graph tendency core**: tendency core 안의 물리항 96개와 상태 채널 66개를 node로 두고, node feature matrix와 edge를
   학습합니다("기후 core graph"). 기존 tendency core처럼 하루 경향 dx/dt를 내고, 고정된 solver(Heun, 1 step = 1일)가
   적분합니다.
2. **core들의 cover**: 이런 core K개가 각자 가능 세계 하나를 내고, 예측 세계는 그 cover에서 학습된 가중치로 조립합니다.
   core들과 core 사이의 graph를 동시에 학습합니다 (double core의 일반화).

기존 core: [physical_guide_flowmatching `claude/project-thread-yifll4`](https://github.com/nayehyeon61-glitch/physical_guide_flowmatching/tree/claude/project-thread-yifll4)
(`pgcfm/dyncore.py` DynCore, `pgcfm/kai_tend.py`, `docs/kai_tendency.md`). 이 저장소는 그 core의 물리 연산자와
실험 계약(자료, 분할, 지표)을 그대로 가져오고, 망만 GNN으로 바꿉니다.

## Core 하나의 구조

| 부분 | 내용 |
| --- | --- |
| node (162개) | 상태 node 66개(z, q, t, u, v × 12층, t2m, sp, tisr, tcwv, msl, skt) + **물리항 node 96개** (u_adv, u_frc, v_adv, v_frc, T_h, T_v, q_h, q_v × 12층). 물리항은 기존 core의 G(x) (`--core-gsplit`의 96항)와 같은 연산자입니다 |
| node 입력 | 격자점마다 node 자기 값(상태 값 또는 물리항 값, 정규화) + 공통 문맥(지형, 해륙, 위도, 계절) |
| feature matrix | 학습되는 embedding E (162 × 32). node 정체성(입력에 더함, 층마다 FiLM)과 edge를 모두 E가 정합니다 |
| edge (core graph) | A_ij = softmax_j(⟨W_q e_i, W_k e_j⟩/√d + β·P_ij), node마다 상위 k개(기본 12) source. P는 물리 prior(아래), β도 학습 |
| 처리층 | (1) core graph 메시지 전달: PyTorch Geometric `MessagePassing` (`CoreGraphConv`, 희소 행렬곱으로 모든 격자점을 한 번에) (2) 구면 공간 혼합: node마다 5×5 depthwise conv(경도 주기, 위도 반사, node 간 가중치 공유) + MLP |
| 출력 | 상태 node의 head → 하루 경향 × 채널별 하루 증분 표준편차. head는 0에서 시작(지속성) |
| solver | Heun, 1 step = 1일, tisr는 자료에서 강제, G(x)는 하루에 한 번 |
| 학습 | 기존 core와 같은 방식: rollout 1→4일 curriculum, 위도 가중 MSE(증분 표준편차 단위, 65채널), AdamW 4e-4, cosine, clip 1.0 |

물리 prior P (source → target, 층마다): 물리항 → 그 변수(u_adv, u_frc → u …), 물리항을 계산하는 변수 → 물리항
(u_frc ← v, z; T_v ← t, q, u, v …), 정역학(t, q → z), 이웃 층(같은 변수, 같은 물리항), 지표(t2m↔t1000, sp↔z1000,
msl↔z1000, tcwv↔하층 q, tisr → t2m, skt, t1000). prior는 시작점일 뿐이고 학습이 edge를 바꿉니다.
`--graph prior`는 prior edge만 허용하는 대조, `--no-gterms`는 물리항 node 입력을 0으로 두는 대조입니다.

## Core 여러 개: 가능 세계의 cover (`--cores K`)

double core(따로 학습한 core 둘을 채널별 가중치로 섞고 되먹임)는 이미 "core가 node, 혼합 가중치가 edge"인 graph입니다.
이를 일반화해서 core들과 그 연결을 처음부터 함께 학습합니다 (`gtc/model.py` `CoverTendencyCore`).

- **core 하나 = 가능 세계 하나.** 각 core는 위의 graph tendency core 전체(162 node, 자기 feature matrix, 자기 edge, 자기
  전이 가중치)이고, 자기 상태 x^k(이 core가 보는 세계)를 가지고 갑니다. 물리 구분 하나를 맡는 것이 아니라 대기 전체를
  자기 방식으로 냅니다.
- 하루:

  ```
  w^k   = core_k.step(x^k)              다음 날의 가능 세계 K개
  y_c   = Σ_k S[c,k] · w^k_c            예측 세계 (채널 c; S: 채널 × core)
  x^k_c ← Σ_l C[c,k,l] · w^l_c          core k가 이어 가는 세계 (C: 채널 × core × core)
  ```

- **C가 core 사이의 graph입니다.** C = 단위행렬이면 각 core가 자기 궤적을 굴리고 y에서만 만나고(논문의 blend), C의
  모든 행이 S와 같으면 모두가 예측 세계에서 이어 갑니다(논문의 loop). 둘 다 균등에서 시작하고 학습이 정합니다.
- **동시 학습.** core K개, S, C를 하나의 손실로 학습합니다(S와 C는 자유 매개변수이거나, 아래 Kalman graph에서 나옵니다): 예측 세계의 rollout 오차 + `--world-loss`(기본 0.5) ×
  가능 세계들의 평균 rollout 오차. 뒤의 항은 각 core가 혼자서도 성립하는 세계로 남게 합니다.
- **cover 지표.** 채점은 예측 세계, 각 core의 세계(`이름/core<k>`), 그리고 `cover`(실제 값이 K개 세계의 범위 안에 있는
  점의 면적 가중 비율, 선행별)를 냅니다.

## Noise의 Kalman graph (`--cores K --kalman`)

core 사이의 연결과 message passing을 Kalman filter로 정합니다 (`gtc/kalman.py`, 표기는 Asch, Bocquet, Nodet,
*Data Assimilation* 3.2.5절 BLUE, 3.4절 Kalman filter). 필터의 상태는 채널마다 K개 세계의 오차 벡터이고 공분산은
P(K × K, 하루 증분 분산 단위)입니다. 모든 core가 같은 분석장에서 출발하므로 P₀ = p₀·11ᵀ입니다.

```
예보   P^f = A P^a Aᵀ + Q                A = diag(a_k): core k의 오차 성장, Q = exp(N): core들의 model noise (상관 포함)
BLUE   s ∝ (P^f + rI)⁻¹1, 합 1            (음수 가중치는 0으로) 예측 세계 y = Σ_k s_k w^k, 기대 오차 분산 v = sᵀP^f s
       r = 0.05 × 세계들의 평균 분산      세계들의 오차가 거의 같을 때(학습 초반) 가중치가 근거 없이 쏠리지 않게 하는 ridge
분석   x^k = w^k + g_k (y − w^k)          core k가 받는 message = innovation (예측 세계 − 자기 세계), g_k = gain
       P^a = C P^f Cᵀ,  C = (I − G) + G·1sᵀ      g = 0: blend, g = 1: loop
```

- 초기 시각 뒤에는 관측이 없으므로, 예보 중에 core가 동화할 수 있는 자료는 다른 core의 세계뿐입니다. 그 동화가 core
  사이의 message passing입니다.
- **noise의 동화는 학습에서 일어납니다.** p₀, A, Q는 세계들의 실제 오차에 대한 Gaussian 우도(`innovation_nll`)로 맞추고,
  가중치 s는 그 공분산을 따릅니다. 예측 오차는 core와 gain g를 학습하고, 우도는 noise 모델만 학습합니다(서로 gradient
  없음).
- **Q는 core의 순서와 무관하게 둡니다.** Q = exp(N), N은 대칭 행렬입니다. Cholesky 인자(Q = LLᵀ)는 첫 core를 다르게
  다루어서, 두 세계의 오차가 똑같은 자료에서도 Adam 6 step 만에 가중치가 0.85 / 0.15로 기울었다가 돌아왔습니다(학습
  초반의 "근거 없는 쏠림"의 원인). 대칭 매개변수에서는 같은 자료에서 0.5 / 0.5가 유지됩니다(테스트).
- S와 C가 선행일마다 달라지고(논문의 선행별 blend), 예측 세계의 기대 오차 σ = √v가 함께 나옵니다. 채점은
  `sigma/rmse`(1이면 noise가 보정됨)와 두 세계의 단순 평균(`이름/mean`)을 같이 냅니다.
- 아직 P는 상태와 무관합니다(모든 예보에 같은 일정). 초기 시각 이전 며칠의 innovation으로 Q를 그날의 흐름에 맞추는
  적응형(교재 3.5.2절), 층마다 hidden 수준의 core 간 message, 물리 graph edge로 국소화한 채널 간 gain은 다음 단계입니다.

## 세계들의 V: 해상도 단계별 cover와 저해상 세계의 noise (`--vnet L --noise ν`)

cover를 Graph V-Net(Li 외, IEEE TMI 2023: node 축소 → 단계마다 graph → node 확장 + skip, 단계마다 감독)의 모양으로
해상도 위에 세웁니다 (`gtc/vnet.py`). node는 가능 세계의 자유도이고, 각 단계의 graph는 core 사이의 graph입니다.

| Graph V-Net | 여기 |
| --- | --- |
| node 축소 | 세계를 낮은 해상도로: 구면조화 전파수 T 이하만 남기고 T를 절반씩 줄임. 64×32 격자(2048 node, 약 T21) → T10(121) → T5(36) → T2(9) |
| node 확장 | 절단된 세계를 다시 격자 위의 매끈한 장으로 |
| 단계 | 단계 j = (해상도 j의 세계) − (해상도 j+1의 세계), 맨 아래는 저해상 세계 자체. 모두 더하면 원래 세계 |
| 단계의 graph | 그 단계의 cover: 채널마다 자기 S와 C (Kalman graph면 그 해상도의 오차에 맞춘 자기 필터 = 단계별 감독) |
| skip | 한 단계에서 다른 core에게 받지 않은 부분은 자기 세부로 남음 |
| 하단 | 저해상 세계. noise를 여기서 섞음 |

- **noise를 섞는 것과 ridge는 같은 것의 두 얼굴입니다.** 각 세계에 서로 독립인 분산 r의 noise를 더하면 오차 공분산은
  P + rI가 되고, BLUE의 ridge (P + rI)⁻¹1은 바로 그 noise가 있다고 가정만 한 것입니다. `--noise ν`는 그것을 실제로
  합니다: 분석 뒤 core가 이어 가는 세계에 분산 r = ν × (그 단계 세계들의 평균 오차 분산)의 noise를 더하고, 필터에는
  P^a ← P^a + rI로 정확히 들어갑니다. 세계들이 실제로 퍼지고, core는 퍼진 세계에서 이어 가는 법을 배웁니다(학습 때만;
  예보와 채점은 noise 없이).
- **섞는 noise는 격자점 noise가 아니라 무작위 저해상 세계입니다.** V 하단(T5)의 모든 구면조화 성분에 같은 분산을 준
  장이고, 확장을 거쳐 큰 규모의 매끈한 섭동이 됩니다. 격자점마다 독립인 noise는 거의 전부 세부 단계에 떨어져(테스트)
  물리항의 미분을 흔들 뿐입니다. `--vnet 0 --noise ν`가 그 단순 혼합 대조입니다.
- **왜 2×2 평균이 아니라 구면조화 절단인가.** 절단은 학습과 채점에 쓰는 면적 가중 제곱평균에서 직교 사영이라, 단계별
  오차 분산의 합이 세계의 오차 분산과 정확히 같습니다(단계마다 필터 하나가 정확한 장부). 결과가 매끈해서 미분을 쓰는
  물리항에도 안전합니다. 2×2 평균을 쌍선형으로 확장하면 단계들이 겹치고(분산 합이 66%), 블록에 복사하면 블록 경계에
  계단이 남습니다.
- 모든 단계의 S와 C가 같으면 격자 위의 cover와 같은 계산입니다(테스트).

## 자료와 평가 (기존 core와 같은 계약)

- ERA5 5.625° (WeatherBench2 64×32, 극 없음), 00/06/12/18 UTC 일평균, 67채널, skt := t2m, tisr 계산값
- 학습 2012~2015 (4년), 검증 2016, 시험 2017 (IC 3일 간격 119개, 선행 1~10일)
- nRMSE = 65채널 평균 RMSE/std, ACC는 학습 기간 일 기후값(31일 평활) 기준

## 실행

```bash
pip install -r requirements.txt
python -m pytest                                   # 단위 테스트 (합성 자료)
python scripts/download_era5.py --out data/era5_5p625   # 2012~2017, 약 2분, 1.2 GB
bash scripts/run_4y.sh                             # GPU: 단일 core, V cover + 저해상 noise, Kalman cover, 자유 cover(core 2개), 대조 2개, 채점, graph 내보내기
# CPU (작은 설정)
DEVICE=cpu WIDTH=8 BATCH=2 ITERS=1500 EXTRA="--compile --ckpt" ARMS=gtc bash scripts/run_4y.sh
```

개별 단계: `scripts/train.py`, `scripts/evaluate.py --stats runs/gtc/stats.npz --cores gtc=runs/gtc/core.pt`,
`scripts/export_graph.py runs/gtc/core.pt` (edge 목록, 그룹별 가중치, 그림).

## 결과

[docs/results_4y_cpu.md](docs/results_4y_cpu.md)

## 파일

| 경로 | 내용 |
| --- | --- |
| `gtc/graph.py` | node 목록, 물리 prior, 학습되는 feature matrix와 adjacency (`CoreGraph`) |
| `gtc/model.py` | `CoreGraphConv` (PyG), 처리층, `GraphTendencyNet`, solver를 포함한 `GraphTendencyCore`, core K개의 cover `CoverTendencyCore` |
| `gtc/kalman.py` | noise의 Kalman graph: 세계들의 오차 공분산 일정, BLUE 가중치, gain, 섞는 noise의 분산, 오차 우도 |
| `gtc/vnet.py` | 세계들의 V: 구면조화 절단으로 나눈 해상도 단계, 무작위 저해상 세계(noise) |
| `gtc/operator.py` | 물리항 G(x) 96개 (정규화, ±5 clamp, 지하 0) |
| `gtc/physics/`, `gtc/contract.py` | physical_guide_flowmatching `8e97844`의 `pgcfm/physics/{grid,primitive}.py`, `pgcfm/contract.py` 복사본 (수정 없음) |
| `gtc/data.py` | WeatherBench2 내려받기, 일평균, 통계(평균, 표준편차, 증분, 기후값) |
| `gtc/experiment.py` | 학습과 채점이 공유하는 준비 |
| `scripts/` | 내려받기, 학습, 채점, graph 내보내기, 전체 실행 |
| `tests/` | 메시지 전달(희소 경로 = edge 경로), graph, 물리항 합 = 원시방정식 경향, 지속성 시작, 학습, cover(예측 세계 = S 가중합, C = 단위행렬이면 blend, 균등이면 loop, 모든 부분에 gradient), Kalman graph(BLUE, 우도의 최솟값 = 오차 공분산, 누가 무엇으로 학습되는가, 같은 오차의 세계는 같은 가중치), 세계들의 V(단계의 합 = 세계, 직교, 같은 S와 C면 격자 cover, noise는 하단 단계에만 있고 필터가 그 분산을 셈) |
