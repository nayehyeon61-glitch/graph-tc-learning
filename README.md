# graph-tc-learning

Tendency core를 graph로 만드는 연구 코드입니다. 두 층으로 되어 있습니다.

1. **graph tendency core**: tendency core 안의 물리항 96개와 상태 채널 66개를 node로 두고, node feature matrix와 edge를
   학습합니다("기후 core graph"). 기존 tendency core처럼 하루 경향 dx/dt를 내고, 고정된 solver(Heun, 1 step = 1일)가
   적분합니다.
2. **core들의 cover**: 이런 core K개가 각자 가능 세계 하나를 내고, 예측 세계는 그 cover에서 학습된 가중치로 조립합니다.
   core들과 core 사이의 graph를 동시에 학습합니다 (double core의 일반화).
3. **종류가 다른 세계**: 가능 세계를 굴리는 망은 graph 망일 수도, 기존 tendency core의 망(`--net conv`)일 수도 있습니다.
   종류가 다른 세계들을 core 사이의 graph(Kalman graph)가 잇습니다.

기존 core: [physical_guide_flowmatching `claude/project-thread-yifll4`](https://github.com/nayehyeon61-glitch/physical_guide_flowmatching/tree/claude/project-thread-yifll4)
(`pgcfm/dyncore.py` DynCore, `pgcfm/kai_tend.py`, `docs/kai_tendency.md`). 이 저장소는 그 core의 물리 연산자와
실험 계약(자료, 분할, 지표)을 그대로 가져오고, 망만 GNN으로 바꿉니다.

학습 파이프라인 도식: 하루의 구조, 출력과 혼합, 학습 순서와 고정 대상 (`docs/figures/draw_pipeline.py`로 다시 그림).

![학습 파이프라인](docs/figures/pipeline.png)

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

## Tendency core 세계 (`--net conv`)

core의 망을 기존 tendency core의 것으로 둡니다 (`gtc/model.py` `ConvTendencyNet`; `pgcfm/dyncore.py` DynCore의 trunk).
나머지(물리항 96개, 문맥, 하루 증분 단위의 출력, Heun 1 step = 1일, 학습 방식)는 graph core와 같으므로 cover 안에서
graph core와 같은 자리에 들어갑니다.

| 부분 | 내용 |
| --- | --- |
| 입력 | 상태 66채널 + 물리항 96채널 + 문맥 6채널을 그대로 입력 채널로 (168채널) |
| trunk | residual block `--conv-blocks`개(기본 4): 3×3 conv 두 번, GroupNorm(1), LeakyReLU(0.3), 경도 주기, 위도 반사. 폭 `--conv-width`(기본 48) |
| 출력 | 0에서 시작하는 1×1 head → 하루 경향 |
| graph 망과의 차이 | 모든 출력이 모든 입력을 자기 stencil로 읽습니다(graph 없음, 변수 사이 가중치 공유 없음). 매개변수 23만 개(graph 망 폭 8은 1.4만 개)인데 계산은 10배쯤 가볍습니다. CPU에서 3000 iteration(batch 8)이 32분입니다 |

`--no-gterms`는 물리항 없이(입력 0), `--curriculum 1 2 4 8`은 8일 rollout까지 학습합니다. 둘 다 종류가 다른 세계를
만드는 데 씁니다.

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
- **종류가 다른 세계 (`--kinds`).** core마다 망을 정합니다: `--kinds conv,graph`, `--kinds conv,conv,conv:nog,conv`
  (`:nog`는 그 core만 물리항 없이). `--init-cores a/core.pt b/core.pt …`는 따로 학습한 core를 차례로 넣고(`경로:k`는
  cover의 core k), `--freeze-cores`는 core를 고정하고 core 사이의 graph만 학습합니다. 따로 학습한 세계는 서로 다른
  세계로 남고, 함께 처음부터 학습한 같은 종류의 세계는 거의 같은 세계가 됩니다(결과 문서).

## Noise의 Kalman graph (`--cores K --kalman`)

하루의 구조(예보 → 조합 → 보정)와 학습(어디서 기울기를 받는가)의 그림입니다(`docs/figures/draw_kalman.py`로 다시
그림).

![Kalman graph](docs/figures/kalman_graph.png)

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

## Complex network으로 본 core의 연결 (`gtc/corenet.py`, `gtc/netstats.py`)

Newman, *Networks: An Introduction*의 도구를 두 층의 graph에 씁니다.

**core 사이의 network (`--topology`).** Kalman graph의 분석 단계는 core들의 network 위의 결합입니다.

```
x^k = w^k + g_k (Σ_l W[k,l] w^l − w^k)      W[k,·]: core k가 읽는 세계들의 BLUE 가중치 (합 1)
x   = (I − G L) w,   L = I − W              L: core network의 graph Laplacian (교재 6.13절)
```

교재 18.2.2절의 "용수철형" 결합이고, 18.3.1절과 18.4절의 master stability condition이 그대로 cover의 조건이 됩니다.
세계들 사이의 차이는 L의 고유모드마다 하루에 a(1 − gλ)배가 됩니다(a: core의 오차 성장, g: gain, λ: L의 고유값).

- |a(1 − gλ)| < 1 인 모드: 세계들이 붙어 있습니다(동기화). cover의 폭이 noise가 정하는 값에서 멈춥니다.
- 그 밖의 모드: 세계들이 그 방향으로 계속 벌어집니다.
- 구조(λ)와 동역학(a, g)이 분리됩니다. network는 고유값으로만 들어갑니다.

| `--topology` | 누가 누구의 세계를 읽는가 | 차이 모드의 배율 (a = 1.3, g = 0.9; core 4 / 8 / 16개) |
| --- | --- | --- |
| `complete` (기본) | 모두가 모두를 (평균장, 지금까지의 cover) | 0.13 / 0.13 / 0.13: 모든 세계를 똑같이 묶음 |
| `ring` | 원 위의 양옆 이웃 (small-world 모형의 규칙 격자, 15.1절) | 0.52 / 1.07 / 1.24: core가 많으면 먼 세계끼리 벌어짐. 이웃은 가깝고 반대편은 먼, 단계적인 세계 가족 |
| `smallworld` | ring + 지름길 (`--shortcuts` 확률) | 0.52 / 0.86 / 0.82: 지름길 몇 개가 대수적 연결도 λ₂를 다시 올림 |
| `star` | 중심 core 하나가 모두를 읽고 모두가 중심을 읽음 (메타 세계와 위성) | 0.72 / 0.72 / 0.72: core 수와 무관 |

core k는 자기가 읽는 세계들만 동화하고(그 세계들에 대한 BLUE), 예측 세계는 언제나 모든 core에서 읽습니다. core가
2개면 모든 위상이 같습니다. `scripts/export_graph.py`는 학습된 cover의 이 배율을 단계, 채널, 선행일마다 `sync`로
냅니다(1보다 작으면 그 단계에서 세계들이 묶여 있음). 학습된 필터는 core마다 오차 성장률 a가 달라서, `sync`는 하루의
오차 사상 C diag(a)를 세계들의 차이 공간에서 잰 배율이고, 성장률 차이 때문에 공유 오차가 하루에 차이로 새는 몫을
`leak`로 함께 냅니다(성장률이 같으면 0).

**세계 사이 graph의 그림 (`scripts/plot_cover.py`).** 학습된 cover의 `core.pt`에서 그림 둘을 그립니다.
`cover_graph.png`는 V의 단계마다 한 줄, 맞추기 전과 선행일별로 한 칸씩이고, node는 가능 세계(넓이 = 예측 세계에서의
가중치 s), 화살표 l → k는 세계 k가 다음 날 출발하는 상태에서 세계 l이 차지하는 몫(C[k, l])입니다. `cover_noise.png`는
Kalman graph가 실제로 배우는 것, 곧 필터가 예보에 따라 운반하는 세계들의 오차 상관과 세계별 오차 크기입니다. 위의
가중치와 화살표는 이 공분산에서 계산됩니다. 숫자는 65채널 평균이고 표는 `cover.csv`입니다.

**core 안의 graph (`scripts/analyze_graph.py`).** 학습된 162 node graph를 방향 있는 가중 network로 보고 잽니다:
많이 읽히는 node와 정보의 원천과 종착(PageRank 양방향, 7.4절), hub와 authority(7.5절), 상호성(7.10절), 군집
계수(7.9절), 최단 경로와 지름(8.2절: 메시지 전달 몇 번이면 어느 node 쌍까지 닿는가), 물리 prior만의 graph와 같은
차수의 무작위 graph와의 비교(small-world 여부, 15.1절), modularity 최대화로 찾은 community(11.8절)와 변수별, 고도별
분할의 modularity와 assortativity(7.13절).

## 따로 굴린 세계의 혼합 (`scripts/blend_worlds.py`, `gtc/blend.py`)

cover에서는 세계들이 매일 message를 주고받습니다. 혼합(blend)은 아무것도 주고받지 않는 경우(C = 단위행렬)입니다: core마다
자기 예측을 따로 굴리고, 검증 연도(2016)에서 세계들의 오차 공분산을 선행 × V 단계 × 채널별로 재서 Kalman graph와 같은
BLUE 가중치로 섞습니다. 학습이 없어 빠르므로, 어떤 종류의 세계가 다른 세계에 없는 정보를 가졌는지를 cover를 학습하기
전에 봅니다. `clim`을 세계로 넣을 수 있습니다(기후값 세계: 정보가 없는 세계. 그 가중치는 예측 세계를 해상도 단계별로
약하게 할 뿐이므로 이득은 주로 진폭 비용입니다).

## Kalman graph + : 1.5° 32년 세계 (GPU, `scripts/kalman_plus.py`)

기존 연구가 1.5°(121×240, 극 포함) 일평균 ERA5 1980~2011년(32년)으로 학습한 모델들을 가능 세계로 두고 Kalman graph로
잇습니다: KAI(7.57 M), 롤아웃 미세조정 KAI(`kai_ro`), 물리항 · 기억 · MZ loss를 가진 다중 해상도 tendency core 둘
(`core_plus_u64`, seed 0과 1, 각 2.88 M), 기후값 세계. 세계는 다시 학습하지 않고 고정합니다. V 단계는 극이 있는 격자에서도
직교하도록 격자 칸의 면적으로 투영하며(5.625°에서는 cos 위도와 같아 이전 결과가 그대로입니다), 121행에서
T40 / T20 / T10으로 나눕니다(`--vnet 3`).

- 혼합(`--blends`): 세계들이 따로 굴린 예측을 2016년의 오차 공분산으로 선행 × V 단계 × 채널별 BLUE. 기존 연구의 혼합은
  선행 × 채널별 최소제곱 가중치였습니다.
- cover(`--covers`): 세계들이 매일 Kalman graph로 message를 주고받습니다. 4년 실험의 고정 core cover와 같이 2~5일
  rollout의 예측 오차(gradient는 고정된 세계를 지나 gain으로)와 오차 우도(noise 모델)로 필터만 학습합니다. 학습 연도는
  세계들이 보지 않은 2012~2015년입니다. 하루 오차만 보면 gain은 1(모든 세계가 예측 세계에서 다시 출발: 기존 연구의
  loop)이 되므로 여러 날의 오차로 맞춥니다.

설명, 시간, 메모리는 [docs/kalman_plus_1p5_32y.md](docs/kalman_plus_1p5_32y.md)에 있습니다.

## Tendency core 세계 + : 1.5° 32년으로 학습한 우리 세계 (GPU, `scripts/run_tc_plus.sh`)

4년 5.625° 실험의 세계(T, T1, N, K8, G)를 기존 연구의 1.5° 일평균 1980~2011년(32년)으로 GPU에서 다시 학습하고, 같은
`kalman_plus.py`로 잇습니다(우리 세계끼리, 그리고 기존 연구의 미세조정 KAI · core +와 함께). 1.5°를 위해 바꾼 것:
기존 연구의 연도 파일을 그대로 연결(`scripts/link_pgcfm_data.py`, symlink), 1 GB가 넘는 연도는 디스크에 두고 읽을 때
정규화(`ZYear`), 기존 연구 32년 run의 통계 재사용(`--stats-from`), 극 행이 있는 격자의 물리항(극 행 0, scale은 85° 안쪽),
하루 4 Heun 단계(`--substeps 4`), iteration × 연도 수 / 4(24,000). 5.625°의 결과는 바뀌지 않습니다.

설명, 시간, 메모리는 [docs/tc_plus_1p5_32y.md](docs/tc_plus_1p5_32y.md)에 있습니다.

## 자료와 평가 (기존 core와 같은 계약)

- ERA5 5.625° (WeatherBench2 64×32, 극 없음), 00/06/12/18 UTC 일평균, 67채널, skt := t2m, tisr 계산값
- 학습 2012~2015 (4년), 검증 2016, 시험 2017 (IC 3일 간격 119개, 선행 1~10일)
- nRMSE = 65채널 평균 RMSE/std, ACC는 학습 기간 일 기후값(31일 평활) 기준
- 장기의 기준(기존 문서 3절): 활동도 a(예측 이상장의 진폭 / 실제 진폭)와 오차의 분해 MSE = 편향² + s_o²(1 − r²) +
  s_o²(a − r)². 둘째가 **정보 항**(상관이 올라야만 줄어듦), 셋째가 **진폭 비용**(장이 약해지면 줄어듦)입니다
  (`gtc/scores.py`). `scripts/compare_scores.py`는 두 arm의 nRMSE 이득을 이 항들의 기여로 정확히 나눕니다.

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
`scripts/export_graph.py runs/gtc/core.pt` (edge 목록, 그룹별 가중치, 그림), `scripts/analyze_graph.py runs/gtc/core.pt`
(complex network 지표), `scripts/plot_cover.py runs/cover/core.pt --names T T1 N K8 G` (세계 사이 graph의 그림).

```bash
# tendency core 세계 (CPU 32분), 종류가 다른 세계의 cover, 따로 굴린 세계의 혼합, 이득의 분해
python scripts/train.py --net conv --batch 8 --out runs/tc_conv
python scripts/train.py --cores 2 --kinds conv,graph --kalman --vnet 2 --width 8 \
    --init-cores runs/tc_conv/core.pt runs/gtc/core.pt --freeze-cores --curriculum 2 4 6 8 --iters 240 \
    --cover-lr 5e-2 --batch 2 --ckpt-day --out runs/cover_tg
python scripts/blend_worlds.py --stats runs/tc_conv/stats.npz --out runs/blend \
    --cores T=runs/tc_conv/core.pt G=runs/gtc/core.pt --blends T+G T+clim
python scripts/compare_scores.py --stats runs/tc_conv/stats.npz T=runs/blend/score.json T+G=runs/blend/score.json
```

`--ckpt-day`는 gradient checkpoint를 core와 날 단위로 둡니다(core가 많은 cover의 긴 rollout이 15 GB 안에 들어감).

```bash
# Kalman graph + (GPU): 기존 연구의 1.5° 32년 세계가 있는 physical_guide_flowmatching checkout을 가리킵니다
PGCFM=../physical_guide_flowmatching bash scripts/run_kalman_plus.sh
SMOKE=1 DEVICE=cpu bash scripts/run_kalman_plus.sh   # 기존 연구의 SMOKE 폴더로 모든 단계가 도는지 (CPU 수 분)
# tendency core 세계 + (GPU): 우리 세계를 1.5° 32년으로 학습하고 Kalman graph로 잇기
PGCFM=../physical_guide_flowmatching bash scripts/run_tc_plus.sh
SMOKE=1 DEVICE=cpu bash scripts/run_tc_plus.sh       # 같은 SMOKE 폴더로 모든 단계가 도는지
```

## 결과

- [docs/results_4y_cpu.md](docs/results_4y_cpu.md): graph core 하나, core 2개와 4개의 cover(V, noise, ring과 complete),
  core 8개 ring
- [docs/results_worlds_cpu.md](docs/results_worlds_cpu.md): tendency core 세계와 graph core의 결합. 종류가 다른 세계의
  cover와 혼합, 정보 항과 진폭 비용으로 나눈 이득
- [docs/kalman_plus_1p5_32y.md](docs/kalman_plus_1p5_32y.md): Kalman graph + (1.5° 32년 세계, GPU용). 실행 방법과
  CPU 축소 시험
- [docs/tc_plus_1p5_32y.md](docs/tc_plus_1p5_32y.md): tendency core 세계 + (우리 세계를 1.5° 32년으로 학습, GPU용).
  1.5°를 위해 바꾼 것, 실행 방법, 시간과 메모리, CPU 축소 시험

## 파일

| 경로 | 내용 |
| --- | --- |
| `gtc/graph.py` | node 목록, 물리 prior, 학습되는 feature matrix와 adjacency (`CoreGraph`) |
| `gtc/model.py` | `CoreGraphConv` (PyG), 처리층, `GraphTendencyNet`, tendency core의 망 `ConvTendencyNet`, solver를 포함한 `GraphTendencyCore`, core K개의 cover `CoverTendencyCore` |
| `gtc/scores.py` | 예측별 점수: MSE, ACC, 활동도, 편향 / 정보 항 / 진폭 비용, 두 arm의 이득 분해 |
| `gtc/blend.py` | 따로 굴린 세계들의 오차 공분산, BLUE 가중치, 혼합 |
| `gtc/kalman.py` | noise의 Kalman graph: 세계들의 오차 공분산 일정, BLUE 가중치, gain, 섞는 noise의 분산, 오차 우도 |
| `gtc/vnet.py` | 세계들의 V: 구면조화 절단으로 나눈 해상도 단계, 무작위 저해상 세계(noise) |
| `gtc/corenet.py` | core 사이의 network: 위상(complete, ring, smallworld, star), 동기화 배율 |
| `gtc/netstats.py` | complex network 지표 (중심성, 경로, 군집, modularity, community) |
| `gtc/operator.py` | 물리항 G(x) 96개 (정규화, ±5 clamp, 지하 0) |
| `gtc/physics/`, `gtc/contract.py` | physical_guide_flowmatching `8e97844`의 `pgcfm/physics/{grid,primitive}.py`, `pgcfm/contract.py` 복사본 (수정 없음) |
| `gtc/data.py` | WeatherBench2 내려받기, 일평균, 통계(평균, 표준편차, 증분, 기후값), 디스크에 둔 연도(`ZYear`, `stats_stream`) |
| `gtc/experiment.py` | 학습과 채점이 공유하는 준비 |
| `scripts/` | 내려받기, 학습, 채점, graph 내보내기, 세계 사이 graph의 그림(`plot_cover.py`), 세계의 혼합(`blend_worlds.py`), 이득 분해(`compare_scores.py`), 전체 실행 |
| `scripts/kalman_plus.py`, `scripts/run_kalman_plus.sh`, `scripts/compare_plus.py` | Kalman graph + : 1.5° 32년 세계(기존 연구의 것과 우리 것, `--worlds 이름=core.pt`)의 혼합과 cover(GPU), 기존 연구의 혼합 · loop와의 짝 비교 |
| `scripts/run_tc_plus.sh`, `scripts/link_pgcfm_data.py` | tendency core 세계 +: 기존 연구의 1.5° 자료 연결, 우리 세계 다섯의 32년 학습, Kalman graph, 비교(GPU) |
| `tests/` | 메시지 전달(희소 경로 = edge 경로), graph, 물리항 합 = 원시방정식 경향, 지속성 시작, 학습, cover(예측 세계 = S 가중합, C = 단위행렬이면 blend, 균등이면 loop, 모든 부분에 gradient), Kalman graph(BLUE, 우도의 최솟값 = 오차 공분산, 누가 무엇으로 학습되는가, 같은 오차의 세계는 같은 가중치), 세계들의 V(단계의 합 = 세계, 직교, 같은 S와 C면 격자 cover, noise는 하단 단계에만 있고 필터가 그 분산을 셈), core network(complete = network 없음, ring에서는 읽는 세계만 동화, 차이 모드의 성장률 = a(1 − gλ), 지름길이 λ₂를 올림), network 지표(작은 graph의 정답), tendency core 세계(지속성 시작, 학습), 종류가 다른 세계의 cover, 점수의 항(합 = MSE, a = r이면 진폭 비용 0, 이득 분해의 합 = 전체), 혼합(단계마다 더 나은 세계를 고름), 극이 있는 1.5° 격자의 V 단계(합 = 세계, 직교, 5.625°에서는 이전과 같음), 하루 여러 Heun 단계(1이면 이전과 같음, 늘리면 수렴), 극이 있는 격자의 물리항(극 행 0, 안쪽은 극 없는 격자와 같음), 디스크의 연도(통계와 정규화 = 메모리의 것) |
