# graph-tc-learning

Tendency core의 물리항(core)들을 graph의 node로 바꾸고, node feature matrix와 graph 자체를 학습해서
"기후 core graph"를 얻는 연구 코드입니다. 학습된 graph는 기존 tendency core처럼 하루 경향 dx/dt를 내고,
고정된 solver(Heun, 1 step = 1일)가 이를 적분해 예측합니다.

기존 core: [physical_guide_flowmatching `claude/project-thread-yifll4`](https://github.com/nayehyeon61-glitch/physical_guide_flowmatching/tree/claude/project-thread-yifll4)
(`pgcfm/dyncore.py` DynCore, `pgcfm/kai_tend.py`, `docs/kai_tendency.md`). 이 저장소는 그 core의 물리 연산자와
실험 계약(자료, 분할, 지표)을 그대로 가져오고, 망만 GNN으로 바꿉니다.

## 구조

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

## 자료와 평가 (기존 core와 같은 계약)

- ERA5 5.625° (WeatherBench2 64×32, 극 없음), 00/06/12/18 UTC 일평균, 67채널, skt := t2m, tisr 계산값
- 학습 2012~2015 (4년), 검증 2016, 시험 2017 (IC 3일 간격 119개, 선행 1~10일)
- nRMSE = 65채널 평균 RMSE/std, ACC는 학습 기간 일 기후값(31일 평활) 기준

## 실행

```bash
pip install -r requirements.txt
python -m pytest                                   # 단위 테스트 (합성 자료)
python scripts/download_era5.py --out data/era5_5p625   # 2012~2017, 약 2분, 1.2 GB
bash scripts/run_4y.sh                             # GPU: 본 실험 + 대조 2개 + 채점 + graph 내보내기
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
| `gtc/model.py` | `CoreGraphConv` (PyG), 처리층, `GraphTendencyNet`, solver를 포함한 `GraphTendencyCore` |
| `gtc/operator.py` | 물리항 G(x) 96개 (정규화, ±5 clamp, 지하 0) |
| `gtc/physics/`, `gtc/contract.py` | physical_guide_flowmatching `8e97844`의 `pgcfm/physics/{grid,primitive}.py`, `pgcfm/contract.py` 복사본 (수정 없음) |
| `gtc/data.py` | WeatherBench2 내려받기, 일평균, 통계(평균, 표준편차, 증분, 기후값) |
| `gtc/experiment.py` | 학습과 채점이 공유하는 준비 |
| `scripts/` | 내려받기, 학습, 채점, graph 내보내기, 전체 실행 |
| `tests/` | 메시지 전달(희소 경로 = edge 경로), graph, 물리항 합 = 원시방정식 경향, 지속성 시작, 학습 |
