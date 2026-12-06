"""Draw the Kalman graph between the worlds: one day of it and how it is trained (docs/figures/kalman_graph.png).

    python docs/figures/draw_kalman.py

The numbers on the graphs are those of the four-world cover (runs/cover_t4_cpu: T, T1, N, K8), level 0 of the V
(total wavenumbers above 10), day 1, means over the 65 scored channels (scripts/plot_cover.py prints them).
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figkit import COL, INK, INK2, WORLD, Fig  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
W, H = 2000, 1330
F = Fig(W, H, "Kalman graph")
B, O, R = COL["blue"][2], COL["orange"][2], COL["rose"][2]
NAMES = ["T", "T1", "N", "K8"]
S = [0.36, 0.31, 0.32, 0.02]                    # BLUE weights s
G = [0.86, 0.79, 0.56, 0.88]                    # gains g
C = [[0.45, 0.27, 0.26, 0.02], [0.28, 0.46, 0.24, 0.02],  # C[k][l]: share of world l in what world k goes on from
     [0.20, 0.18, 0.60, 0.01], [0.32, 0.27, 0.28, 0.14]]

# ---------------------------------------------------------------- header
F.text(42, 26, "Kalman graph: 세계 사이의 보정", INK, 34, weight=700)
F.text(42, 76, "세계들의 오차 공분산을 예보에 따라 운반하고, 그 공분산에서 조합 가중치(BLUE)와 보정 message를 계산합니다. "
       "V 단계 × 채널마다 하나씩, 198개.", INK2, 18)
F.text(1958, 38, "Kalman graph  /  2026.12", INK2, 13, "end")
F.line(42, 118, 1958, 118)
F.text(42, 136, "<b>01</b>&nbsp;&nbsp;하루의 구조: 예보 → 조합 → 보정", INK, 21)
F.text(42, 206, "<b>A</b>&nbsp;&nbsp;세계", B, 15)
F.text(42, 228, "예보마다 다름", B, 11.5)
F.text(42, 556, "<b>B</b>&nbsp;&nbsp;필터의 일정", O, 15)
F.text(42, 578, "예보 상태와 무관", O, 11.5)
F.text(42, 594, "선행일마다 한 벌", O, 11.5)

# ---------------------------------------------------------------- row A: the worlds on one day
X = [185, 535, 885, 1235, 1610]
PW, PY, PH, CY, RAD, NR = 300, 190, 296, 358, 70, 19


def ring(i, rad=RAD):
    cx = X[i] + PW / 2
    return [(cx, CY - rad), (cx + rad, CY), (cx, CY + rad), (cx - rad, CY)]


def worlds(i, rad=RAD, dash=False):
    for (x, y), n in zip(ring(i, rad), NAMES):
        F.node(x, y, NR, WORLD[n], n, ink="#0b0b0b" if n == "K8" else "#ffffff", dash=dash)


def panel(i, title, formula, caption):
    F.frame(X[i], PY, PW, PH, "blue")
    cx = X[i] + PW / 2
    F.text(cx, PY + 12, title, B, 15, "middle", 600)
    F.text(cx, PY + 36, formula, INK, 13, "middle")
    F.text(cx, PY + PH - 26, caption, INK2, 11.5, "middle")


panel(0, "출발: 보정된 세계", "x<sup>k</sup><sub>d</sub>  (d = 0: 모두 x<sub>t</sub>)", "세계 K개 = node K개")
worlds(0, 30)
panel(1, "예보: core가 하루 굴림", "w<sup>k</sup> = core<sub>k</sub>(x<sup>k</sup><sub>d</sub>)",
      "세계들이 벌어짐 · 오차가 자람")
for (x0, y0), (x1, y1) in zip(ring(1, 30), ring(1, RAD)):
    F.node(x0, y0, 5, "#c9d3df", ring="#c9d3df")
    F.fat((x0, y0), (x1, y1), 1.4, "#9aa7b6", r0=5, r1=NR)
worlds(1)
panel(2, "조합 (BLUE)", "y = Σ<sub>k</sub> s<sub>k</sub> w<sup>k</sup>", "edge 굵기 = s<sub>k</sub> (예측 세계에서의 몫)")
c2 = (X[2] + PW / 2, CY)
for (x, y), s in zip(ring(2), S):
    F.fat((x, y), c2, 1.2 + 16 * s, "#3d70b2", r0=NR, r1=20)
F.node(*c2, 20, INK, "y", size=13)
worlds(2)
panel(3, "보정 (message)", "x<sup>k</sup> = w<sup>k</sup> + g<sub>k</sub> (y − w<sup>k</sup>)",
      "edge 굵기 = g<sub>k</sub> · message = y − w<sup>k</sup>")
c3 = (X[3] + PW / 2, CY)
for (x, y), g in zip(ring(3), G):
    F.fat(c3, (x, y), 1.2 + 7 * g, "#c57b27", r0=20, r1=NR)
F.node(*c3, 20, INK, "y", size=13)
worlds(3)
F.text(X[3] + PW + 37, CY - 22, "=", INK, 30, "middle")
panel(4, "같은 일: 세계 사이 graph", "x<sup>k</sup> = Σ<sub>l</sub> C<sub>kl</sub> w<sup>l</sup>,&nbsp; "
      "C = (1 − g) I + g 1 s<sup>T</sup>", "edge l → k = g<sub>k</sub> s<sub>l</sub> · 숫자 = 자기 몫 C<sub>kk</sub>")
pos = ring(4)
for k in range(4):
    for l in range(4):
        if k != l and C[k][l] >= 0.01:
            F.fat(pos[l], pos[k], 0.6 + 22 * C[k][l], WORLD[NAMES[l]], bend=0.16, r0=NR, r1=NR)
worlds(4)
cx4 = X[4] + PW / 2
for (x, y, anchor, dx, dy), k in zip([(cx4, CY - RAD - 42, "middle", 0, 0), (cx4 + RAD + 26, CY - 8, "start", 0, 0),
                                      (cx4 + 27, CY + RAD - 4, "start", 0, 0), (cx4 - RAD - 26, CY - 8, "end", 0, 0)],
                                     range(4)):
    F.text(x + dx, y + dy, f".{round(C[k][k] * 100):02d}", INK2, 11.5, anchor, 600)
# the numbers on the edges of the BLUE and of the correction
for i, vals, name in ((2, S, "s"), (3, G, "g")):
    cx = X[i] + PW / 2
    for (x, y, anchor), v in zip([(cx + 10, CY - 50, "start"), (cx + 44, CY - 28, "middle"), (cx + 10, CY + 34, "start"),
                                  (cx - 44, CY - 28, "middle")], vals):
        F.text(x, y, f"{name} .{round(v * 100):02d}", INK2, 11, anchor)
F.text(X[3] + PW / 2 + 50, CY + 40, "y − w<sup>k</sup>", O, 11, "start")
for i in range(3):
    F.arrow([(X[i] + PW + 2, CY), (X[i + 1] - 3, CY)])
F.arrow([(X[3] + PW / 2, PY), (X[3] + PW / 2, 170), (X[0] + PW / 2, 170), (X[0] + PW / 2, PY - 2)], "blue")
F.text((X[0] + X[3] + PW) / 2, 150, "다음 날 (d + 1): 보정된 x<sup>k</sup>에서 출발", B, 12, "middle")

# ---------------------------------------------------------------- row B: the filter's schedule
BY, BH = 540, 150
F.box(X[0], BY, PW, BH, "orange", [("tag", "보정 뒤"), ("t", "P<sup>a</sup><sub>d</sub>: 세계들의 오차 공분산"),
                                    ("b", "K × K, 하루 증분 단위"),
                                    ("b", "d = 0: P<sub>0</sub> = <b>p<sub>0</sub></b> 11<sup>T</sup>"),
                                    ("s", "같은 출발이라 오차도 같음")])
F.box(X[1], BY, PW, BH, "orange", [("tag", "예보"), ("t", "P<sup>f</sup> = A P<sup>a</sup> A + Q"),
                                    ("b", "A = diag(<b>a<sub>k</sub></b>): 오차가 하루에 자라는 배수"),
                                    ("b", "Q = exp(<b>N</b>): 새 오차와 그 세계 사이 상관"),
                                    ("s", "학습된 오차 상관 T–K8 .99, N–나머지 .91")])
F.box(X[2], BY, PW, BH, "orange", [("tag", "조합"), ("t", "s = (P<sup>f</sup> + rI)<sup>−1</sup> 1, 합 1"),
                                    ("b", "오차가 작은 세계일수록 큰 몫"),
                                    ("b", "오차가 닮은 세계는 몫을 나눔"),
                                    ("s", "v = s<sup>T</sup> P<sup>f</sup> s: 예측 세계의 기대 오차")])
F.box(X[3], BY, PW, BH, "orange", [("tag", "보정"), ("t", "P<sup>a</sup> = C P<sup>f</sup> C<sup>T</sup>"),
                                    ("b", "C = (1 − <b>g</b>) I + <b>g</b> 1 s<sup>T</sup>"),
                                    ("b", "세계들이 서로 가까워짐"),
                                    ("s", "세계 사이 차이: 하루에 약 a(1 − g)배")])
F.box(X[4], BY, PW, BH, "strong", [("t", "학습되는 것 (굵은 글씨)"),
                                    ("b", "<b>p<sub>0</sub></b> · <b>a<sub>k</sub></b> · <b>N</b> · <b>g<sub>k</sub></b>"),
                                    ("b", "V 단계 × 채널마다 한 벌"),
                                    ("b", "세계 넷: 198 × 25 = 4,950개"),
                                    ("s", "s와 C는 계산값 (학습 아님)")])
for i in range(3):
    F.arrow([(X[i] + PW + 2, BY + 75), (X[i + 1] - 3, BY + 75)], "orange")
F.arrow([(X[4] - 3, BY + 75), (X[3] + PW + 3, BY + 75)], "orange", "dashed")
F.arrow([(X[3] + PW / 2, BY + BH), (X[3] + PW / 2, BY + BH + 22), (X[0] + PW / 2, BY + BH + 22),
         (X[0] + PW / 2, BY + BH + 2)], "orange")
F.text((X[0] + X[3] + PW) / 2, BY + BH + 27, "다음 선행일 (d + 1)", O, 12, "middle")
F.arrow([(X[2] + PW / 2, BY), (X[2] + PW / 2, PY + PH + 2)], "orange")
F.text(X[2] + PW / 2 + 8, 504, "s", O, 13, "start", 600)
F.arrow([(X[3] + PW / 2, BY), (X[3] + PW / 2, PY + PH + 2)], "orange")
F.text(X[3] + PW / 2 + 8, 504, "g, s", O, 13, "start", 600)
F.arrow([(X[1] + PW / 2, PY + PH), (X[1] + PW / 2, BY - 2)], "gray", "dotted")
F.text(X[1] + PW / 2 + 8, 504, "이 예보의 오차를 모형화", INK2, 11.5)
F.text(42, 740, "그림의 숫자: 네 세계 cover(T, T1, N, K8)의 학습된 값, V 단계 0(> T10, 세부), 1일, 65채널 평균. 1일의 K8은 몫이 .02이고 "
       "자기 세계를 .14만 남깁니다(강하게 보정됨). 5~10일에는 같은 단계에서 K8의 몫이 .36~.42로 가장 큽니다.", INK2, 12.5)

# ---------------------------------------------------------------- 02: training
F.line(42, 772, 1958, 772)
F.text(42, 790, "<b>02</b>&nbsp;&nbsp;학습: 무엇이 어디서 기울기를 받는가", INK, 21)
F.box(42, 850, 270, 100, "ink", [("t", "자료 · 2012–2015"), ("b", "출발 x<sub>t</sub>, 정답 x<sub>t+1 … t+D</sub>"),
                                  ("b", "D = 2 → 4 → 6 → 8일")])
F.box(372, 850, 270, 100, "frozen", [("tag", "고정 · 기울기 없음"), ("t", "core K개"), ("b", "①에서 따로 학습한 망"),
                                      ("s", "--init-cores --freeze-cores")])
F.box(702, 850, 390, 100, "blue", [("t", "cover rollout (D일)"), ("b", "매일 예보 → 조합 → 보정 (01의 A)"),
                                    ("b", "세계 w<sup>k</sup><sub>d</sub>, 예측 세계 y<sub>d</sub>")])
F.box(1172, 850, 390, 100, "rose", [("t", "예보 오차"),
                                     ("b", "MSE(y<sub>d</sub>, 정답) + 0.5 × 평균<sub>k</sub> MSE(w<sup>k</sup><sub>d</sub>, 정답)"),
                                     ("s", "65채널 · 위도 가중 · 하루 증분 단위")])
F.box(372, 1010, 270, 100, "strong", [("t", "학습되는 매개변수"), ("b", "p<sub>0</sub> · a · N · g"),
                                       ("s", "V 단계 × 채널마다 (넷이면 4,950개)")])
F.box(702, 1010, 390, 100, "orange", [("t", "필터의 일정 (01의 B)"),
                                       ("b", "P<sup>f</sup><sub>d</sub>, s<sub>d</sub>, C<sub>d</sub>  (d = 1 … D)"),
                                       ("s", "s<sub>d</sub>는 기울기를 끊고 씀")])
F.box(1172, 1010, 390, 100, "rose", [("t", "오차 우도"),
                                      ("b", "½ [ log det P<sup>f</sup><sub>d</sub> + tr( (P<sup>f</sup><sub>d</sub>)<sup>−1</sup> E<sub>d</sub> ) ]"),
                                      ("s", "E<sub>d</sub>: 실제로 잰 세계들의 오차 공분산 (V 단계별, 기울기 끊음)")])
F.box(1632, 920, 326, 120, "ink", [("t", "loss = 예보 오차 + 오차 우도"), ("b", "Adam · cover lr 3e-2"),
                                    ("b", "600 iteration · CPU 16분 (네 세계)")])
F.arrow([(312, 900), (370, 900)], "gray")
F.arrow([(642, 900), (700, 900)], "gray")
F.text(671, 880, "w<sup>k</sup>", INK2, 11.5, "middle")
F.arrow([(1092, 900), (1170, 900)], "blue")
F.text(1131, 880, "y<sub>d</sub>, w<sup>k</sup><sub>d</sub>", B, 11.5, "middle")
F.arrow([(177, 850), (177, 830), (1367, 830), (1367, 848)], "gray")
F.text(772, 812, "정답", INK2, 11.5, "middle")
F.arrow([(1060, 950), (1195, 1008)], "blue")
F.text(1150, 960, "w<sup>k</sup><sub>d</sub> − 정답", B, 11.5, "start")
F.arrow([(642, 1060), (700, 1060)], "orange")
F.arrow([(897, 1010), (897, 952)], "orange")
F.text(905, 968, "s<sub>d</sub>, C<sub>d</sub>", O, 11.5, "start")
F.arrow([(1092, 1080), (1170, 1080)], "orange")
F.text(1131, 1086, "P<sup>f</sup><sub>d</sub>", O, 11.5, "middle")
F.arrow([(1562, 900), (1597, 900), (1597, 955), (1630, 955)], "gray")
F.arrow([(1562, 1060), (1597, 1060), (1597, 1005), (1630, 1005)], "gray")
F.arrow([(1795, 1040), (1795, 1150), (507, 1150), (507, 1112)], "rose", "dashed")
F.text(1150, 1156, "기울기: 예보 오차 → g (보정된 x<sup>k</sup>가 g에 의존)  ·  오차 우도 → p<sub>0</sub>, a, N (와 g)",
       R, 12.5, "middle")
F.text(42, 1190, "가중치 s에는 기울기가 가지 않습니다. 예보 오차가 가중치를 직접 끌어당기지 않고, 가중치는 학습된 공분산에서만 "
       "나옵니다. core도 고정이라 이 단계에서 바뀌는 것은 필터의 매개변수뿐입니다.", INK2, 12.5)

# ---------------------------------------------------------------- footer
F.line(42, 1222, 1958, 1222)
F.text(42, 1236, "<b>고전적 Kalman filter와 다른 점</b>", INK, 14)
F.text(42, 1262, "·&nbsp; 초기 시각 뒤에는 관측이 없습니다. 세계 k에게 관측 역할을 하는 것은 다른 세계들의 조합 y이고, "
       "정답은 학습 때 오차 우도에만 쓰입니다.", INK2, 12.5)
F.text(42, 1284, "·&nbsp; P는 예보 상태와 무관한 일정입니다(선행일 × 단계 × 채널마다 한 벌). '오늘 어느 세계가 맞는가'는 "
       "모르며, 그것을 알게 하는 것이 다음 단계입니다(학습되는 message passing, Asch 외 3.5.2절의 adaptive Q).", INK2, 12.5)
F.text(42, 1306, "·&nbsp; 위상(--topology ring 등)을 주면 세계 k는 이웃 세계들만의 BLUE를 받습니다. 기본(complete)은 모두가 "
       "같은 y를 받습니다.", INK2, 12.5)

F.render(os.path.join(HERE, "kalman_graph.html"), os.path.join(HERE, "kalman_graph.png"))
