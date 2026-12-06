"""Draw the learning pipeline of the cover (docs/figures/pipeline.png) from one HTML page.

    python docs/figures/draw_pipeline.py          # writes pipeline.html, then pipeline.png with Playwright (node)

Every box and arrow has its coordinates here; the page is 2000 x 1362 CSS px, rendered at scale 2.
"""

import os
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
W, H = 2000, 1362
COL = {  # fill, stroke, text
    "purple": ("#f4edf9", "#8a5cb8", "#6b4499"),
    "blue": ("#ebf3fc", "#3d70b2", "#2a5c9c"),
    "orange": ("#fff4e5", "#c57b27", "#a35d0c"),
    "teal": ("#e9f6f4", "#23867f", "#17716b"),
    "ink": ("#ffffff", "#1d2b3a", "#1d2b3a"),
    "gray": ("#ffffff", "#7d8794", "#5b6675"),
}
WORLDS = [("T", "#257de0", "conv · seed 0"), ("T1", "#f47230", "conv · seed 1"), ("N", "#00b894", "conv · 물리항 없음"),
          ("K8", "#f2a600", "conv · rollout 8일"), ("G", "#ee7fac", "graph · 162 node")]
html, svg = [], []


def box(x, y, w, h, kind, lines, left=False, extra=""):
    fill, stroke, text = COL[kind]
    inner = "".join(f'<div class="{c}">{t}</div>' for c, t in lines)
    cls = "box left" if left else "box"
    html.append(f'<div class="{cls}" style="left:{x}px;top:{y}px;width:{w}px;height:{h}px;background:{fill};'
                f'border-color:{stroke};color:{text};{extra}">{inner}</div>')


def text(x, y, t, color="#5b6675", size=12, anchor="start", weight=400, extra=""):
    tx = {"start": "0", "middle": "-50%", "end": "-100%"}[anchor]
    html.append(f'<div class="lab" style="left:{x}px;top:{y}px;color:{color};font-size:{size}px;font-weight:{weight};'
                f'transform:translateX({tx});{extra}">{t}</div>')


def arrow(pts, kind="blue", style="solid", head=True, width=1.8):
    stroke = COL[kind][1]
    dash = {"solid": "", "dashed": 'stroke-dasharray="8 5"', "dotted": 'stroke-dasharray="2.2 4.2"'}[style]
    d = "M" + " L".join(f"{x},{y}" for x, y in pts)
    mk = f'marker-end="url(#h-{kind})"' if head else ""
    svg.append(f'<path d="{d}" fill="none" stroke="{stroke}" stroke-width="{width}" {dash} {mk} '
               f'stroke-linejoin="round"/>')


# ---------------------------------------------------------------- header
text(42, 26, "Tendency core 세계 × Kalman graph × 세계들의 V", "#1d2b3a", 34, weight=700)
text(42, 76, "물리항을 입력으로 받는 가능 세계 K개 → 해상도 단계마다 BLUE와 message → 가능 세계와 예측 세계, 두 출력",
     "#5b6675", 18)
text(1958, 38, "학습 파이프라인  /  2026.12", "#5b6675", 13, "end")
svg.append('<line x1="42" y1="118" x2="1958" y2="118" stroke="#dde3ea" stroke-width="1.2"/>')
text(42, 136, '<b>01</b>&nbsp;&nbsp;하루의 구조: 가능 세계 K개와 세계들의 V', "#1d2b3a", 21)
text(1395, 136, '<b>02</b>&nbsp;&nbsp;출력, 혼합, 평가', "#1d2b3a", 21)
svg.append('<line x1="1365" y1="176" x2="1365" y2="1030" stroke="#dde3ea" stroke-width="1.2"/>')

# ---------------------------------------------------------------- row labels
P, B_, O = COL["purple"][2], COL["blue"][2], COL["orange"][2]
text(42, 206, "<b>A</b>&nbsp;&nbsp;물리항과", P, 15)
text(42, 226, "세계의 종류", P, 15)
text(42, 250, "G는 계산값, 학습 없음", P, 11.5)
text(42, 330, "<b>B</b>&nbsp;&nbsp;가능 세계", B_, 15)
text(42, 352, "core K개 · 세계들의 V", B_, 11.5)
text(42, 652, "<b>C</b>&nbsp;&nbsp;Kalman graph", O, 15)
text(42, 674, "V 단계 × 채널마다", O, 11.5)

# ---------------------------------------------------------------- row A
box(185, 198, 190, 92, "purple", [("t", "물리항 G(x<sup>k</sup>) 96개"), ("b", "u, v: 이류 · 힘"),
                                   ("b", "T, q: 수평 · 연직 × 12고도")])
box(420, 198, 895, 92, "purple", [], extra="background:#faf7fc;")
text(436, 207, "세계의 종류 = node의 종류 · core마다 따로 학습 (①)", P, 13.5, weight=600)
for i, (name, color, desc) in enumerate(WORLDS):
    x = 436 + 174 * i
    html.append(f'<div class="chip" style="left:{x}px;top:236px;"><span class="dot" style="background:{color}"></span>'
                f'<b>{name}</b>&nbsp;<span class="cd">{desc}</span></div>')
arrow([(250, 290), (250, 358)], "purple")
text(243, 316, "G(x<sup>k</sup>)", P, 12, "end")
arrow([(470, 290), (470, 326), (320, 326), (320, 358)], "purple")
text(395, 330, "망 <i>f<sub>k</sub></i>", P, 12, "middle")

# ---------------------------------------------------------------- input
box(16, 380, 142, 150, "ink", [("t", "입력 (초기 시각)"), ("b", "상태 x<sub>t</sub> · 66채널"), ("b", "지형 · 육지 · 위도"),
                              ("b", "날짜 · tisr 강제력"), ("s", "1일: 모든 세계가"), ("s", "x<sub>t</sub>에서 출발")])
arrow([(158, 406), (183, 406)], "gray")

# ---------------------------------------------------------------- row B: the V of the worlds
cx = [280, 515, 750, 985, 1220]
V = [(360, "격자 · T21", "core k의 하루", ["w<sup>k</sup> = x<sup>k</sup> + ½(k<sub>1</sub> + k<sub>2</sub>)",
                                         "k<sub>i</sub> = <i>f<sub>k</sub></i>(x, G(x), 조건)"]),
     (420, "T10", "T10까지 절단", ["w<sup>k</sup><sub>≤10</sub>", "구면조화 절단"]),
     (480, "T5 · 저해상", "T5까지 절단", ["저해상 세계 w<sup>k</sup><sub>≤5</sub>", "V의 바닥"]),
     (420, "T10", "단계 2 + 단계 1", ["y<sub>≤10</sub>,&nbsp; x<sup>k</sup><sub>≤10</sub>"]),
     (360, "격자 · T21", "+ 단계 0 → 격자", ["예측 세계 y<sub>t+1</sub>", "다음 날의 x<sup>k</sup><sub>t+1</sub>"])]
for c, (y, tag, title, body) in zip(cx, V):
    box(c - 95, y, 190, 92, "blue", [("tag", tag), ("t", title)] + [("b", b) for b in body])
arrow([(375, 422), (418, 452)])
arrow([(610, 482), (653, 512)])
arrow([(1080, 455), (1123, 423)])

# ---------------------------------------------------------------- row C: one Kalman graph per level
KG = [(750, "2", "≤ T5 · 저해상"), (985, "1", "T6–10"), (1220, "0", "> T10 · 세부")]
for c, j, band in KG:
    box(c - 95, 640, 190, 110, "orange", [("tag", f"단계 {j} · {band}"), ("t", "Kalman graph"),
                                          ("b", f"y<sub>{j}</sub> = Σ<sub>k</sub> s<sub>k</sub> w<sup>k</sup><sub>{j}</sub>"),
                                          ("b", f"x<sup>k</sup><sub>{j}</sub> = w<sup>k</sup><sub>{j}</sub> + g<sub>k</sub>"
                                                f"(y<sub>{j}</sub> − w<sup>k</sup><sub>{j}</sub>)"),
                                          ("s", "채널마다")])
# the worlds of a level go to its Kalman graph (skips of the V)
arrow([(750, 572), (750, 638)], "blue", "dotted")
text(758, 592, "단계 2", B_, 11.5)
arrow([(515, 512), (515, 780), (985, 780), (985, 752)], "blue", "dotted")
text(527, 762, "단계 1 = w<sup>k</sup><sub>≤10</sub> − w<sup>k</sup><sub>≤5</sub>", B_, 11.5)
arrow([(280, 452), (280, 800), (1220, 800), (1220, 752)], "blue", "dotted")
text(292, 805, "단계 0 = w<sup>k</sup> − w<sup>k</sup><sub>≤10</sub> (세부)", B_, 11.5)
text(742, 610, "+ noise ν (선택)", O, 11, "end")
# what the cover of a level gives back
arrow([(820, 640), (912, 514)], "orange", "dashed")
text(872, 560, "y<sub>2</sub>, x<sup>k</sup><sub>2</sub>", O, 11.5)
arrow([(985, 640), (985, 514)], "orange", "dashed")
text(993, 560, "y<sub>1</sub>, x<sup>k</sup><sub>1</sub>", O, 11.5)
arrow([(1220, 640), (1220, 454)], "orange", "dashed")
text(1228, 545, "y<sub>0</sub>, x<sup>k</sup><sub>0</sub>", O, 11.5)

# ---------------------------------------------------------------- the filter's schedule
box(185, 838, 1130, 84, "orange", [
    ("t", "Kalman graph의 일정 · 예보 상태와 무관, 선행일 d마다 (gtc/kalman.py)"),
    ("b", "P<sub>0</sub> = p<sub>0</sub> 11<sup>T</sup>  →  P<sup>f</sup><sub>d</sub> = A P<sup>a</sup><sub>d−1</sub> A + Q"
          "  →  s<sub>d</sub> = BLUE(P<sup>f</sup><sub>d</sub>)  →  P<sup>a</sup><sub>d</sub> = C P<sup>f</sup><sub>d</sub> C<sup>T</sup>,"
          "&nbsp; C = (1 − g) I + g 1 s<sub>d</sub><sup>T</sup>"),
    ("s", "학습되는 것: p<sub>0</sub>, 성장률 A = diag(a), noise Q = exp(N), gain g · 가중치 s는 이 공분산에서 계산")])
for x in (790, 1030, 1265):
    arrow([(x, 836), (x, 752)], "orange", width=1.4)
text(1273, 812, "s<sub>d</sub>, g", O, 11.5)

# ---------------------------------------------------------------- the loop to the next day
arrow([(1315, 430), (1342, 430), (1342, 958), (8, 958), (8, 468), (14, 468)], "gray")
text(675, 940, "x<sup>k</sup><sub>t+1</sub>: 다음 날 core k의 출발 상태 (1 → 10일 반복)", "#5b6675", 12, "middle")

# ---------------------------------------------------------------- legend and note of 01
y = 990
for i, (kind, style, label) in enumerate([("blue", "solid", "세계의 상태 (해상도를 내려감)"),
                                          ("blue", "dotted", "같은 단계의 K개 세계 → 그 단계의 Kalman graph"),
                                          ("orange", "dashed", "단계 cover의 출력"), ("gray", "solid", "입력 · 다음 날로")]):
    x = [185, 455, 845, 1060][i]
    arrow([(x, y + 8), (x + 46, y + 8)], kind, style)
    text(x + 56, y, label, "#5b6675", 12)
text(42, 1018, "V의 깊이는 공간 해상도입니다(구면조화 절단 T21 → T10 → T5). 단계마다, 채널마다 Kalman graph가 하나씩 있고, "
     "가중치는 선행일마다 바뀝니다.", "#5b6675", 12.5)

# ---------------------------------------------------------------- 02: outputs, blend, evaluation
box(1440, 190, 500, 100, "blue", [("t", "가능 세계 w<sup>k</sup><sub>t+1</sub> (K개)"),
                                   ("b", "세계마다 자기 rollout을 이어감 · 장이 셈 (활동도 유지)"),
                                   ("s", "cover의 첫째 출력")])
box(1440, 320, 500, 100, "orange", [("t", "예측 세계 y<sub>t+1</sub> = Σ<sub>j</sub> Σ<sub>k</sub> s<sub>jk</sub> w<sup>k</sup><sub>j</sub>"),
                                     ("b", "V 단계 × 채널마다 BLUE · 오차가 가장 작은 조합"),
                                     ("s", "cover의 둘째 출력 (RMSE의 출력)")])
arrow([(1220, 358), (1220, 330), (1385, 330), (1385, 240), (1438, 240)], "blue")
arrow([(1385, 330), (1385, 370), (1438, 370)], "orange")
text(1392, 222, "w<sup>k</sup>", B_, 11.5)
text(1392, 376, "y", O, 11.5)
box(1440, 470, 500, 150, "teal", [("t", "따로 굴린 세계의 혼합 · 학습 없음"),
                                   ("b", "①의 core를 하나씩 10일 자유 예측 (C = I, 주고받지 않음)"),
                                   ("b", "2016의 오차 공분산 (선행 × V 단계 × 채널) → BLUE"),
                                   ("b", "기후값 세계를 넣을 수 있음"), ("s", "scripts/blend_worlds.py")])
box(1440, 680, 500, 160, "ink", [("t", "평가 · 2017 시험"), ("b", "IC 119개 · 선행 1–10일 · 65채널"),
                                  ("b", "nRMSE · ACC · 활동도"),
                                  ("b", "MSE = 편향² + 정보 항 + 진폭 비용"),
                                  ("s", "이득을 정보 항과 진폭 비용으로 나눔 (compare_scores.py)")])
arrow([(1940, 240), (1962, 240), (1962, 760), (1942, 760)], "gray")
arrow([(1440, 400), (1418, 400), (1418, 760), (1438, 760)], "gray")
arrow([(1690, 620), (1690, 678)], "gray")
text(1668, 870, "가능 세계는 매일 서로의 차이를 받아 가고(cover), 혼합에서는 받지 않습니다.", "#5b6675", 12.5, "middle")

# ---------------------------------------------------------------- 03: training order
svg.append('<line x1="42" y1="1046" x2="1958" y2="1046" stroke="#dde3ea" stroke-width="1.2"/>')
text(42, 1064, '<b>03</b>&nbsp;&nbsp;학습 순서와 고정 대상', "#1d2b3a", 21)
stages = [
    ("blue", "① 세계별 학습 · core 하나씩", [
        "학습: 망 <i>f<sub>k</sub></i> (graph core는 feature matrix와 graph도)",
        "고정: 물리항 G(x) (계산값)",
        "목표: 위도 가중 MSE, 65채널, 하루 증분 단위",
        "rollout 1 → 4일 (K8은 1 → 8일) · AdamW 4e-4, cosine",
        "2012–15 학습 · 2016 검증 · CPU 32분 (graph 2시간 19분)"]),
    ("orange", "② cover 맞춤 · Kalman graph", [
        "학습: p<sub>0</sub>, a, Q = exp(N), g (세계 넷이면 4,950개)",
        "고정: 모든 core (--init-cores --freeze-cores)",
        "목표: 예측 세계 오차 + 0.5 × 세계들의 오차 + 오차 우도",
        "가중치 s는 공분산에서 계산 (기울기 없음)",
        "rollout 2 → 4 → 6 → 8일 · 600 iteration · CPU 16분"]),
    ("teal", "③ 혼합 · 학습 없음", [
        "고정: 모든 core (①의 결과를 그대로, ②와 별개)",
        "core마다 2016과 2017에 10일 자유 예측",
        "2016 오차 공분산 → BLUE (선행 × V 단계 × 채널)",
        "기후값 세계를 넣을 수 있음"]),
    ("ink", "④ 평가 · 2017 시험", [
        "IC 119개 · 선행 1–10일 · 65채널",
        "nRMSE · ACC · 활동도",
        "편향² + 정보 항 + 진폭 비용으로 오차 분해",
        "두 arm의 이득을 항별로 나눔"])]
for i, (kind, title, lines) in enumerate(stages):
    x = 42 + 489 * i
    box(x, 1100, 449, 170, kind, [("t2", title)] + [("b", l) for l in lines], left=True)
    if i < 3:
        arrow([(x + 451, 1185), (x + 487, 1185)], "gray")
text(42, 1290, "<b>두 가지 학습을 구분합니다.</b>&nbsp;&nbsp;&nbsp; core: 예보 오차로 망 <i>f<sub>k</sub></i>를 &nbsp; / &nbsp; "
     "Kalman graph: 세계들의 오차 크기와 상관(오차 우도)과 gain(예보 오차)으로", "#1d2b3a", 14)
text(42, 1318, "graph core의 cover(ring 등)는 ①과 ②를 한 번에 했습니다(--cores K, core 고정 없음). 어느 경우든 세계 사이 "
     "edge의 가중치 s와 C는 학습된 오차 공분산에서 계산됩니다.", "#5b6675", 12.5)

# ---------------------------------------------------------------- page
markers = "".join(
    f'<marker id="h-{k}" viewBox="0 0 10 10" refX="9.5" refY="5" markerWidth="10" markerHeight="10" '
    f'markerUnits="userSpaceOnUse" orient="auto"><path d="M0,0.8 L10,5 L0,9.2 z" fill="{v[1]}"/></marker>'
    for k, v in COL.items())
page = f"""<!doctype html><html lang="ko"><head><meta charset="utf-8"><title>학습 파이프라인</title><style>
body {{ margin: 0; background: #f7f9fc; }}
#c {{ position: relative; width: {W}px; height: {H}px; background: #f7f9fc; overflow: hidden;
      font-family: "Inter", "WenQuanYi Zen Hei", sans-serif; }}
svg {{ position: absolute; left: 0; top: 0; z-index: 0; }}
.box {{ position: absolute; z-index: 1; box-sizing: border-box; border: 1.6px solid; border-radius: 8px;
        display: flex; flex-direction: column; justify-content: center; align-items: center; text-align: center;
        padding: 6px 8px; line-height: 1.38; }}
.box.left {{ align-items: flex-start; justify-content: flex-start; text-align: left; padding: 16px 22px; line-height: 1.6; }}
.lab {{ position: absolute; z-index: 2; white-space: nowrap; line-height: 1.3; }}
.t {{ font-size: 14.5px; font-weight: 600; }}
.t2 {{ font-size: 16.5px; font-weight: 600; margin-bottom: 8px; }}
.b {{ font-size: 12.5px; }}
.s {{ font-size: 11.5px; opacity: 0.8; }}
.tag {{ font-size: 11px; opacity: 0.75; letter-spacing: 0.02em; }}
.chip {{ position: absolute; z-index: 2; width: 164px; height: 40px; box-sizing: border-box; border-radius: 20px;
         background: #fff; border: 1px solid #e4dcec; display: flex; align-items: center; padding: 0 12px;
         font-size: 12.5px; color: #1d2b3a; white-space: nowrap; }}
.dot {{ width: 11px; height: 11px; border-radius: 50%; margin-right: 8px; flex: none; }}
.cd {{ color: #5b6675; font-size: 11.5px; }}
sub, sup {{ font-size: 72%; line-height: 0; }}
</style></head><body><div id="c">
<svg width="{W}" height="{H}" viewBox="0 0 {W} {H}"><defs>{markers}</defs>{''.join(svg)}</svg>
{''.join(html)}
</div></body></html>"""
with open(os.path.join(HERE, "pipeline.html"), "w") as f:
    f.write(page)
js = f"""const {{ chromium }} = require('playwright');
(async () => {{
  const b = await chromium.launch();
  const p = await b.newPage({{ viewport: {{ width: {W}, height: {H} }}, deviceScaleFactor: 2 }});
  await p.goto('file://{os.path.join(HERE, "pipeline.html")}');
  await p.waitForTimeout(300);
  await p.locator('#c').screenshot({{ path: '{os.path.join(HERE, "pipeline.png")}' }});
  await b.close();
}})();"""
subprocess.run(["node", "-e", js], check=True)
print("wrote", os.path.join(HERE, "pipeline.png"))
