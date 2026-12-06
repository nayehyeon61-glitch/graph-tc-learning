"""Boxes, labels, arrows and small graphs on one HTML page, rendered to PNG with Playwright (node).

Layers, bottom to top: arrows and panel frames (SVG), boxes (HTML), graph nodes and edges (SVG), labels (HTML).
Coordinates are CSS px; the PNG is rendered at scale 2.
"""

import math
import os
import subprocess

COL = {  # fill, stroke, text
    "purple": ("#f4edf9", "#8a5cb8", "#6b4499"),
    "blue": ("#ebf3fc", "#3d70b2", "#2a5c9c"),
    "orange": ("#fff4e5", "#c57b27", "#a35d0c"),
    "strong": ("#fde6c6", "#c57b27", "#8a4d08"),
    "teal": ("#e9f6f4", "#23867f", "#17716b"),
    "rose": ("#fdeef0", "#c0475a", "#a3324a"),
    "ink": ("#ffffff", "#1d2b3a", "#1d2b3a"),
    "gray": ("#ffffff", "#7d8794", "#5b6675"),
    "frozen": ("#eef1f5", "#7d8794", "#3f4a57"),
}
WORLD = {"T": "#257de0", "T1": "#f47230", "N": "#00b894", "K8": "#f2a600", "G": "#ee7fac"}
INK, INK2 = "#1d2b3a", "#5b6675"

CSS = """
body { margin: 0; background: #f7f9fc; }
#c { position: relative; background: #f7f9fc; overflow: hidden; font-family: "Inter", "WenQuanYi Zen Hei", sans-serif; }
svg { position: absolute; left: 0; top: 0; }
.box { position: absolute; z-index: 1; box-sizing: border-box; border: 1.6px solid; border-radius: 8px;
       display: flex; flex-direction: column; justify-content: center; align-items: center; text-align: center;
       padding: 6px 8px; line-height: 1.38; }
.box.left { align-items: flex-start; justify-content: flex-start; text-align: left; padding: 16px 22px; line-height: 1.6; }
.lab { position: absolute; z-index: 3; white-space: nowrap; line-height: 1.3; }
.t { font-size: 14.5px; font-weight: 600; }
.t2 { font-size: 16.5px; font-weight: 600; margin-bottom: 8px; }
.b { font-size: 12.5px; }
.s { font-size: 11.5px; opacity: 0.8; }
.tag { font-size: 11px; opacity: 0.75; letter-spacing: 0.02em; }
.chip { position: absolute; z-index: 3; width: 164px; height: 40px; box-sizing: border-box; border-radius: 20px;
        background: #fff; border: 1px solid #e4dcec; display: flex; align-items: center; padding: 0 12px;
        font-size: 12.5px; color: #1d2b3a; white-space: nowrap; }
.dot { width: 11px; height: 11px; border-radius: 50%; margin-right: 8px; flex: none; }
.cd { color: #5b6675; font-size: 11.5px; }
sub, sup { font-size: 72%; line-height: 0; }
"""


class Fig:
    def __init__(self, W: int, H: int, title: str):
        self.W, self.H, self.title = W, H, title
        self.under, self.over, self.html = [], [], []

    def box(self, x, y, w, h, kind, lines, left=False, extra=""):
        fill, stroke, text = COL[kind]
        inner = "".join(f'<div class="{c}">{t}</div>' for c, t in lines)
        cls = "box left" if left else "box"
        self.html.append(f'<div class="{cls}" style="left:{x}px;top:{y}px;width:{w}px;height:{h}px;background:{fill};'
                         f'border-color:{stroke};color:{text};{extra}">{inner}</div>')

    def text(self, x, y, t, color=INK2, size=12, anchor="start", weight=400, extra=""):
        tx = {"start": "0", "middle": "-50%", "end": "-100%"}[anchor]
        self.html.append(f'<div class="lab" style="left:{x}px;top:{y}px;color:{color};font-size:{size}px;'
                         f'font-weight:{weight};transform:translateX({tx});{extra}">{t}</div>')

    def arrow(self, pts, kind="blue", style="solid", head=True, width=1.8):
        stroke = COL[kind][1]
        dash = {"solid": "", "dashed": 'stroke-dasharray="8 5"', "dotted": 'stroke-dasharray="2.2 4.2"'}[style]
        d = "M" + " L".join(f"{x},{y}" for x, y in pts)
        mk = f'marker-end="url(#h-{kind})"' if head else ""
        self.under.append(f'<path d="{d}" fill="none" stroke="{stroke}" stroke-width="{width}" {dash} {mk} '
                          f'stroke-linejoin="round"/>')

    def line(self, x1, y1, x2, y2, color="#dde3ea", width=1.2):
        self.under.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="{width}"/>')

    def frame(self, x, y, w, h, kind, fill="#ffffff"):
        """A panel: a frame under the graph that is drawn on it."""
        self.under.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" fill="{fill}" '
                          f'stroke="{COL[kind][1]}" stroke-width="1.6"/>')

    def node(self, x, y, r, color, label="", ink="#ffffff", size=11.5, ring="#ffffff", dash=False):
        extra = 'stroke-dasharray="3 3"' if dash else ""
        self.over.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{color}" stroke="{ring}" stroke-width="2" {extra}/>')
        if label:
            self.over.append(f'<text x="{x}" y="{y}" text-anchor="middle" dominant-baseline="central" fill="{ink}" '
                             f'font-size="{size}" font-weight="700" font-family="Inter, sans-serif">{label}</text>')

    def fat(self, p0, p1, w, color, bend=0.0, r0=0.0, r1=0.0, head=True):
        """A directed edge of width w from p0 to p1 (circles of radius r0, r1 there), bent sideways by ``bend``
        times its length, with an arrowhead that grows with the width."""
        (x0, y0), (x1, y1) = p0, p1
        L = math.hypot(x1 - x0, y1 - y0)
        ux, uy = (x1 - x0) / L, (y1 - y0) / L
        mx, my = (x0 + x1) / 2 - uy * bend * L, (y0 + y1) / 2 + ux * bend * L  # control point
        def toward(px, py, qx, qy, d):
            l = math.hypot(qx - px, qy - py)
            return px + (qx - px) / l * d, py + (qy - py) / l * d
        sx, sy = toward(x0, y0, mx, my, r0 + 2)
        ex, ey = toward(x1, y1, mx, my, r1 + 3)
        hl, hw = (2.0 * w + 6, 1.7 * w + 5) if head else (0, 0)
        tx, ty = ex - mx, ey - my
        tl = math.hypot(tx, ty)
        tx, ty = tx / tl, ty / tl
        bx, by = ex - tx * hl, ey - ty * hl  # base of the head
        self.over.append(f'<path d="M{sx:.1f},{sy:.1f} Q{mx:.1f},{my:.1f} {bx:.1f},{by:.1f}" fill="none" '
                         f'stroke="{color}" stroke-width="{w:.2f}" stroke-linecap="butt"/>')
        if head:
            nx, ny = -ty, tx
            pts = [(ex, ey), (bx + nx * hw / 2, by + ny * hw / 2), (bx - nx * hw / 2, by - ny * hw / 2)]
            self.over.append('<polygon points="' + " ".join(f"{a:.1f},{b:.1f}" for a, b in pts)
                             + f'" fill="{color}"/>')

    def render(self, html_path: str, png_path: str):
        markers = "".join(
            f'<marker id="h-{k}" viewBox="0 0 10 10" refX="9.5" refY="5" markerWidth="10" markerHeight="10" '
            f'markerUnits="userSpaceOnUse" orient="auto"><path d="M0,0.8 L10,5 L0,9.2 z" fill="{v[1]}"/></marker>'
            for k, v in COL.items())
        W, H = self.W, self.H
        page = (f'<!doctype html><html lang="ko"><head><meta charset="utf-8"><title>{self.title}</title>'
                f'<style>{CSS}</style></head><body><div id="c" style="width:{W}px;height:{H}px">'
                f'<svg width="{W}" height="{H}" viewBox="0 0 {W} {H}" style="z-index:0"><defs>{markers}</defs>'
                f'{"".join(self.under)}</svg>'
                + "".join(h for h in self.html if 'class="box' in h)
                + f'<svg width="{W}" height="{H}" viewBox="0 0 {W} {H}" style="z-index:2">{"".join(self.over)}</svg>'
                + "".join(h for h in self.html if 'class="box' not in h)
                + '</div></body></html>')
        with open(html_path, "w") as f:
            f.write(page)
        js = f"""const {{ chromium }} = require('playwright');
(async () => {{
  const b = await chromium.launch();
  const p = await b.newPage({{ viewport: {{ width: {W}, height: {H} }}, deviceScaleFactor: 2 }});
  await p.goto('file://{os.path.abspath(html_path)}');
  await p.waitForTimeout(300);
  await p.locator('#c').screenshot({{ path: '{os.path.abspath(png_path)}' }});
  await b.close();
}})();"""
        subprocess.run(["node", "-e", js], check=True)
        print("wrote", png_path)
