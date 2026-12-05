#!/usr/bin/env python3
"""Generate a compact SVG figure (precision@K, strategies A vs B) from the
committed evidence table results/metrics_table.csv.

Rationale (D-021): the full matplotlib figure set (fig1..fig5, PNG+SVG) is a
local artifact regenerable via scripts/run_analysis.py (deterministic, seed=42).
This script emits ONE compact, text-only SVG (~5 KB) that carries the decisive
decision-centric comparison into the repository, byte-verified against the
committed metrics_table.csv.
"""
from __future__ import annotations

import csv
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
TABLE = REPO / "results" / "metrics_table.csv"
OUT_SVG = REPO / "figures" / "fig_patk_ab.svg"

W, H = 640, 400
ML, MR, MT, MB = 64, 16, 40, 52
PW, PH = W - ML - MR, H - MT - MB
Y_MAX = 1.0


def y_px(v: float) -> float:
    return MT + PH * (1.0 - v / Y_MAX)


def fmt(v: float) -> str:
    return f"{v:.2f}".rstrip("0").rstrip(".") if v != int(v) else str(int(v))


def main() -> None:
    rows = {}
    with TABLE.open() as fh:
        for r in csv.DictReader(fh):
            if r["arm"] == "tm":
                rows[r["key"]] = (float(r["point"]), float(r["ci_lo"]), float(r["ci_hi"]))

    ks = [5, 10, 20]
    prev_point, prev_lo, prev_hi = rows["prevalence"]
    p = f"Prevalence (stabilizing): {prev_point:.1%}  [BCa 95% CI {prev_lo:.1%}-{prev_hi:.1%}]"

    s: list[str] = []
    s.append('<?xml version="1.0" encoding="utf-8"?>')
    s.append(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
             f'viewBox="0 0 {W} {H}" font-family="sans-serif">')
    s.append(f'  <rect width="{W}" height="{H}" fill="white"/>')
    s.append(f'  <text x="{W / 2}" y="22" text-anchor="middle" font-size="15" '
             f'font-weight="bold">ThermoMPNN top-K precision on unseen proteins (test, n=337)</text>')
    # gridlines + y ticks
    for t in (0.0, 0.25, 0.5, 0.75, 1.0):
        yy = y_px(t)
        s.append(f'  <line x1="{ML}" y1="{yy:.1f}" x2="{W - MR}" y2="{yy:.1f}" '
                 f'stroke="#cccccc" stroke-width="1"/>')
        s.append(f'  <text x="{ML - 8}" y="{yy + 4:.1f}" text-anchor="end" '
                 f'font-size="11">{fmt(t)}</text>')
    s.append(f'  <line x1="{ML}" y1="{y_px(0)}" x2="{W - MR}" y2="{y_px(0)}" '
             f'stroke="black" stroke-width="1"/>')

    bw, gap, inner = 46, 150, 12  # bar width, group spacing, inner gap
    colors = {"A": "#4C72B0", "B": "#DD8452"}
    for gi, k in enumerate(ks):
        gx = ML + 30 + gi * gap
        for bi, strat in enumerate("AB"):
            pt, lo, hi = rows[f"P@{k}_{strat}"]
            x0 = gx + bi * (bw + inner)
            hh = PH * pt / Y_MAX
            s.append(f'  <rect x="{x0}" y="{y_px(pt):.1f}" width="{bw}" '
                     f'height="{hh:.1f}" fill="{colors[strat]}"/>')
            xc = x0 + bw / 2
            # bootstrap BCa 95% CI whisker
            s.append(f'  <line x1="{xc:.1f}" y1="{y_px(lo):.1f}" x2="{xc:.1f}" '
                     f'y2="{y_px(hi):.1f}" stroke="black" stroke-width="1.4"/>')
            s.append(f'  <line x1="{xc - 6:.1f}" y1="{y_px(lo):.1f}" x2="{xc + 6:.1f}" '
                     f'y2="{y_px(lo):.1f}" stroke="black" stroke-width="1.4"/>')
            s.append(f'  <line x1="{xc - 6:.1f}" y1="{y_px(hi):.1f}" x2="{xc + 6:.1f}" '
                     f'y2="{y_px(hi):.1f}" stroke="black" stroke-width="1.4"/>')
            s.append(f'  <text x="{xc:.1f}" y="{y_px(pt) - 6:.1f}" text-anchor="middle" '
                     f'font-size="11" font-weight="bold">{pt:.2f}</text>')
        s.append(f'  <text x="{gx + bw + inner / 2:.1f}" y="{H - MB + 22}" '
                 f'text-anchor="middle" font-size="12">K = {k}</text>')

    # legend
    lx = ML + 24
    s.append(f'  <rect x="{lx}" y="{H - MB + 40}" width="12" height="12" fill="{colors["A"]}"/>')
    s.append(f'  <text x="{lx + 16}" y="{H - MB + 50}" font-size="11">A: rank by prediction</text>')
    s.append(f'  <rect x="{lx + 170}" y="{H - MB + 40}" width="12" height="12" fill="{colors["B"]}"/>')
    s.append(f'  <text x="{lx + 186}" y="{H - MB + 50}" font-size="11">B: uncertainty-aware (z-LCB)</text>')
    s.append(f'  <text x="{lx + 390}" y="{H - MB + 50}" font-size="11">'
             f'C (conformal abstention): coverage = 0 (all 337 abstained)</text>')
    s.append(f'  <text x="{W / 2}" y="{H - 10}" text-anchor="middle" font-size="10" '
             f'fill="#555555">{p} | whiskers: protein-level BCa 95% CI, 10000 resamples</text>')
    s.append('</svg>')

    OUT_SVG.parent.mkdir(parents=True, exist_ok=True)
    OUT_SVG.write_text("\n".join(s) + "\n", encoding="utf-8")
    print(f"wrote {OUT_SVG} ({OUT_SVG.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
