#!/usr/bin/env python3
"""Generate publication-quality dark-theme SVG charts for NemoChonk-Flash-422B Radiance v2.0.0."""

import html
from pathlib import Path
import xml.etree.ElementTree as ET

OUT_DIR = Path("/mnt/fast-storage/nemochonk-radiance/docs/charts")
OUT_DIR.mkdir(parents=True, exist_ok=True)

BG = "#0d1117"
CARD = "#161b22"
GRID = "#30363d"
TEXT = "#e6edf3"
MUTED = "#8b949e"
BLUE = "#58a6ff"
GREEN = "#3fb950"
AMBER = "#d29922"
PURPLE = "#bc8cff"
RED = "#f85149"
TEAL = "#39c5cf"

FONT = "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif"


def svg_header(w: int, h: int, title: str, subtitle: str) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" font-family="{FONT}">',
        f'  <rect width="{w}" height="{h}" rx="12" fill="{BG}"/>',
        f'  <rect x="16" y="16" width="{w-32}" height="{h-32}" rx="10" fill="{CARD}" stroke="{GRID}" stroke-width="1"/>',
        f'  <text x="42" y="54" fill="{TEXT}" font-size="22" font-weight="700">{html.escape(title)}</text>',
        f'  <text x="42" y="78" fill="{MUTED}" font-size="13">{html.escape(subtitle)}</text>',
    ]


def write_svg(name: str, lines: list[str]) -> Path:
    lines.append("</svg>")
    p = OUT_DIR / name
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    ET.parse(p)  # validate well-formed XML
    return p


def chart_decode_progression() -> Path:
    w, h = 980, 500
    s = svg_header(
        w,
        h,
        "NemoChonk-Flash-422B Decode Throughput Progression (Dual R9700 gfx1201)",
        "Stock v2.13.0 -> Pass 1 -> Pass 2 -> v1.0.0 -> v1.1.0 -> v2.0.0-p1 (16K) -> v2.0.0 (32K) | Higher is better",
    )

    stages = ["Stock\n(v2.13.0)", "Pass 1\n(p1)", "Pass 2\n(p2)", "v1.0.0\n(Pass 3)", "v1.1.0\n(Pass 4)", "v2.0.0-p1\n(16K)", "v2.0.0\n(32K)"]
    series = [
        ("c=1 Warm Med", [11.75, 18.57, 40.78, 47.70, 50.15, 49.21, 46.47], BLUE),
        ("c=1 Peak", [14.30, 18.98, 46.05, 49.25, 50.56, 51.78, 47.93], TEAL),
        ("c=2 Aggregate", [12.84, 17.30, 44.55, 45.62, 52.25, 49.11, 52.76], GREEN),
        ("114.5K Warm", [8.16, 12.10, 32.35, 32.67, 34.17, 32.71, 35.30], PURPLE),
    ]

    x0, y0, pw, ph = 86, 130, 840, 285
    ymax = 60.0

    # Grid lines
    for tick in range(0, 61, 10):
        ty = y0 + ph - (tick / ymax) * ph
        s.append(f'  <line x1="{x0}" y1="{ty:.1f}" x2="{x0+pw}" y2="{ty:.1f}" stroke="{GRID}" stroke-width="1"/>')
        s.append(f'  <text x="{x0-12}" y="{ty+4:.1f}" fill="{MUTED}" font-size="12" text-anchor="end">{tick}</text>')

    s.append(f'  <text x="34" y="{y0+ph/2:.1f}" fill="{MUTED}" font-size="12" text-anchor="middle" transform="rotate(-90 34 {y0+ph/2:.1f})">tok/s</text>')

    # 2x goal line (23.50 tok/s)
    gy = y0 + ph - (23.50 / ymax) * ph
    s.append(f'  <line x1="{x0}" y1="{gy:.1f}" x2="{x0+pw}" y2="{gy:.1f}" stroke="{AMBER}" stroke-width="1.8" stroke-dasharray="7,5"/>')
    s.append(f'  <rect x="{x0+8}" y="{gy-24:.1f}" width="196" height="19" rx="4" fill="{BG}" stroke="{AMBER}" stroke-width="0.9"/>')
    s.append(f'  <text x="{x0+16}" y="{gy-11:.1f}" fill="{AMBER}" font-size="11" font-weight="600">2.0x Target: 23.50 tok/s (+100%)</text>')

    # Grouped bars
    group_w = pw / len(stages)
    bar_w = 22
    gap = 3
    total_bars_w = len(series) * bar_w + (len(series) - 1) * gap

    for gi, stage in enumerate(stages):
        gx = x0 + gi * group_w + (group_w - total_bars_w) / 2
        for si, (label, vals, color) in enumerate(series):
            val = vals[gi]
            bh = (val / ymax) * ph
            bx = gx + si * (bar_w + gap)
            by = y0 + ph - bh
            s.append(f'  <rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w}" height="{bh:.1f}" rx="4" fill="{color}" opacity="0.93"/>')
            s.append(f'  <text x="{bx+bar_w/2:.1f}" y="{by-5:.1f}" fill="{TEXT}" font-size="9.5" font-weight="600" text-anchor="middle">{val:.1f}</text>')
        l1, l2 = stage.split("\n")
        cx = x0 + gi * group_w + group_w / 2
        s.append(f'  <text x="{cx:.1f}" y="{y0+ph+24}" fill="{TEXT}" font-size="12" font-weight="600" text-anchor="middle">{l1}</text>')
        s.append(f'  <text x="{cx:.1f}" y="{y0+ph+41}" fill="{MUTED}" font-size="10.5" text-anchor="middle">{l2}</text>')

    # Callout badge on v2.0.0
    s.append(f'  <rect x="650" y="96" width="280" height="24" rx="6" fill="#1f3a29" stroke="{GREEN}" stroke-width="1"/>')
    s.append(f'  <text x="790" y="112" fill="{GREEN}" font-size="12" font-weight="700" text-anchor="middle">v2.0.0: 4.11x c=2 | 4.33x 114.5K</text>')

    # Legend
    lx = 86
    for label, _, color in series:
        s.append(f'  <rect x="{lx}" y="462" width="12" height="12" rx="3" fill="{color}"/>')
        s.append(f'  <text x="{lx+18}" y="472" fill="{TEXT}" font-size="12">{label}</text>')
        lx += 165

    return write_svg("decode_progression.svg", s)


def chart_agentic_progression() -> Path:
    w, h = 980, 440
    s = svg_header(
        w,
        h,
        "Hermes Agentic 8-Turn Workload (50K -> 64K Context, 23 Tools)",
        "End-to-end wall time (left, lower is better) and warm decode throughput (right, higher is better)",
    )

    stages = ["Stock", "Pass 1", "Pass 2", "v1.0.0", "v1.1.0", "v2.0.0"]
    wall_s = [298.72, 207.36, 144.48, 141.73, 135.52, 123.86]
    warm_med = [11.55, 19.00, 42.73, 41.36, 46.70, 43.93]
    warm_pk = [13.37, 21.10, 53.00, 47.51, 48.25, 52.55]

    # Left panel: Wall time
    lx0, ly0, pw, ph = 84, 128, 360, 230
    ymax_w = 340.0
    s.append(f'  <text x="{lx0+pw/2}" y="112" fill="{TEXT}" font-size="14" font-weight="700" text-anchor="middle">Total 8-Turn Wall Time (s, lower is better)</text>')
    for tick in [0, 100, 200, 300]:
        ty = ly0 + ph - (tick / ymax_w) * ph
        s.append(f'  <line x1="{lx0}" y1="{ty:.1f}" x2="{lx0+pw}" y2="{ty:.1f}" stroke="{GRID}" stroke-width="1"/>')
        s.append(f'  <text x="{lx0-10}" y="{ty+4:.1f}" fill="{MUTED}" font-size="11" text-anchor="end">{tick}s</text>')

    gw = pw / len(stages)
    bw = 38
    wall_colors = [RED, AMBER, TEAL, BLUE, PURPLE, GREEN]
    for i, val in enumerate(wall_s):
        bh = (val / ymax_w) * ph
        bx = lx0 + i * gw + (gw - bw) / 2
        by = ly0 + ph - bh
        s.append(f'  <rect x="{bx:.1f}" y="{by:.1f}" width="{bw}" height="{bh:.1f}" rx="5" fill="{wall_colors[i]}" opacity="0.92"/>')
        s.append(f'  <text x="{bx+bw/2:.1f}" y="{by-7:.1f}" fill="{TEXT}" font-size="11.5" font-weight="700" text-anchor="middle">{val:.1f}s</text>')
        cx = lx0 + i * gw + gw / 2
        parts = stages[i].split("\n")
        s.append(f'  <text x="{cx:.1f}" y="{ly0+ph+22}" fill="{TEXT}" font-size="12" font-weight="600" text-anchor="middle">{parts[0]}</text>')
        if len(parts) > 1:
            s.append(f'  <text x="{cx:.1f}" y="{ly0+ph+38}" fill="{MUTED}" font-size="11" text-anchor="middle">{parts[1]}</text>')
    s.append(f'  <text x="{lx0+pw/2}" y="406" fill="{GREEN}" font-size="12" font-weight="600" text-anchor="middle">-58.5% wall time vs stock (2.41x faster)</text>')

    # Right panel: Warm decode median & peak
    rx0, ry0 = 556, 128
    ymax_d = 60.0
    s.append(f'  <text x="{rx0+pw/2}" y="112" fill="{TEXT}" font-size="14" font-weight="700" text-anchor="middle">Warm Turns (T1-T7) Decode (tok/s, higher is better)</text>')
    for tick in [0, 15, 30, 45, 60]:
        ty = ry0 + ph - (tick / ymax_d) * ph
        s.append(f'  <line x1="{rx0}" y1="{ty:.1f}" x2="{rx0+pw}" y2="{ty:.1f}" stroke="{GRID}" stroke-width="1"/>')
        s.append(f'  <text x="{rx0-10}" y="{ty+4:.1f}" fill="{MUTED}" font-size="11" text-anchor="end">{tick}</text>')

    bw2 = 26
    gap2 = 4
    for i in range(len(stages)):
        gx = rx0 + i * gw + (gw - (2 * bw2 + gap2)) / 2
        for j, (val, col) in enumerate([(warm_med[i], BLUE), (warm_pk[i], PURPLE)]):
            bh = (val / ymax_d) * ph
            bx = gx + j * (bw2 + gap2)
            by = ry0 + ph - bh
            s.append(f'  <rect x="{bx:.1f}" y="{by:.1f}" width="{bw2}" height="{bh:.1f}" rx="4" fill="{col}" opacity="0.93"/>')
            s.append(f'  <text x="{bx+bw2/2:.1f}" y="{by-6:.1f}" fill="{TEXT}" font-size="11" font-weight="600" text-anchor="middle">{val:.1f}</text>')
        cx = rx0 + i * gw + gw / 2
        parts = stages[i].split("\n")
        s.append(f'  <text x="{cx:.1f}" y="{ry0+ph+22}" fill="{TEXT}" font-size="12" font-weight="600" text-anchor="middle">{parts[0]}</text>')
        if len(parts) > 1:
            s.append(f'  <text x="{cx:.1f}" y="{ry0+ph+38}" fill="{MUTED}" font-size="11" text-anchor="middle">{parts[1]}</text>')

    s.append(f'  <rect x="618" y="395" width="11" height="11" rx="2" fill="{BLUE}"/>')
    s.append(f'  <text x="634" y="405" fill="{TEXT}" font-size="12">Warm Median</text>')
    s.append(f'  <rect x="748" y="395" width="11" height="11" rx="2" fill="{PURPLE}"/>')
    s.append(f'  <text x="764" y="405" fill="{TEXT}" font-size="12">Warm Peak</text>')

    return write_svg("agentic_progression.svg", s)


def chart_pass3_ab_vram() -> Path:
    w, h = 980, 470
    s = svg_header(
        w,
        h,
        "Pass 3 A/B Matrix: Decode Speed, 19K Prefill & VRAM Expert Residency",
        "Balancing max-num-seqs, queue-reserve, balanced MTP placement & batch size (p3_s2_q1_bal_32k rejected: VRAM overflow)",
    )

    cfgs = [
        ("p3_base_s4_8k", "s4 / q1 / 8K", 45.08, 871.1, 4.67, False),
        ("p3_s2_q1_8k", "s2 / q1 / 8K", 44.19, 873.3, 9.46, False),
        ("p3_s2_q1_bal_8k", "s2 / bal / 8K ★", 47.70, 875.5, 9.46, True),
        ("p3_s2_q1_bal_16k", "s2 / bal / 16K", 42.83, 1258.0, 5.18, False),
        ("p3_best_sfx", "winner + sfx:on", 46.45, None, 9.46, False),
    ]

    # Top-to-bottom horizontal 3-column bar table
    y_start = 132
    row_h = 60

    s.append(f'  <text x="42" y="114" fill="{MUTED}" font-size="12" font-weight="700">CONFIG</text>')
    s.append(f'  <text x="235" y="114" fill="{MUTED}" font-size="12" font-weight="700">WARM DECODE (tok/s)</text>')
    s.append(f'  <text x="510" y="114" fill="{MUTED}" font-size="12" font-weight="700">19K PREFILL (tok/s)</text>')
    s.append(f'  <text x="765" y="114" fill="{MUTED}" font-size="12" font-weight="700">VRAM EXPERTS (GiB/card)</text>')

    for idx, (name, sub, dec, pf, exp_g, is_win) in enumerate(cfgs):
        y = y_start + idx * row_h
        if is_win:
            s.append(f'  <rect x="30" y="{y-16}" width="920" height="50" rx="8" fill="#172b20" stroke="{GREEN}" stroke-width="1.3"/>')
        else:
            s.append(f'  <line x1="34" y1="{y+34}" x2="946" y2="{y+34}" stroke="{GRID}" stroke-width="0.8"/>')

        s.append(f'  <text x="42" y="{y+4}" fill="{GREEN if is_win else TEXT}" font-size="13" font-weight="700">{name}</text>')
        s.append(f'  <text x="42" y="{y+20}" fill="{MUTED}" font-size="11">{sub}</text>')

        # Warm decode bar (max 52)
        dw = (dec / 52.0) * 190
        s.append(f'  <rect x="235" y="{y-4}" width="190" height="20" rx="4" fill="{BG}"/>')
        s.append(f'  <rect x="235" y="{y-4}" width="{dw:.1f}" height="20" rx="4" fill="{GREEN if is_win else BLUE}"/>')
        s.append(f'  <text x="433" y="{y+11}" fill="{TEXT}" font-size="12" font-weight="700">{dec:.2f}</text>')

        # 19K prefill bar (max 1400)
        if pf is not None:
            pw = (pf / 1400.0) * 170
            s.append(f'  <rect x="510" y="{y-4}" width="170" height="20" rx="4" fill="{BG}"/>')
            s.append(f'  <rect x="510" y="{y-4}" width="{pw:.1f}" height="20" rx="4" fill="{PURPLE}"/>')
            s.append(f'  <text x="688" y="{y+11}" fill="{TEXT}" font-size="12" font-weight="700">{pf:.0f}</text>')
        else:
            s.append(f'  <text x="510" y="{y+11}" fill="{MUTED}" font-size="11" font-style="italic">not run (decode-only)</text>')

        # VRAM experts bar (max 11 GiB)
        ew = (exp_g / 11.0) * 125
        s.append(f'  <rect x="765" y="{y-4}" width="125" height="20" rx="4" fill="{BG}"/>')
        s.append(f'  <rect x="765" y="{y-4}" width="{ew:.1f}" height="20" rx="4" fill="{TEAL}"/>')
        s.append(f'  <text x="898" y="{y+11}" fill="{TEXT}" font-size="12" font-weight="700">{exp_g:.2f}</text>')

    s.append(f'  <text x="42" y="438" fill="{MUTED}" font-size="11.5">Winner doubles VRAM expert pool (4.67 -&gt; 9.46 GiB/card, 2.03x) via max-num-seqs=2 + balanced MTP placement (mtp=2.537 tok/step).</text>')
    return write_svg("pass3_ab_vram_tradeoff.svg", s)


def chart_gpu_profile_skew() -> Path:
    w, h = 980, 420
    s = svg_header(
        w,
        h,
        "Dual-Rank GPU Profile & CPU-TAIL Balance: Pass 1 vs Pass 3 (v1.0.0)",
        "Fixing kCtMaxPools=4 Rank-0 truncation collapsed ar_gather stall from 58.0% to 7.2% (0.67% cross-rank skew)",
    )

    # Stacked horizontal bars: Pass 1 (conceptual known stall + other), Pass 3 Rank 0, Pass 3 Rank 1
    rows = [
        ("Pass 1 (Rank 0, broken)", "kCtMaxPools=4 truncated Rank 0", [("ar_gather stall", 58.0, RED), ("Compute / Other", 42.0, "#484f58")]),
        ("Pass 3 Rank 0 (12,515.3 ms)", "CPU-TAIL: 1,062.0 us/layer (8 ext)", [
            ("gemm_nt_q", 34.86, BLUE),
            ("moe_gemm_q*", 31.39, TEAL),
            ("ar_gather", 7.22, AMBER),
            ("ar_wres", 6.62, PURPLE),
            ("logits", 4.90, GREEN),
            ("other", 15.01, "#484f58"),
        ]),
        ("Pass 3 Rank 1 (12,600.1 ms)", "CPU-TAIL: 1,061.9 us/layer (2 ext)", [
            ("gemm_nt_q", 34.58, BLUE),
            ("moe_gemm_q*", 31.16, TEAL),
            ("ar_gather", 7.18, AMBER),
            ("ar_wres", 7.30, PURPLE),
            ("logits", 4.86, GREEN),
            ("other", 14.92, "#484f58"),
        ]),
    ]

    bx0, bw = 270, 650
    for i, (title, sub, segs) in enumerate(rows):
        y = 132 + i * 78
        s.append(f'  <text x="42" y="{y+14}" fill="{TEXT}" font-size="13" font-weight="700">{title}</text>')
        s.append(f'  <text x="42" y="{y+31}" fill="{MUTED}" font-size="11">{sub}</text>')

        cx = bx0
        for lbl, pct, col in segs:
            sw = (pct / 100.0) * bw
            s.append(f'  <rect x="{cx:.1f}" y="{y}" width="{max(sw-1, 1):.1f}" height="38" rx="4" fill="{col}" opacity="0.93"/>')
            if sw >= 48:
                s.append(f'  <text x="{cx+sw/2:.1f}" y="{y+23}" fill="{BG if col in (TEAL, AMBER, GREEN) else TEXT}" font-size="11.5" font-weight="700" text-anchor="middle">{pct:.1f}%</text>')
            cx += sw

    # Legend
    legend = [
        ("gemm_nt_q", BLUE),
        ("moe_gemm_q + relu2_fp8", TEAL),
        ("ar_gather_rmsnorm", AMBER),
        ("ar_wres_write_read", PURPLE),
        ("logits_gemm", GREEN),
        ("ar_gather stall (P1)", RED),
        ("other ops", "#484f58"),
    ]
    lx, ly = 42, 368
    for i, (lbl, col) in enumerate(legend):
        if i == 4:
            lx = 42
            ly = 390
        s.append(f'  <rect x="{lx}" y="{ly-10}" width="11" height="11" rx="2" fill="{col}"/>')
        s.append(f'  <text x="{lx+16}" y="{ly}" fill="{TEXT}" font-size="11.5">{lbl}</text>')
        lx += 205 if i < 4 else 160

    s.append(f'  <rect x="740" y="362" width="180" height="32" rx="6" fill="#172b20" stroke="{GREEN}" stroke-width="1"/>')
    s.append(f'  <text x="830" y="382" fill="{GREEN}" font-size="12.5" font-weight="700" text-anchor="middle">Rank Skew: 0.67%</text>')
    return write_svg("gpu_profile_skew.svg", s)


def chart_prefill_progression() -> Path:
    w, h = 980, 460
    s = svg_header(
        w,
        h,
        "Cold Prefill Throughput by Context Length: v1.1.0 vs v2.0.0-p1 vs v2.0.0",
        "Dual R9700 gfx1201 TP=2 | v2.0.0 (p2_32k_p4096_s85): +17.7% to +28.3% faster cold prefill across 8K-130K | Higher is better",
    )

    ctxs = ["1.1K", "8.4K", "19.6K", "33.9K", "67.7K", "130.1K"]
    series = [
        ("v1.1.0 (16K, p2048)", [209.5, 798.3, 1084.3, 1347.7, 1364.7, 1510.6], BLUE),
        ("v2.0.0-p1 (16K, p2048)", [223.8, 795.2, 1049.2, 1343.4, 1440.1, 1510.4], PURPLE),
        ("v2.0.0 (32K, p4096, s85)", [218.7, 969.4, 1288.3, 1585.6, 1751.1, 1873.4], GREEN),
    ]

    x0, y0, pw, ph = 86, 126, 840, 260
    ymax = 2100.0
    for tick in [0, 500, 1000, 1500, 2000]:
        ty = y0 + ph - (tick / ymax) * ph
        s.append(f'  <line x1="{x0}" y1="{ty:.1f}" x2="{x0+pw}" y2="{ty:.1f}" stroke="{GRID}" stroke-width="1"/>')
        s.append(f'  <text x="{x0-12}" y="{ty+4:.1f}" fill="{MUTED}" font-size="12" text-anchor="end">{tick}</text>')
    s.append(f'  <text x="34" y="{y0+ph/2:.1f}" fill="{MUTED}" font-size="12" text-anchor="middle" transform="rotate(-90 34 {y0+ph/2:.1f})">tok/s</text>')

    gw = pw / len(ctxs)
    bw = 30
    gap = 6
    tbw = len(series) * bw + (len(series) - 1) * gap
    for gi, ctx in enumerate(ctxs):
        gx = x0 + gi * gw + (gw - tbw) / 2
        for si, (_, vals, color) in enumerate(series):
            val = vals[gi]
            bh = (val / ymax) * ph
            bx = gx + si * (bw + gap)
            by = y0 + ph - bh
            s.append(f'  <rect x="{bx:.1f}" y="{by:.1f}" width="{bw}" height="{bh:.1f}" rx="4" fill="{color}" opacity="0.93"/>')
            s.append(f'  <text x="{bx+bw/2:.1f}" y="{by-5:.1f}" fill="{TEXT}" font-size="9.5" font-weight="600" text-anchor="middle">{val:.0f}</text>')
        cx = x0 + gi * gw + gw / 2
        s.append(f'  <text x="{cx:.1f}" y="{y0+ph+24}" fill="{TEXT}" font-size="13" font-weight="600" text-anchor="middle">{ctx}</text>')

    s.append(f'  <rect x="640" y="94" width="290" height="24" rx="6" fill="#172b20" stroke="{GREEN}" stroke-width="1"/>')
    s.append(f'  <text x="785" y="110" fill="{GREEN}" font-size="12" font-weight="700" text-anchor="middle">130K: 86.11s -&gt; 69.44s (+24.0%)</text>')

    lx = 86
    for label, _, color in series:
        s.append(f'  <rect x="{lx}" y="426" width="12" height="12" rx="3" fill="{color}"/>')
        s.append(f'  <text x="{lx+18}" y="436" fill="{TEXT}" font-size="12">{label}</text>')
        lx += 245

    return write_svg("prefill_progression.svg", s)


if __name__ == "__main__":
    paths = [
        chart_decode_progression(),
        chart_agentic_progression(),
        chart_prefill_progression(),
        chart_pass3_ab_vram(),
        chart_gpu_profile_skew(),
    ]
    for p in paths:
        print(f"OK: {p} ({p.stat().st_size} bytes)")
