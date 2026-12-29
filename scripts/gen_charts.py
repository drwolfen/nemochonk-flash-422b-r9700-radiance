#!/usr/bin/env python3
"""Generate publication-quality dark-theme SVG charts for NemoChonk-Flash-422B Radiance v2.5.0."""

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
GRAY = "#484f58"

FONT = "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif"


def svg_header(w: int, h: int, title: str, subtitle: str) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" font-family="{FONT}">',
        f'  <rect width="{w}" height="{h}" rx="12" fill="{BG}"/>',
        f'  <rect x="16" y="16" width="{w-32}" height="{h-32}" rx="10" fill="{CARD}" stroke="{GRID}" stroke-width="1"/>',
        f'  <text x="42" y="54" fill="{TEXT}" font-size="21" font-weight="700">{html.escape(title)}</text>',
        f'  <text x="42" y="77" fill="{MUTED}" font-size="12.2">{html.escape(subtitle)}</text>',
    ]


def write_svg(name: str, lines: list[str]) -> Path:
    lines.append("</svg>")
    p = OUT_DIR / name
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    ET.parse(p)  # validate well-formed XML
    return p


def chart_decode_progression() -> Path:
    w, h = 1120, 540
    s = svg_header(
        w,
        h,
        "NemoChonk-Flash-422B Decode Throughput Progression (Dual R9700 gfx1201)",
        "Stock v2.13.0 -> ... -> v2.4.0 -> v2.5.0* (b423831e backports; Track-4 GPU verification pending) | Higher is better ↑",
    )

    stages = [
        ("Stock", "(v2.13.0)"),
        ("Pass 1", "(p1)"),
        ("Pass 2", "(p2)"),
        ("v1.0.0", "(Pass 3)"),
        ("v1.1.0", "(s4097§)"),
        ("v2.0.0", "(32K)"),
        ("v2.1.0", "(32K)"),
        ("v2.2.0", "(32K)"),
        ("v2.3.0", "(32K)"),
        ("v2.4.0", "(32K/8K†)"),
        ("v2.5.0*", "(Track-4)"),
    ]
    series = [
        ("c=1 Warm Med", [11.75, 18.57, 40.78, 47.70, 50.15, 46.47, 48.56, 54.81, 58.03, 66.10], BLUE),
        ("c=1 Peak", [14.30, 18.98, 46.05, 49.25, 50.56, 47.93, 49.04, 56.40, 62.20, 66.76], TEAL),
        ("c=2 Aggregate", [12.84, 17.30, 44.55, 45.62, 52.25, 52.76, 61.19, 68.05, 66.51, 79.97], GREEN),
        ("114.5K Warm", [8.16, 12.10, 32.35, 32.67, 34.17, 35.30, 39.44, 44.34, 45.68, 56.27], PURPLE),
    ]

    x0, y0, pw, ph = 86, 134, 982, 285
    ymax = 90.0

    for tick in range(0, 91, 10):
        ty = y0 + ph - (tick / ymax) * ph
        s.append(f'  <line x1="{x0}" y1="{ty:.1f}" x2="{x0+pw}" y2="{ty:.1f}" stroke="{GRID}" stroke-width="1"/>')
        s.append(f'  <text x="{x0-12}" y="{ty+4:.1f}" fill="{MUTED}" font-size="12" text-anchor="end">{tick}</text>')

    s.append(f'  <text x="34" y="{y0+ph/2:.1f}" fill="{MUTED}" font-size="12" text-anchor="middle" transform="rotate(-90 34 {y0+ph/2:.1f})">tok/s</text>')

    # 2x goal line (23.50 tok/s)
    gy = y0 + ph - (23.50 / ymax) * ph
    s.append(f'  <line x1="{x0}" y1="{gy:.1f}" x2="{x0+pw}" y2="{gy:.1f}" stroke="{AMBER}" stroke-width="1.8" stroke-dasharray="7,5"/>')
    s.append(f'  <rect x="{x0+8}" y="{gy-24:.1f}" width="204" height="19" rx="4" fill="{BG}" stroke="{AMBER}" stroke-width="0.9"/>')
    s.append(f'  <text x="{x0+16}" y="{gy-11:.1f}" fill="{AMBER}" font-size="11" font-weight="600">2.0x Target: 23.50 tok/s (+100%)</text>')

    group_w = pw / len(stages)
    bar_w = 16.5
    gap = 2.4
    total_bars_w = len(series) * bar_w + (len(series) - 1) * gap

    for gi, (l1, l2) in enumerate(stages):
        gx = x0 + gi * group_w + (group_w - total_bars_w) / 2
        cx = x0 + gi * group_w + group_w / 2
        if l1 == "v2.4.0":
            s.append(f'  <rect x="{x0+gi*group_w+4:.1f}" y="{y0-6}" width="{group_w-8:.1f}" height="{ph+10}" rx="6" fill="#172b20" opacity="0.45"/>')
        elif l1 == "v2.5.0*":
            s.append(f'  <rect x="{x0+gi*group_w+6:.1f}" y="{y0+16}" width="{group_w-12:.1f}" height="{ph-18}" rx="6" fill="#211d12" stroke="{AMBER}" stroke-width="1.2" stroke-dasharray="5,4" opacity="0.88"/>')
            s.append(f'  <text x="{cx:.1f}" y="{y0+ph/2-18:.1f}" fill="{AMBER}" font-size="10.2" font-weight="700" text-anchor="middle">Track-4</text>')
            s.append(f'  <text x="{cx:.1f}" y="{y0+ph/2-2:.1f}" fill="{TEXT}" font-size="9.4" font-weight="600" text-anchor="middle">GPU</text>')
            s.append(f'  <text x="{cx:.1f}" y="{y0+ph/2+12:.1f}" fill="{TEXT}" font-size="9.4" font-weight="600" text-anchor="middle">pending</text>')
            s.append(f'  <text x="{cx:.1f}" y="{y0+ph/2+32:.1f}" fill="{MUTED}" font-size="8.4" text-anchor="middle">(no fake</text>')
            s.append(f'  <text x="{cx:.1f}" y="{y0+ph/2+44:.1f}" fill="{MUTED}" font-size="8.4" text-anchor="middle">tok/s)</text>')
            s.append(f'  <text x="{cx:.1f}" y="{y0+ph+24}" fill="{AMBER}" font-size="11.8" font-weight="700" text-anchor="middle">{html.escape(l1)}</text>')
            s.append(f'  <text x="{cx:.1f}" y="{y0+ph+41}" fill="{MUTED}" font-size="10.0" text-anchor="middle">{html.escape(l2)}</text>')
            continue

        for si, (_, vals, color) in enumerate(series):
            val = vals[gi]
            bh = (val / ymax) * ph
            bx = gx + si * (bar_w + gap)
            by = y0 + ph - bh
            s.append(f'  <rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" rx="3.5" fill="{color}" opacity="0.93"/>')
            s.append(f'  <text x="{bx+bar_w/2:.1f}" y="{by-4:.1f}" fill="{TEXT}" font-size="7.8" font-weight="600" text-anchor="middle">{val:.1f}</text>')
        s.append(f'  <text x="{cx:.1f}" y="{y0+ph+24}" fill="{GREEN if l1 == "v2.4.0" else TEXT}" font-size="11.8" font-weight="700" text-anchor="middle">{html.escape(l1)}</text>')
        s.append(f'  <text x="{cx:.1f}" y="{y0+ph+41}" fill="{MUTED}" font-size="10.0" text-anchor="middle">{html.escape(l2)}</text>')

    # Callout badge
    s.append(f'  <rect x="492" y="96" width="576" height="24" rx="6" fill="#172b20" stroke="{GREEN}" stroke-width="1"/>')
    s.append(f'  <text x="780" y="112" fill="{GREEN}" font-size="11.2" font-weight="700" text-anchor="middle">v2.4.0 active: 5.63x c=1 (66.1/68.7†) | 6.23x c=2 (80.0) | 6.90x 114.5K (56.3)</text>')

    # Legend
    lx = 86
    for label, _, color in series:
        s.append(f'  <rect x="{lx}" y="468" width="12" height="12" rx="3" fill="{color}"/>')
        s.append(f'  <text x="{lx+18}" y="478" fill="{TEXT}" font-size="11.5">{html.escape(label)}</text>')
        lx += 145

    s.append(f'  <text x="1068" y="478" fill="{MUTED}" font-size="10.0" text-anchor="end">§v1.1 s2049 46.6/50.8 | †v2.4 probe 68.7/69.1 (powersave)</text>')
    s.append(f'  <text x="86" y="504" fill="{AMBER}" font-size="10.1">*v2.5.0 (b423831e): RADIANCE_THINK_MAX_FRAC=0.75, !staging_ ct_on()/ct_post(), kMaxMasks=4096 + allow_trigger, QwenVL VisionCache | 8/8 CTests, 243/243 Rust | Track-4 pending</text>')
    return write_svg("decode_progression.svg", s)


def chart_prefill_progression() -> Path:
    w, h = 1000, 506
    s = svg_header(
        w,
        h,
        "Cold Prefill Throughput by Context Length: v1.1.0 -> v2.4.0 (v2.5.0* Pending)",
        "Dual R9700 gfx1201 TP=2 | v2.4.0 baseline: 33.9K +9.1%, 67.7K +10.7%, 130K 2,149 (+12.0%) ↑ | v2.5.0* Track-4 pending",
    )

    ctxs = ["1.1K", "8.4K", "19.6K", "33.9K", "67.7K", "130.1K"]
    series = [
        ("v1.1.0 (16K, p2048)", [209.5, 798.3, 1084.3, 1347.7, 1364.7, 1510.6], GRAY),
        ("v2.0.0 (32K, p4096, s85)", [218.7, 969.4, 1288.3, 1585.6, 1751.1, 1873.4], PURPLE),
        ("v2.1.0 (32K, share1, dn32)", [223.1, 991.1, 1333.9, 1613.0, 1782.2, 1881.3], BLUE),
        ("v2.2.0 (32K, PM=16, T=2048)", [656.6, 1005.9, 1349.7, 1849.4, 1789.4, 1883.5], TEAL),
        ("v2.3.0 (32K, PM=24, T=4096)", [552.2, 1001.5, 1829.2, 1876.0, 1925.3, 1917.8], AMBER),
        ("v2.4.0 (32K, 8K dyn-bal)", [561.4, 1019.4, 1874.3, 2046.5, 2131.7, 2148.8], GREEN),
    ]

    x0, y0, pw, ph = 86, 130, 862, 256
    ymax = 2350.0
    for tick in [0, 500, 1000, 1500, 2000]:
        ty = y0 + ph - (tick / ymax) * ph
        s.append(f'  <line x1="{x0}" y1="{ty:.1f}" x2="{x0+pw}" y2="{ty:.1f}" stroke="{GRID}" stroke-width="1"/>')
        s.append(f'  <text x="{x0-12}" y="{ty+4:.1f}" fill="{MUTED}" font-size="12" text-anchor="end">{tick}</text>')
    s.append(f'  <text x="34" y="{y0+ph/2:.1f}" fill="{MUTED}" font-size="12" text-anchor="middle" transform="rotate(-90 34 {y0+ph/2:.1f})">tok/s</text>')

    gw = pw / len(ctxs)
    bw = 18.0
    gap = 2.5
    tbw = len(series) * bw + (len(series) - 1) * gap
    for gi, ctx in enumerate(ctxs):
        gx = x0 + gi * gw + (gw - tbw) / 2
        for si, (_, vals, color) in enumerate(series):
            val = vals[gi]
            bh = (val / ymax) * ph
            bx = gx + si * (bw + gap)
            by = y0 + ph - bh
            s.append(f'  <rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="3.2" fill="{color}" opacity="0.93"/>')
            s.append(f'  <text x="{bx+bw/2:.1f}" y="{by-4:.1f}" fill="{GREEN if si == len(series)-1 else TEXT}" font-size="7.8" font-weight="600" text-anchor="middle">{val:.0f}</text>')
        cx = x0 + gi * gw + gw / 2
        s.append(f'  <text x="{cx:.1f}" y="{y0+ph+24}" fill="{TEXT}" font-size="13" font-weight="600" text-anchor="middle">{ctx}</text>')

    s.append(f'  <rect x="466" y="95" width="482" height="24" rx="6" fill="#172b20" stroke="{GREEN}" stroke-width="1"/>')
    s.append(f'  <text x="707" y="111" fill="{GREEN}" font-size="10.8" font-weight="700" text-anchor="middle">19.6K Warm: 0.08s (131x) | 67.7K Warm: 0.12s (265x) | 130K: 0.17s (353x)</text>')

    for idx, (label, _, color) in enumerate(series):
        row = idx // 3
        col = idx % 3
        lx = 86 + col * 290
        ly = 426 + row * 22
        s.append(f'  <rect x="{lx}" y="{ly}" width="12" height="12" rx="3" fill="{color}"/>')
        s.append(f'  <text x="{lx+16}" y="{ly+10}" fill="{GREEN if idx == len(series)-1 else TEXT}" font-size="10.8" font-weight="{"700" if idx == len(series)-1 else "400"}">{html.escape(label)}</text>')

    s.append(f'  <text x="86" y="476" fill="{AMBER}" font-size="9.9">*v2.5.0 (b423831e): adds !staging_ guard on Ctx::ct_on()/ct_post() for staged prefill; exact v2.4.0 numbers kept (no unmeasured v2.5.0 tok/s) — Track-4 pending.</text>')
    return write_svg("prefill_progression.svg", s)


def chart_agentic_progression() -> Path:
    w, h = 1040, 488
    s = svg_header(
        w,
        h,
        "Hermes Agentic 8-Turn Workload (49K-67K Context, 23 Tools)",
        "Wall time (left, lower ↓) & warm T1-T7 decode (right, higher ↑) | v2.4.0 verified; v2.5.0* Track-4 GPU pending",
    )

    stages = [
        ("Stock", ""),
        ("Pass 2", ""),
        ("v1.0.0", ""),
        ("v1.1.0", "(s4097§)"),
        ("v2.0.0", ""),
        ("v2.1.0", ""),
        ("v2.2.0", ""),
        ("v2.3.0", ""),
        ("v2.4.0", ""),
        ("v2.5.0*", "(T4)"),
    ]
    wall_s = [298.72, 144.48, 141.73, 135.52, 123.86, 123.52, 97.06, 81.30, 78.76]
    warm_med = [11.55, 42.73, 41.36, 46.70, 43.93, 46.16, 50.34, 52.41, 57.82]
    warm_pk = [13.37, 53.00, 47.51, 48.25, 52.55, 55.68, 57.75, 58.11, 64.51]

    # Left panel: Wall time
    lx0, ly0, pw, ph = 78, 132, 414, 232
    ymax_w = 340.0
    s.append(f'  <text x="{lx0+pw/2}" y="114" fill="{TEXT}" font-size="13.5" font-weight="700" text-anchor="middle">Total 8-Turn Wall Time (s, lower ↓)</text>')
    for tick in [0, 100, 200, 300]:
        ty = ly0 + ph - (tick / ymax_w) * ph
        s.append(f'  <line x1="{lx0}" y1="{ty:.1f}" x2="{lx0+pw}" y2="{ty:.1f}" stroke="{GRID}" stroke-width="1"/>')
        s.append(f'  <text x="{lx0-10}" y="{ty+4:.1f}" fill="{MUTED}" font-size="11" text-anchor="end">{tick}s</text>')

    gw = pw / len(stages)
    bw = 23.0
    wall_colors = [RED, AMBER, TEAL, BLUE, PURPLE, "#2ea043", "#40b958", "#56d364", GREEN]
    for i, (l1, l2) in enumerate(stages):
        cx = lx0 + i * gw + gw / 2
        if l1 == "v2.5.0*":
            s.append(f'  <rect x="{lx0+i*gw+4:.1f}" y="{ly0+24}" width="{gw-8:.1f}" height="{ph-26}" rx="4" fill="#211d12" stroke="{AMBER}" stroke-width="1.0" stroke-dasharray="4,3" opacity="0.88"/>')
            s.append(f'  <text x="{cx:.1f}" y="{ly0+ph/2+4:.1f}" fill="{AMBER}" font-size="8.0" font-weight="700" text-anchor="middle">TBD</text>')
            s.append(f'  <text x="{cx:.1f}" y="{ly0+ph/2+17:.1f}" fill="{MUTED}" font-size="7.2" text-anchor="middle">pend</text>')
            s.append(f'  <text x="{cx:.1f}" y="{ly0+ph+22}" fill="{AMBER}" font-size="8.7" font-weight="700" text-anchor="middle">{l1}</text>')
            s.append(f'  <text x="{cx:.1f}" y="{ly0+ph+36}" fill="{MUTED}" font-size="8.0" text-anchor="middle">{l2}</text>')
            continue
        val = wall_s[i]
        bh = (val / ymax_w) * ph
        bx = lx0 + i * gw + (gw - bw) / 2
        by = ly0 + ph - bh
        s.append(f'  <rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="4.0" fill="{wall_colors[i]}" opacity="0.92"/>')
        s.append(f'  <text x="{bx+bw/2:.1f}" y="{by-6:.1f}" fill="{GREEN if i == len(wall_s)-1 else TEXT}" font-size="8.3" font-weight="700" text-anchor="middle">{val:.1f}s</text>')
        s.append(f'  <text x="{cx:.1f}" y="{ly0+ph+22}" fill="{GREEN if l1 == "v2.4.0" else TEXT}" font-size="8.7" font-weight="600" text-anchor="middle">{l1}</text>')
        if l2:
            s.append(f'  <text x="{cx:.1f}" y="{ly0+ph+36}" fill="{MUTED}" font-size="7.8" text-anchor="middle">{l2}</text>')
    s.append(f'  <text x="{lx0+pw/2}" y="420" fill="{GREEN}" font-size="10.6" font-weight="600" text-anchor="middle">-73.6% wall vs stock (3.79x, 78.8s) | T0 24.9s (-9.0%)</text>')

    # Right panel: Warm decode median & peak
    rx0, ry0 = 580, 132
    ymax_d = 75.0
    s.append(f'  <text x="{rx0+pw/2}" y="114" fill="{TEXT}" font-size="13.5" font-weight="700" text-anchor="middle">Warm Turns T1-T7 Decode (tok/s, higher ↑)</text>')
    for tick in [0, 15, 30, 45, 60, 75]:
        ty = ry0 + ph - (tick / ymax_d) * ph
        s.append(f'  <line x1="{rx0}" y1="{ty:.1f}" x2="{rx0+pw}" y2="{ty:.1f}" stroke="{GRID}" stroke-width="1"/>')
        s.append(f'  <text x="{rx0-10}" y="{ty+4:.1f}" fill="{MUTED}" font-size="11" text-anchor="end">{tick}</text>')

    bw2 = 15.5
    gap2 = 2.0
    for i, (l1, l2) in enumerate(stages):
        cx = rx0 + i * gw + gw / 2
        if l1 == "v2.5.0*":
            s.append(f'  <rect x="{rx0+i*gw+4:.1f}" y="{ry0+24}" width="{gw-8:.1f}" height="{ph-26}" rx="4" fill="#211d12" stroke="{AMBER}" stroke-width="1.0" stroke-dasharray="4,3" opacity="0.88"/>')
            s.append(f'  <text x="{cx:.1f}" y="{ry0+ph/2+4:.1f}" fill="{AMBER}" font-size="8.0" font-weight="700" text-anchor="middle">TBD</text>')
            s.append(f'  <text x="{cx:.1f}" y="{ry0+ph/2+17:.1f}" fill="{MUTED}" font-size="7.2" text-anchor="middle">pend</text>')
            s.append(f'  <text x="{cx:.1f}" y="{ry0+ph+22}" fill="{AMBER}" font-size="8.7" font-weight="700" text-anchor="middle">{l1}</text>')
            s.append(f'  <text x="{cx:.1f}" y="{ry0+ph+36}" fill="{MUTED}" font-size="8.0" text-anchor="middle">{l2}</text>')
            continue
        gx = rx0 + i * gw + (gw - (2 * bw2 + gap2)) / 2
        for j, (val, col) in enumerate([(warm_med[i], BLUE), (warm_pk[i], PURPLE)]):
            bh = (val / ymax_d) * ph
            bx = gx + j * (bw2 + gap2)
            by = ry0 + ph - bh
            s.append(f'  <rect x="{bx:.1f}" y="{by:.1f}" width="{bw2:.1f}" height="{bh:.1f}" rx="3.0" fill="{col}" opacity="0.93"/>')
            s.append(f'  <text x="{bx+bw2/2:.1f}" y="{by-5:.1f}" fill="{GREEN if i == len(warm_med)-1 else TEXT}" font-size="7.4" font-weight="600" text-anchor="middle">{val:.1f}</text>')
        s.append(f'  <text x="{cx:.1f}" y="{ry0+ph+22}" fill="{GREEN if l1 == "v2.4.0" else TEXT}" font-size="8.7" font-weight="600" text-anchor="middle">{l1}</text>')
        if l2:
            s.append(f'  <text x="{cx:.1f}" y="{ry0+ph+36}" fill="{MUTED}" font-size="7.8" text-anchor="middle">{l2}</text>')

    s.append(f'  <rect x="580" y="410" width="11" height="11" rx="2" fill="{BLUE}"/>')
    s.append(f'  <text x="596" y="420" fill="{TEXT}" font-size="11.2">Warm Median (57.8, +10.3%)</text>')
    s.append(f'  <rect x="794" y="410" width="11" height="11" rx="2" fill="{PURPLE}"/>')
    s.append(f'  <text x="810" y="420" fill="{TEXT}" font-size="11.2">Warm Peak (64.5, +11.0%)</text>')
    s.append(f'  <text x="994" y="438" fill="{MUTED}" font-size="9.6" text-anchor="end">§v1.1.0 s2049 ran 140.73s wall / 43.78 med / 46.15 peak</text>')
    s.append(f'  <text x="78" y="458" fill="{AMBER}" font-size="9.8">*v2.5.0 (b423831e): RADIANCE_THINK_MAX_FRAC=0.75, kMaxMasks=4096 + allow_trigger GBNF deferral, !staging_ ct_on(), QwenVL VisionCache | Track-4 pending</text>')

    return write_svg("agentic_progression.svg", s)


def chart_vram_recovery() -> Path:
    w, h = 1000, 492
    s = svg_header(
        w,
        h,
        "VRAM Recovery (32K) & AVX-512BW MXFP4 CPU-TAIL Progression",
        "Per-card 31.86 GiB R9700 footprint (left) & CPU-TAIL latency (right) | v2.4.0 active baseline; v2.5.0* Track-4 pending",
    )

    stages = [("v1.0.0", "(8K)"), ("v1.1.0", "(16K)"), ("v2.0.0", "(32K)"), ("v2.1.0", "(32K)"), ("v2.2.0", "(32K)"), ("v2.3.0", "(32K)"), ("v2.4.0", "(32K/8K)")]
    perm_exp = [9.46, 7.19, 0.58, 3.69, 4.98, 4.86, 6.91]
    arena_scr = [8.85, 10.81, 11.40, 8.27, 7.92, 7.92, 6.82]
    scratch_mib = ["176 MiB", "352 MiB", "657.5 MiB", "82.2 MiB", "82.2 MiB", "82.2 MiB", "82.2 MiB"]

    # Left panel: Perm experts vs Arena+Scratch
    lx0, ly0, pw, ph = 78, 134, 405, 232
    ymax_v = 13.0
    s.append(f'  <text x="{lx0+pw/2}" y="112" fill="{TEXT}" font-size="13.5" font-weight="700" text-anchor="middle">VRAM: Perm Experts vs Arena+Scratch (GiB/card)</text>')
    for tick in [0, 3, 6, 9, 12]:
        ty = ly0 + ph - (tick / ymax_v) * ph
        s.append(f'  <line x1="{lx0}" y1="{ty:.1f}" x2="{lx0+pw}" y2="{ty:.1f}" stroke="{GRID}" stroke-width="1"/>')
        s.append(f'  <text x="{lx0-10}" y="{ty+4:.1f}" fill="{MUTED}" font-size="11" text-anchor="end">{tick}</text>')

    gw = pw / len(stages)
    bw = 20.0
    gap = 2.5
    for i, (l1, l2) in enumerate(stages):
        gx = lx0 + i * gw + (gw - (2 * bw + gap)) / 2
        if l1 == "v2.4.0":
            s.append(f'  <rect x="{lx0+i*gw+2:.1f}" y="{ly0-4}" width="{gw-4:.1f}" height="{ph+8}" rx="6" fill="#172b20" opacity="0.45"/>')
        for j, (val, col) in enumerate([(perm_exp[i], GREEN), (arena_scr[i], BLUE)]):
            bh = (val / ymax_v) * ph
            bx = gx + j * (bw + gap)
            by = ly0 + ph - bh
            s.append(f'  <rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="3.2" fill="{col}" opacity="0.93"/>')
            s.append(f'  <text x="{bx+bw/2:.1f}" y="{by-5:.1f}" fill="{TEXT}" font-size="8.0" font-weight="600" text-anchor="middle">{val:.2f}</text>')
        cx = lx0 + i * gw + gw / 2
        s.append(f'  <text x="{cx:.1f}" y="{ly0+ph+20}" fill="{GREEN if l1 == "v2.4.0" else TEXT}" font-size="10.0" font-weight="700" text-anchor="middle">{l1}</text>')
        s.append(f'  <text x="{cx:.1f}" y="{ly0+ph+34}" fill="{MUTED}" font-size="8.6" text-anchor="middle">{l2}</text>')
        s.append(f'  <text x="{cx:.1f}" y="{ly0+ph+48}" fill="{AMBER if i in (2,3) else TEAL}" font-size="7.8" text-anchor="middle">scr {scratch_mib[i]}</text>')

    s.append(f'  <rect x="78" y="428" width="11" height="11" rx="2" fill="{GREEN}"/>')
    s.append(f'  <text x="94" y="438" fill="{TEXT}" font-size="10.5">Perm Experts ↑</text>')
    s.append(f'  <rect x="184" y="428" width="11" height="11" rx="2" fill="{BLUE}"/>')
    s.append(f'  <text x="200" y="438" fill="{TEXT}" font-size="10.5">Arena+Scratch ↓</text>')
    s.append(f'  <text x="483" y="438" fill="{TEAL}" font-size="9.6" font-weight="600" text-anchor="end">decode_cap: 15.54 -&gt; 22.64 GiB (+2.05 perm)</text>')

    # Right panel: CPU-TAIL latency (us/layer)
    ct_us = [1062.0, 929.0, 975.0, 716.3, 628.9, 572.4, 549.2]
    ct_lbl = ["41 GB/s", "51.5 GB/s", "WRows=4", "59.1 GB/s", "57.6 GB/s", "63.3 GB/s", "62.9 GB/s"]
    rx0, ry0 = 548, 134
    ymax_c = 1250.0
    s.append(f'  <text x="{rx0+pw/2}" y="112" fill="{TEXT}" font-size="13.5" font-weight="700" text-anchor="middle">CPU-TAIL MXFP4 Latency (us/layer, lower ↓)</text>')
    for tick in [0, 250, 500, 750, 1000, 1250]:
        ty = ry0 + ph - (tick / ymax_c) * ph
        s.append(f'  <line x1="{rx0}" y1="{ty:.1f}" x2="{rx0+pw}" y2="{ty:.1f}" stroke="{GRID}" stroke-width="1"/>')
        s.append(f'  <text x="{rx0-10}" y="{ty+4:.1f}" fill="{MUTED}" font-size="11" text-anchor="end">{tick}</text>')

    ct_cols = [RED, BLUE, PURPLE, AMBER, TEAL, "#2ea043", GREEN]
    bwc = 32
    for i, (l1, l2) in enumerate(stages):
        val = ct_us[i]
        bh = (val / ymax_c) * ph
        bx = rx0 + i * gw + (gw - bwc) / 2
        by = ry0 + ph - bh
        s.append(f'  <rect x="{bx:.1f}" y="{by:.1f}" width="{bwc}" height="{bh:.1f}" rx="4.5" fill="{ct_cols[i]}" opacity="0.93"/>')
        s.append(f'  <text x="{bx+bwc/2:.1f}" y="{by-6:.1f}" fill="{GREEN if i == len(stages)-1 else TEXT}" font-size="9.4" font-weight="700" text-anchor="middle">{val:.0f}</text>')
        cx = rx0 + i * gw + gw / 2
        s.append(f'  <text x="{cx:.1f}" y="{ry0+ph+20}" fill="{GREEN if l1 == "v2.4.0" else TEXT}" font-size="10.0" font-weight="700" text-anchor="middle">{l1}</text>')
        s.append(f'  <text x="{cx:.1f}" y="{ry0+ph+34}" fill="{MUTED}" font-size="8.6" text-anchor="middle">{l2}</text>')
        s.append(f'  <text x="{cx:.1f}" y="{ry0+ph+48}" fill="{GREEN if i == len(stages)-1 else MUTED}" font-size="8.0" font-weight="600" text-anchor="middle">{ct_lbl[i]}</text>')

    s.append(f'  <rect x="542" y="422" width="414" height="24" rx="6" fill="#172b20" stroke="{GREEN}" stroke-width="1"/>')
    s.append(f'  <text x="749" y="438" fill="{GREEN}" font-size="10.2" font-weight="700" text-anchor="middle">v2.4.0: 549.2/550.5 us/L | 62.9 GB/s | 1.3 us skew | 0 timeouts (447K L)</text>')
    s.append(f'  <text x="78" y="464" fill="{AMBER}" font-size="9.8">*v2.5.0 (b423831e): !staging_ guard on Ctx::ct_on()/ct_post() retains v2.4.0 VRAM/CPU-TAIL budget (no unmeasured v2.5.0 GPU data) — Track-4 pending.</text>')
    return write_svg("vram_recovery_progression.svg", s)


def chart_gpu_profile_skew() -> Path:
    w, h = 1000, 672
    s = svg_header(
        w,
        h,
        "Dual-Rank GPU Profile Balance & Per-Step Wall Time (Pass 1 -> v2.4.0)",
        "Historical Pass 1->v2.4.0: ar_gather stall 58% -> 7.2%, v2.4.0 step 88.22 ms (-11.1%, wait -35.6%) | v2.5.0* continuity ↓",
    )

    # Top panel: stacked % bars (Pass 1 vs v1.0.0 Rank 0/1)
    top_rows = [
        ("Pass 1 (Rank 0, broken)", "kCtMaxPools=4 truncated Rank 0", [("ar_gather stall", 58.0, RED), ("Compute / Other", 42.0, GRAY)]),
        ("v1.0.0 Rank 0 (12,515 ms)", "CPU-TAIL: 1,062.0 us/L (8 ext)", [
            ("gemm_nt_q", 34.86, BLUE),
            ("moe_gemm_q*", 31.39, TEAL),
            ("ar_gather", 7.22, AMBER),
            ("ar_wres", 6.62, PURPLE),
            ("logits", 4.90, GREEN),
            ("other", 15.01, GRAY),
        ]),
        ("v1.0.0 Rank 1 (12,600 ms)", "CPU-TAIL: 1,061.9 us/L (2 ext)", [
            ("gemm_nt_q", 34.58, BLUE),
            ("moe_gemm_q*", 31.16, TEAL),
            ("ar_gather", 7.18, AMBER),
            ("ar_wres", 7.30, PURPLE),
            ("logits", 4.86, GREEN),
            ("other", 14.92, GRAY),
        ]),
    ]
    bx0, bw = 278, 668
    for i, (title, sub, segs) in enumerate(top_rows):
        y = 112 + i * 58
        s.append(f'  <text x="42" y="{y+15}" fill="{TEXT}" font-size="12.5" font-weight="700">{html.escape(title)}</text>')
        s.append(f'  <text x="42" y="{y+30}" fill="{MUTED}" font-size="10.5">{html.escape(sub)}</text>')
        cx = bx0
        for _, pct, col in segs:
            sw = (pct / 100.0) * bw
            s.append(f'  <rect x="{cx:.1f}" y="{y+2}" width="{max(sw-1, 1):.1f}" height="32" rx="4" fill="{col}" opacity="0.93"/>')
            if sw >= 44:
                s.append(f'  <text x="{cx+sw/2:.1f}" y="{y+22}" fill="{BG if col in (TEAL, AMBER, GREEN) else TEXT}" font-size="11" font-weight="700" text-anchor="middle">{pct:.1f}%</text>')
            cx += sw

    top_legend = [
        ("gemm_nt_q", BLUE),
        ("moe_gemm_q*", TEAL),
        ("ar_gather", AMBER),
        ("ar_wres", PURPLE),
        ("logits (4.9%)", GREEN),
        ("ar_gather stall (P1)", RED),
        ("other", GRAY),
    ]
    tlx = 42
    for lbl, col in top_legend:
        s.append(f'  <rect x="{tlx}" y="274" width="10" height="10" rx="2" fill="{col}"/>')
        s.append(f'  <text x="{tlx+14}" y="283" fill="{MUTED}" font-size="10.2">{html.escape(lbl)}</text>')
        tlx += 120 if "stall" in lbl else 108 if "logits" in lbl else 94

    s.append(f'  <line x1="42" y1="296" x2="948" y2="296" stroke="{GRID}" stroke-width="1"/>')
    s.append(f'  <text x="42" y="320" fill="{TEXT}" font-size="14" font-weight="700">profile-ops Step Wall Time (Rank 0, blk.0 Calls Denominator, ms/step — lower ↓)</text>')

    step_rows = [
        ("v1.1.0 (s2049)", "ar_gather 2.02 ms | prof 43.0 tok/s", 37.120, 80.800, False),
        ("v2.0.0 (32K)", "ar_gather 3.27 ms | prof 40.5 tok/s", 39.311, 84.339, False),
        ("v2.1.0 (352 steps)", "ar_gather 1.87 ms | prof 45.0/47.6", 48.718, 63.250, False),
        ("v2.2.0 (358 steps)", "ar_gather 1.09 ms | prof 47.7/50.0", 43.977, 56.475, False),
        ("v2.3.0 (351 steps)", "ar_gather 2.29 ms | prof 50.65/50.69", 45.805, 53.471, False),
        ("v2.4.0 (366 steps) ★", "ar_gather 1.88 ms | prof 51.28/54.27", 53.766, 34.449, True),
    ]
    max_ms = 140.0
    sbw = 570
    for i, (lbl, sub, comp_ms, wait_ms, is_win) in enumerate(step_rows):
        y = 338 + i * 44
        tot = comp_ms + wait_ms
        if is_win:
            s.append(f'  <rect x="30" y="{y-4}" width="940" height="38" rx="6" fill="#172b20" stroke="{GREEN}" stroke-width="1.1"/>')
        s.append(f'  <text x="42" y="{y+12}" fill="{GREEN if is_win else TEXT}" font-size="12" font-weight="700">{html.escape(lbl)}</text>')
        s.append(f'  <text x="42" y="{y+26}" fill="{MUTED}" font-size="10">{html.escape(sub)}</text>')
        cw = (comp_ms / max_ms) * sbw
        ww = (wait_ms / max_ms) * sbw
        s.append(f'  <rect x="{bx0}" y="{y+2}" width="{cw:.1f}" height="26" rx="4" fill="{BLUE}"/>')
        s.append(f'  <text x="{bx0+cw/2:.1f}" y="{y+19}" fill="{BG}" font-size="10.5" font-weight="700" text-anchor="middle">{comp_ms:.1f}</text>')
        s.append(f'  <rect x="{bx0+cw+2:.1f}" y="{y+2}" width="{ww:.1f}" height="26" rx="4" fill="{TEAL if is_win else AMBER}"/>')
        s.append(f'  <text x="{bx0+cw+2+ww/2:.1f}" y="{y+19}" fill="{BG}" font-size="10.5" font-weight="700" text-anchor="middle">{wait_ms:.1f}</text>')
        s.append(f'  <text x="{bx0+cw+ww+10:.1f}" y="{y+19}" fill="{GREEN if is_win else TEXT}" font-size="11.5" font-weight="700">{tot:.2f} ms</text>')

    s.append(f'  <rect x="42" y="608" width="11" height="11" rx="2" fill="{BLUE}"/>')
    s.append(f'  <text x="58" y="618" fill="{TEXT}" font-size="11">GPU Compute (gemm_nt_q / moe*)</text>')
    s.append(f'  <rect x="275" y="608" width="11" height="11" rx="2" fill="{AMBER}"/>')
    s.append(f'  <text x="291" y="618" fill="{TEXT}" font-size="11">Host / CPU-TAIL / AR Wait (v1.1–v2.3)</text>')
    s.append(f'  <rect x="535" y="608" width="11" height="11" rx="2" fill="{TEAL}"/>')
    s.append(f'  <text x="551" y="618" fill="{TEXT}" font-size="11">Wait (v2.4.0, -35.6% vs v2.3)</text>')
    s.append(f'  <text x="948" y="618" fill="{GREEN}" font-size="11" font-weight="700" text-anchor="end">v2.4 Step: 88.22 ms (-11.1% vs v2.3)</text>')
    s.append(f'  <text x="42" y="642" fill="{AMBER}" font-size="9.9">*v2.5.0 continuity (b423831e): preserves v2.4.0 kernel/balance profile + !staging_ Ctx::ct_on()/ct_post() guard | Track-4 GPU verification pending.</text>')
    return write_svg("gpu_profile_skew.svg", s)


def chart_v24_ab_matrix() -> Path:
    w, h = 1000, 496
    s = svg_header(
        w,
        h,
        "v2.4.0 Pass 1 -> Pass 2 A/B & Probe Sweep: 8K Balancer, ERP=1 & Guardrails",
        "Historical v2.4.0 sweep (bal>16, p64=0.07, d_mult=1.0, ERP=1, MAX_T=32, WIDE=0) | Active v2.5.0* baseline (Track-4 pending)",
    )

    cfgs = [
        ("v2.4.0 (p2_erp1_sh2 ★)", "ERP=1, SHEXP=2, bal>16, p64=0.07, d=1.0", 66.10, "66.1 / 68.7†", 79.97, "80.0 / 74.2†", 2044.5, "1809 / 2045", "2149 (130K)", True),
        ("p2_erp2_sh2 (Pass 2)", "ERP=2, SHEXP=2, bal>16, d=1.0 (probe)", 63.74, "63.74 (probe)", 72.83, "72.83 (probe)", 2044.5, "1809 / 2045", "2194 (33K)", False),
        ("p2_erp0_sh1 (Pass 2)", "ERP=0, SHEXP=1, bal>16, d=1.0 (probe)", 60.71, "60.71 (probe)", 69.32, "69.32 (probe)", 1934.5, "1683 / 1935", "2163 (33K)", False),
        ("v24_p1_rc (Window 13C)", "bal>=1, d=3.0, MAX_T=80, WIDE=1 (regressed)", 54.96, "54.96 (-5.3%)", 62.14, "62.14 (-6.6%)", 2044.5, "1809 / 2045", "1900 (130K)", False),
        ("13b_v24_p4k_erp1", "4K cap, stage_min=4097, ERP=1 (13B)", 70.44, "70.44 (short)", 0.0, "n/a (13B)", 848.1, "592 / 848", "2165 (33K)", False),
        ("v2.3.0 (pm24_wr1_pf0)", "4K PM=24, ERP=0, SHEXP=1, 4.86 GiB exp", 58.03, "58.03 (base)", 66.51, "66.51 (base)", 830.3, "1786 / ~830", "1918 (130K)", False),
    ]

    s.append(f'  <text x="42" y="112" fill="{MUTED}" font-size="11.0" font-weight="700">CONFIG</text>')
    s.append(f'  <text x="242" y="112" fill="{MUTED}" font-size="11.0" font-weight="700">c=1 WARM (tok/s ↑)</text>')
    s.append(f'  <text x="466" y="112" fill="{MUTED}" font-size="11.0" font-weight="700">c=2 AGG (tok/s ↑)</text>')
    s.append(f'  <text x="682" y="112" fill="{MUTED}" font-size="11.0" font-weight="700">4K / 6K PP (tok/s ↑)</text>')
    s.append(f'  <text x="875" y="112" fill="{MUTED}" font-size="11.0" font-weight="700">LONG PP</text>')

    y_start = 134
    row_h = 49
    for idx, (name, sub, c1, c1_txt, c2, c2_txt, p6k, p46_txt, long_txt, is_win) in enumerate(cfgs):
        y = y_start + idx * row_h
        if is_win:
            s.append(f'  <rect x="30" y="{y-12}" width="940" height="43" rx="7" fill="#172b20" stroke="{GREEN}" stroke-width="1.3"/>')
        else:
            s.append(f'  <line x1="34" y1="{y+31}" x2="966" y2="{y+31}" stroke="{GRID}" stroke-width="0.7"/>')
        s.append(f'  <text x="42" y="{y+5}" fill="{GREEN if is_win else RED if "13C" in name else TEXT}" font-size="11.8" font-weight="700">{html.escape(name)}</text>')
        s.append(f'  <text x="42" y="{y+20}" fill="{MUTED}" font-size="9.5">{html.escape(sub)}</text>')

        dw = (min(c1, 74.0) / 74.0) * 118
        s.append(f'  <rect x="242" y="{y-2}" width="118" height="18" rx="4" fill="{BG}"/>')
        s.append(f'  <rect x="242" y="{y-2}" width="{dw:.1f}" height="18" rx="4" fill="{GREEN if is_win else RED if "13C" in name else BLUE}"/>')
        s.append(f'  <text x="366" y="{y+11}" fill="{TEXT}" font-size="10.2" font-weight="700">{html.escape(c1_txt)}</text>')

        if c2 > 0:
            cw = (min(c2, 85.0) / 85.0) * 112
            s.append(f'  <rect x="466" y="{y-2}" width="112" height="18" rx="4" fill="{BG}"/>')
            s.append(f'  <rect x="466" y="{y-2}" width="{cw:.1f}" height="18" rx="4" fill="{TEAL if is_win else RED if "13C" in name else PURPLE}"/>')
            s.append(f'  <text x="584" y="{y+11}" fill="{TEXT}" font-size="10.2" font-weight="600">{html.escape(c2_txt)}</text>')
        else:
            s.append(f'  <text x="466" y="{y+11}" fill="{MUTED}" font-size="10.2" font-style="italic">{html.escape(c2_txt)}</text>')

        pw = (p6k / 2200.0) * 100
        s.append(f'  <rect x="682" y="{y-2}" width="100" height="18" rx="4" fill="{BG}"/>')
        s.append(f'  <rect x="682" y="{y-2}" width="{pw:.1f}" height="18" rx="4" fill="{GREEN if p6k > 1900 else AMBER}"/>')
        s.append(f'  <text x="788" y="{y+11}" fill="{TEXT}" font-size="10.0" font-weight="600">{html.escape(p46_txt)}</text>')

        s.append(f'  <text x="875" y="{y+11}" fill="{GREEN if is_win else TEXT}" font-size="10.2" font-weight="700">{html.escape(long_txt)}</text>')

    s.append(f'  <text x="42" y="446" fill="{MUTED}" font-size="10.0">†v2.4.0 Window #14 (governor=performance) vs Step-1 isolated probe (governor=powersave, bit_identical=True [71,71,71]). 8K balancer cuts 3.2K ar_wres 9.3x.</text>')
    s.append(f'  <text x="42" y="467" fill="{AMBER}" font-size="9.9">*v2.5.0 continuity (b423831e): retains p2_erp1_sh2 defaults + THINK_MAX_FRAC=0.75, !staging_, kMaxMasks=4096/allow_trigger, QwenVL VisionCache | Track-4 pending.</text>')
    return write_svg("v24_ab_matrix.svg", s)


def chart_v22_ab_matrix() -> Path:
    w, h = 1000, 488
    s = svg_header(
        w,
        h,
        "v2.2.0 Pass 2 (11B-p2) High-Entropy A/B Sweep: Tail Split, lag=0 & Suffix",
        "Historical v2.2.0 sweep (PM=max_exp_rows, T_max=2048) | Winner: p2_lag0_suf | v2.5.0* baseline continuity",
    )

    cfgs = [
        ("p2_lag0_suf ★", "PM=16, lag=0, s85, suf=on", 52.84, 52.25, 620.2, 2.92, 1960.7, 41.56, True),
        ("p2_lag0_s85", "PM=16, lag=0, s85, suf=off", 51.80, 50.54, 620.8, 2.91, 1950.6, 31.22, False),
        ("p2_pm8", "PM=8, lag=1, s85, suf=off", 52.59, 48.62, 479.6, 3.77, 1925.7, 36.41, False),
        ("p2_lag0_s75", "PM=16, lag=0, s75, suf=off", 47.62, 46.76, 619.8, 2.92, 1952.4, 37.45, False),
        ("p2_pm16", "PM=16, lag=1, s85, suf=off", 47.66, 45.93, 622.2, 2.90, 1966.9, 38.20, False),
        ("p2_base", "PM=0, lag=1, s85, suf=off", 47.12, 44.86, 309.9, 5.82, 1788.0, 34.00, False),
    ]

    s.append(f'  <text x="42" y="112" fill="{MUTED}" font-size="11.2" font-weight="700">CONFIG</text>')
    s.append(f'  <text x="228" y="112" fill="{MUTED}" font-size="11.2" font-weight="700">DECODE MED / AVG (tok/s ↑)</text>')
    s.append(f'  <text x="498" y="112" fill="{MUTED}" font-size="11.2" font-weight="700">1.8K C++ PREFILL (tok/s ↑)</text>')
    s.append(f'  <text x="735" y="112" fill="{MUTED}" font-size="11.2" font-weight="700">33K PP / 33K DEC</text>')

    y_start = 134
    row_h = 49
    for idx, (name, sub, med, avg, p17, t17, p33, d33, is_win) in enumerate(cfgs):
        y = y_start + idx * row_h
        if is_win:
            s.append(f'  <rect x="30" y="{y-12}" width="940" height="43" rx="7" fill="#172b20" stroke="{GREEN}" stroke-width="1.3"/>')
        else:
            s.append(f'  <line x1="34" y1="{y+31}" x2="966" y2="{y+31}" stroke="{GRID}" stroke-width="0.7"/>')
        s.append(f'  <text x="42" y="{y+5}" fill="{GREEN if is_win else TEXT}" font-size="12.5" font-weight="700">{html.escape(name)}</text>')
        s.append(f'  <text x="42" y="{y+20}" fill="{MUTED}" font-size="10">{html.escape(sub)}</text>')

        dw = (med / 58.0) * 165
        s.append(f'  <rect x="228" y="{y-2}" width="165" height="18" rx="4" fill="{BG}"/>')
        s.append(f'  <rect x="228" y="{y-2}" width="{dw:.1f}" height="18" rx="4" fill="{GREEN if is_win else BLUE}"/>')
        s.append(f'  <text x="401" y="{y+11}" fill="{TEXT}" font-size="10.8" font-weight="700">{med:.2f} / {avg:.2f}</text>')

        pw = (p17 / 680.0) * 130
        s.append(f'  <rect x="498" y="{y-2}" width="130" height="18" rx="4" fill="{BG}"/>')
        s.append(f'  <rect x="498" y="{y-2}" width="{pw:.1f}" height="18" rx="4" fill="{TEAL if is_win or p17 > 600 else AMBER if p17 > 400 else RED}"/>')
        s.append(f'  <text x="636" y="{y+11}" fill="{TEXT}" font-size="10.5" font-weight="600">{p17:.0f} ({t17:.2f}s)</text>')

        p3w = ((p33 - 1700.0) / 300.0) * 115
        s.append(f'  <rect x="735" y="{y-2}" width="115" height="18" rx="4" fill="{BG}"/>')
        s.append(f'  <rect x="735" y="{y-2}" width="{max(p3w, 4):.1f}" height="18" rx="4" fill="{PURPLE}"/>')
        s.append(f'  <text x="858" y="{y+11}" fill="{TEXT}" font-size="10.5" font-weight="600">{p33:.0f} / {d33:.2f}</text>')

    s.append(f'  <text x="42" y="440" fill="{MUTED}" font-size="10.2">All arms: 4.98 GiB/card perm experts, 1,023.8 MiB already held, 7.84 GiB arena. PM=16 doubles 1.8K C++ prefill (309.9 -&gt; 622.2 tok/s, 2.01x) and lifts 33K +10.0%.</text>')
    s.append(f'  <text x="42" y="460" fill="{AMBER}" font-size="9.9">*v2.5.0 continuity (b423831e): historical v2.2.0 data unchanged; v2.5.0 keeps lag=0 &amp; draft-suffix=on atop v2.4.0 baseline (Track-4 pending).</text>')
    return write_svg("v22_ab_matrix.svg", s)


def chart_v21_ab_matrix() -> Path:
    w, h = 1000, 522
    s = svg_header(
        w,
        h,
        "v2.1.0 Pass 2 (10B) 32K A/B Sweep: GPU Share, DN Chunk & Draft Depth",
        "Historical v2.1.0 quick-probe sweep (temp=0.2) | Winner: p2_share1 | v2.5.0* baseline continuity",
    )

    cfgs = [
        ("p2_share1 ★", "sh=1, dn=32, K=3 s85", 47.43, 46.73, 1774.0, 705.8, "63.6 GB/s", True),
        ("p2_base", "sh=0, dn=32, K=3 s85", 45.57, 45.78, 1769.5, 789.1, "62.1 GB/s", False),
        ("p2_k4_s85_sh1", "sh=1, dn=32, K=4 s85", 47.56, 44.07, 1765.8, 874.8, "52.5 GB/s", False),
        ("p2_fuse_ab1", "sh=1, FUSE_AB=1", 46.33, 43.99, 1759.2, 754.9, "60.9 GB/s", False),
        ("p2_k4_s80_sh1", "sh=1, dn=32, K=4 s80", 42.78, 40.70, 1758.8, 865.4, "54.0 GB/s", False),
        ("p2_dn64", "sh=1, DN_CHUNK=64", 42.34, 40.52, 1768.6, 799.8, "55.2 GB/s", False),
        ("p2_share2", "sh=2, dn=32, K=3 s85", 35.01, 37.13, 1770.7, 741.5, "55.1 GB/s", False),
    ]

    s.append(f'  <text x="42" y="112" fill="{MUTED}" font-size="11.5" font-weight="700">CONFIG</text>')
    s.append(f'  <text x="230" y="112" fill="{MUTED}" font-size="11.5" font-weight="700">DECODE MED / AVG (tok/s ↑)</text>')
    s.append(f'  <text x="515" y="112" fill="{MUTED}" font-size="11.5" font-weight="700">33K PREFILL (tok/s ↑)</text>')
    s.append(f'  <text x="735" y="112" fill="{MUTED}" font-size="11.5" font-weight="700">CPU-TAIL (us/L ↓)</text>')

    y_start = 132
    row_h = 48
    for idx, (name, sub, med, avg, pf, ct_us, bw_txt, is_win) in enumerate(cfgs):
        y = y_start + idx * row_h
        if is_win:
            s.append(f'  <rect x="30" y="{y-12}" width="940" height="42" rx="7" fill="#172b20" stroke="{GREEN}" stroke-width="1.3"/>')
        else:
            s.append(f'  <line x1="34" y1="{y+30}" x2="966" y2="{y+30}" stroke="{GRID}" stroke-width="0.7"/>')
        s.append(f'  <text x="42" y="{y+5}" fill="{GREEN if is_win else TEXT}" font-size="12.5" font-weight="700">{html.escape(name)}</text>')
        s.append(f'  <text x="42" y="{y+20}" fill="{MUTED}" font-size="10">{html.escape(sub)}</text>')

        dw = (med / 52.0) * 195
        s.append(f'  <rect x="230" y="{y-2}" width="195" height="18" rx="4" fill="{BG}"/>')
        s.append(f'  <rect x="230" y="{y-2}" width="{dw:.1f}" height="18" rx="4" fill="{GREEN if is_win else BLUE}"/>')
        s.append(f'  <text x="433" y="{y+11}" fill="{TEXT}" font-size="11" font-weight="700">{med:.2f} / {avg:.2f}</text>')

        pw = ((pf - 1700.0) / 100.0) * 135
        s.append(f'  <rect x="515" y="{y-2}" width="135" height="18" rx="4" fill="{BG}"/>')
        s.append(f'  <rect x="515" y="{y-2}" width="{max(pw, 4):.1f}" height="18" rx="4" fill="{PURPLE}"/>')
        s.append(f'  <text x="658" y="{y+11}" fill="{TEXT}" font-size="11" font-weight="600">{pf:.1f}</text>')

        cw = (ct_us / 950.0) * 130
        s.append(f'  <rect x="735" y="{y-2}" width="130" height="18" rx="4" fill="{BG}"/>')
        s.append(f'  <rect x="735" y="{y-2}" width="{cw:.1f}" height="18" rx="4" fill="{TEAL if is_win else AMBER}"/>')
        s.append(f'  <text x="873" y="{y+11}" fill="{TEXT}" font-size="10.5" font-weight="600">{ct_us:.0f} ({bw_txt})</text>')

    s.append(f'  <text x="42" y="472" fill="{MUTED}" font-size="10.2">All arms: 3.69 GiB/card perm experts, 8.19 GiB arena, 82.19 MiB scratch. K=4 s85 hit 64.2 tok/s peak (later rejected vs K=3 in v2.2.0).</text>')
    s.append(f'  <text x="42" y="492" fill="{AMBER}" font-size="9.9">*v2.5.0 continuity (b423831e): historical v2.1.0 data unchanged; v2.5.0 retains GPU_SHARE=1/MIN_HOST=5/DN_CHUNK=32 on v2.4.0 baseline (Track-4 pending).</text>')
    return write_svg("v21_ab_matrix.svg", s)


def chart_hermes_decisiveness() -> Path:
    w, h = 1000, 480
    s = svg_header(
        w,
        h,
        "9D Hermes Parameter Decisiveness Probe (temp=1.0, top_p=1.0, min_p=0.005)",
        "Historical 9D probe: reasoning_effort low & budget 2048 cut chatter & boosted accuracy | v2.5.0* continuity",
    )

    cfgs = ["high\nb4096 pp0", "high\nb2048 pp0", "high\nb2048 pp0.1", "low ★\nb2048 pp0"]
    reas_k = [18.786, 15.263, 17.200, 7.167]
    hesit = [31, 24, 26, 9]
    lat_s = [109.11, 95.58, 105.89, 51.70]
    qual = ["3/4", "4/4", "4/4", "4/4"]

    # Left panel: Reasoning chars (thousands) + hesitation hits badge
    lx0, ly0, pw, ph = 84, 130, 385, 226
    ymax_r = 22.0
    s.append(f'  <text x="{lx0+pw/2}" y="112" fill="{TEXT}" font-size="13.5" font-weight="700" text-anchor="middle">Reasoning Chars (K, lower ↓) &amp; Hesitations</text>')
    for tick in [0, 5, 10, 15, 20]:
        ty = ly0 + ph - (tick / ymax_r) * ph
        s.append(f'  <line x1="{lx0}" y1="{ty:.1f}" x2="{lx0+pw}" y2="{ty:.1f}" stroke="{GRID}" stroke-width="1"/>')
        s.append(f'  <text x="{lx0-10}" y="{ty+4:.1f}" fill="{MUTED}" font-size="11" text-anchor="end">{tick}K</text>')

    gw = pw / len(cfgs)
    bw = 46
    cols = [RED, BLUE, AMBER, GREEN]
    for i, c in enumerate(cfgs):
        val = reas_k[i]
        bh = (val / ymax_r) * ph
        bx = lx0 + i * gw + (gw - bw) / 2
        by = ly0 + ph - bh
        s.append(f'  <rect x="{bx:.1f}" y="{by:.1f}" width="{bw}" height="{bh:.1f}" rx="5" fill="{cols[i]}" opacity="0.93"/>')
        s.append(f'  <text x="{bx+bw/2:.1f}" y="{by-6:.1f}" fill="{TEXT}" font-size="11" font-weight="700" text-anchor="middle">{val:.1f}K</text>')
        cx = lx0 + i * gw + gw / 2
        l1, l2 = c.split("\n")
        s.append(f'  <text x="{cx:.1f}" y="{ly0+ph+20}" fill="{GREEN if i == 3 else TEXT}" font-size="11.5" font-weight="700" text-anchor="middle">{html.escape(l1)}</text>')
        s.append(f'  <text x="{cx:.1f}" y="{ly0+ph+34}" fill="{MUTED}" font-size="10" text-anchor="middle">{html.escape(l2)}</text>')
        s.append(f'  <text x="{cx:.1f}" y="{ly0+ph+49}" fill="{GREEN if i == 3 else AMBER}" font-size="10" font-weight="600" text-anchor="middle">{hesit[i]} hesit.</text>')

    s.append(f'  <text x="{lx0+pw/2}" y="424" fill="{GREEN}" font-size="11.5" font-weight="700" text-anchor="middle">Reasoning -61.8% | Hesitations -71.0%</text>')

    # Right panel: Total latency (s) + quality badge
    rx0, ry0 = 562, 130
    ymax_l = 130.0
    s.append(f'  <text x="{rx0+pw/2}" y="112" fill="{TEXT}" font-size="13.5" font-weight="700" text-anchor="middle">Total Probe Latency (s, lower ↓) &amp; Quality</text>')
    for tick in [0, 30, 60, 90, 120]:
        ty = ry0 + ph - (tick / ymax_l) * ph
        s.append(f'  <line x1="{rx0}" y1="{ty:.1f}" x2="{rx0+pw}" y2="{ty:.1f}" stroke="{GRID}" stroke-width="1"/>')
        s.append(f'  <text x="{rx0-10}" y="{ty+4:.1f}" fill="{MUTED}" font-size="11" text-anchor="end">{tick}s</text>')

    for i, c in enumerate(cfgs):
        val = lat_s[i]
        bh = (val / ymax_l) * ph
        bx = rx0 + i * gw + (gw - bw) / 2
        by = ry0 + ph - bh
        s.append(f'  <rect x="{bx:.1f}" y="{by:.1f}" width="{bw}" height="{bh:.1f}" rx="5" fill="{cols[i]}" opacity="0.93"/>')
        s.append(f'  <text x="{bx+bw/2:.1f}" y="{by-6:.1f}" fill="{TEXT}" font-size="11" font-weight="700" text-anchor="middle">{val:.1f}s</text>')
        cx = rx0 + i * gw + gw / 2
        l1, l2 = c.split("\n")
        s.append(f'  <text x="{cx:.1f}" y="{ry0+ph+20}" fill="{GREEN if i == 3 else TEXT}" font-size="11.5" font-weight="700" text-anchor="middle">{html.escape(l1)}</text>')
        s.append(f'  <text x="{cx:.1f}" y="{ry0+ph+34}" fill="{MUTED}" font-size="10" text-anchor="middle">{html.escape(l2)}</text>')
        s.append(f'  <text x="{cx:.1f}" y="{ry0+ph+49}" fill="{GREEN if qual[i] == "4/4" else RED}" font-size="10.5" font-weight="700" text-anchor="middle">{qual[i]} ok</text>')

    s.append(f'  <text x="{rx0+pw/2}" y="424" fill="{GREEN}" font-size="11.5" font-weight="700" text-anchor="middle">2.11x faster (109.1s -&gt; 51.7s) | 3/4 -&gt; 4/4 quality</text>')
    s.append(f'  <text x="84" y="450" fill="{AMBER}" font-size="9.8">*v2.5.0 continuity (b423831e): adds RADIANCE_THINK_MAX_FRAC=0.75 proportional cap, think-freeze walk &amp; allow_trigger GBNF deferral (Track-4 pending).</text>')
    return write_svg("hermes_decisiveness_9d.svg", s)


def chart_pass3_ab_vram() -> Path:
    w, h = 980, 490
    s = svg_header(
        w,
        h,
        "Pass 3 A/B Matrix: Decode Speed, 19K Prefill & VRAM Expert Residency (Historical)",
        "Historical v1.0.0 Pass 3 matrix (s2 / bal / 8K winner; 32K rejected in v1.0.0) | v2.5.0* baseline continuity",
    )

    cfgs = [
        ("p3_base_s4_8k", "s4 / q1 / 8K", 45.08, 871.1, 4.67, False),
        ("p3_s2_q1_8k", "s2 / q1 / 8K", 44.19, 873.3, 9.46, False),
        ("p3_s2_q1_bal_8k", "s2 / bal / 8K ★", 47.70, 875.5, 9.46, True),
        ("p3_s2_q1_bal_16k", "s2 / bal / 16K", 42.83, 1258.0, 5.18, False),
        ("p3_best_sfx", "winner + sfx:on", 46.45, None, 9.46, False),
    ]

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

        dw = (dec / 52.0) * 190
        s.append(f'  <rect x="235" y="{y-4}" width="190" height="20" rx="4" fill="{BG}"/>')
        s.append(f'  <rect x="235" y="{y-4}" width="{dw:.1f}" height="20" rx="4" fill="{GREEN if is_win else BLUE}"/>')
        s.append(f'  <text x="433" y="{y+11}" fill="{TEXT}" font-size="12" font-weight="700">{dec:.2f}</text>')

        if pf is not None:
            pw = (pf / 1400.0) * 170
            s.append(f'  <rect x="510" y="{y-4}" width="170" height="20" rx="4" fill="{BG}"/>')
            s.append(f'  <rect x="510" y="{y-4}" width="{pw:.1f}" height="20" rx="4" fill="{PURPLE}"/>')
            s.append(f'  <text x="688" y="{y+11}" fill="{TEXT}" font-size="12" font-weight="700">{pf:.0f}</text>')
        else:
            s.append(f'  <text x="510" y="{y+11}" fill="{MUTED}" font-size="11" font-style="italic">not run (decode-only)</text>')

        ew = (exp_g / 11.0) * 125
        s.append(f'  <rect x="765" y="{y-4}" width="125" height="20" rx="4" fill="{BG}"/>')
        s.append(f'  <rect x="765" y="{y-4}" width="{ew:.1f}" height="20" rx="4" fill="{TEAL}"/>')
        s.append(f'  <text x="898" y="{y+11}" fill="{TEXT}" font-size="12" font-weight="700">{exp_g:.2f}</text>')

    s.append(f'  <text x="42" y="436" fill="{MUTED}" font-size="10.8">v1.0.0 winner doubled VRAM expert pool (4.67 -&gt; 9.46 GiB/card, 2.03x) via max-num-seqs=2 + balanced MTP placement.</text>')
    s.append(f'  <text x="42" y="458" fill="{AMBER}" font-size="9.9">*v2.5.0 continuity (b423831e): historical v1.0.0 record unchanged; active baseline is v2.4.0 (6.91 GiB/card perm) + v2.5.0 backports (Track-4 pending).</text>')
    return write_svg("pass3_ab_vram_tradeoff.svg", s)


if __name__ == "__main__":
    paths = [
        chart_decode_progression(),
        chart_prefill_progression(),
        chart_agentic_progression(),
        chart_vram_recovery(),
        chart_gpu_profile_skew(),
        chart_v24_ab_matrix(),
        chart_v22_ab_matrix(),
        chart_v21_ab_matrix(),
        chart_hermes_decisiveness(),
        chart_pass3_ab_vram(),
    ]
    for p in paths:
        print(f"OK: {p} ({p.stat().st_size} bytes)")
