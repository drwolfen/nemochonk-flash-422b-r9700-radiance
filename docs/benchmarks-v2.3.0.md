# NemoChonk-Flash-422B-r9700-Radiance v2.3.0 Benchmarks

Date: `2026-12-26`  
Hardware: Dual AMD Radeon AI PRO R9700 (`gfx1201`, RDNA 4, `2 × 31.86 GiB`, TP=2, `235 W` / `-70 mV`) + Dual Intel Xeon Platinum 8160 (`48C/96T`, `754.5 GiB` DDR4, AVX-512BW/F, no VNNI/BF16).  
Image: `nemochonk-radiance:v230-rc` (`RADIANCE_CPU_TAIL_PREFILL_MAX=4096`, `RADIANCE_CPU_TAIL_PREFILL_MAX_EXPERT_ROWS=24`, `WIDE_R=1`, `PF_MODE=0`, `H0`).

## Headline Comparison (`v2.2.0` → `v2.3.0`)

| Metric | `v2.2.0` (`32K`) | **`v2.3.0` (`32K`)** | Delta |
|---|---:|---:|---:|
| `c=1` warm decode median / peak (`tok/s` `↑`) | 54.81 / 56.40 | **58.03 / 62.20** | **+5.9% / +10.3%** (`4.94×` vs stock) |
| `c=2` aggregate decode (`tok/s` `↑`) | 68.05 | **66.51** | -2.3% (`5.18×` vs stock) |
| `114.5K` warm decode (`tok/s` `↑`, `100%` hit) | 44.34 | **45.68** | **+3.0%** (`5.60×` vs stock) |
| Cold prefill `1.8K` (`1,801t`, `tok/s` `↑`) | 592.0 | **1,128.4** (`1.596s`) | **+90.6%** |
| Cold prefill `2.8K` (`2,836t`, `tok/s` `↑`) | 426.0 | **1,451.2** (`1.954s`) | **3.41×** |
| Cold prefill `3.2K` (`3,214t`, `tok/s` `↑`) | ~426 | **1,558.8** (`2.062s`) | **3.66×** |
| Cold prefill `4.0K` (`4,024t`, `tok/s` `↑`) | ~426 | **1,786.1** (`2.253s`) | **4.19×** |
| Cold prefill `19.6K` (`tok/s` `↑`) | 1,349.7 (`14.51s`) | **1,829.2** (`10.71s`) | **+35.5%** |
| Cold prefill `33.9K` (`tok/s` `↑`) | 1,849.4 (`18.32s`) | **1,876.0** (`18.06s`) | +1.4% |
| Cold prefill `67.7K` (`tok/s` `↑`) | 1,789.4 (`37.82s`) | **1,925.3** (`35.16s`) | **+7.6%** |
| Cold prefill `130.1K` (`tok/s` `↑`) | 1,883.5 (`69.07s`) | **1,917.8** (`67.83s`) | **+1.8%** |
| Warm TTFT `19.6K` (`s` `↓` / hit) | 4.40s (`83.66%`) | **0.10s (`99.99%`)** | **44.0× faster** (`106.4×` vs cold) |
| Warm TTFT `33.9K` (`s` `↓` / hit) | 1.37s (`96.70%`) | **0.13s (`99.96%`)** | **10.5× faster** (`141.1×` vs cold) |
| Warm TTFT `67.7K` (`s` `↓` / hit) | 3.69s (`96.82%`) | **0.13s (`99.99%`)** | **28.4× faster** (`274.8×` vs cold) |
| Warm TTFT `130.1K` (`s` `↓` / hit) | 0.16s (`100.0%`) | **0.16s (`100.0%`)** | parity (`427.9×` vs cold) |
| Agentic 8-turn wall (`s` `↓`) | 97.06 | **81.30** | **-16.2%** (`3.67×` vs stock) |
| Agentic cold T0 TTFT (`s` `↓`) | 30.44 | **27.33** | **-10.2%** |
| Agentic warm T1–T7 TTFT med / mean (`s` `↓`) | 2.78 / — | **2.50 / 2.53** (`96.6%` hit) | **-10.0%** |
| Agentic warm T1–T7 decode med / pk (`tok/s` `↑`) | 50.34 / 57.75 | **52.41 / 58.11** | **+4.1% / +0.6%** |
| `CPU-TAIL` (`us/L` `↓` / `GB/s` `↑`) | 628.9 / 638.2 (`57.6`) | **572.4 / 567.6 (`63.3`)** | **-9.0% lat** (`0` timeouts, 444K layers) |
| `profile-ops` decode step (`ms/step` `↓`) | 100.45 (`358` steps) | **99.28 (`351` steps)** | **-1.2%** (`prof_warm` 50.65/50.69) |
| Vision PNG / SVG (`s` `↓`) | 3.03 / 3.71 | **3.36 / 3.69** | pass |
| Tools T1 / T2 (`s` `↓`) | 1.77 / 1.26 | **1.91 / 1.31** | pass |
| Quality (high) / Low cyber / Stress / Det | 10/10 · 4/4 · 3/3 · `true` | **10/10 · 4/4 · 4/4 low · 3/3 · `true`** | **All green** |

## Window 12A — Correctness & Dead-Zone Proof

- `r4d_selftest`: **`666 rows in 472.7 s, 0 failure(s), 38 skipped`**.
- `CPU_TAIL_CHECK=1` (`PREFILL_MAX=4096`, `T=1806/2846/3500`):
  - `PM=16`: `merge timeouts 0`, `48,404 / 48,409` rows, `rel l2 2.702e-04 / 2.272e-04`.
  - `PM=24`: `merge timeouts 0`, `68,799 / 68,826` rows, `rel l2 1.850e-04 / 1.893e-04`.
- In-step checkpoint (`ckpt_stage: 35.74 MiB/card`, `a prompt's tail snapshot is taken inside its last chunk`):
  - Cold `50,834` tok (`1,682` past `49,152`, inside the old `4,096`-token dead zone): `cached=0, dt=28.457s`.
  - Warm `50,881` tok continuation: **`cached=50,832, dt=0.715s`** (**40× faster**).

## Window 12B — Controlled A/B Matrix

| Arm | `dec_med` | `dec_avg` | `P1K8` (`1801t`) | `P2K8` (`2836t`) | `P3K2` (`3214t`) | `P4K0` (`4024t`) | `P33K` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `pm16_wr1_pf0` | 63.06 | 60.41 | 1,011.0 | 1,300.5 | 1,424.0 | 1,638.0 | 1,984.7 |
| `pm20_wr1_pf0` | 61.29 | 62.73 | 1,100.5 | 1,374.0 | 1,498.8 | 1,712.9 | **1,989.2** |
| **`pm24_wr1_pf0` ★** | **66.96** | **62.73** | **1,128.4** | **1,451.2** | **1,558.8** | **1,786.1** | 1,980.5 |
| `pm32_wr1_pf0` | 71.93 | 63.36 | 945.0 | 1,396.2 | 1,403.4 | 1,747.4 | 1,970.4 |
| `pm24_wr0_pf0` (no wide-R) | 65.31 | 59.07 | 1,006.6 | 1,446.4 | 1,502.8 | 1,802.6 | 1,981.6 |
| `pm24_wr1_pf1` | 58.32 | 59.73 | 1,097.9 | 1,448.8 | 1,554.7 | 1,774.6 | 1,977.5 |
| `pm24_wr1_pf2` | 61.08 | 59.69 | 1,120.6 | 1,452.9 | 1,585.1 | 1,755.9 | 1,975.9 |

### Hesitation Detector A/B (`ab_hes_h0` vs `ab_hes_h1`, `high` effort)

| Arm | IQ | Cyber | `bit_identical` | Tools | `comp / reas` | Verdict |
|---|---:|---:|---:|---:|---:|---|
| **`H0` (`hes=0, sc=0.70, pen_skip=0`)** | 9/10 | **4/4** | **`True`** | 2/2 | 6,971 / 6,218 | **Kept** |
| `H1` (`hes=3, min=384, sc=0.65, pen_skip=1`) | 9/10 | 3/4 (`sigma_yara_ps` empty) | `False` | 2/2 | 5,695 / 4,887 | Rejected |

## Pure-Phase `profile-ops` (`3.2K` Prefill Bottleneck Discovery)

- **Warm decode (`351` steps):** compute `45.80 ms/step`, wait `53.47 ms/step`, total **`99.28 ms/step`** (`-1.2%` vs `v2.2.0` `100.45`, `-11.3%` vs `v2.1.0` `111.97`).
- **Pure `3.2K` prefill (`T=3,199`, `1` step):** `ar_wres_write_read_had_quant_i8g` **`4,622.86 ms`** (`49.8%` — cross-rank AR wait behind MoE!), `moe_gemm_q` `2,189.57 ms`, `moe_gemm_q_relu2_fp8` `2,030.46 ms`, `gemm_nt_q` `204.86 ms`. Next `v2.4.0` target!
