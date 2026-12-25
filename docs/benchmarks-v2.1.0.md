# Benchmarks — NemoChonk-Flash-422B Radiance `v2.1.0`

**Hardware:** Dual AMD Radeon AI PRO R9700 (`gfx1201`, `2 × 31.86 GiB` VRAM, `235 W` / `-70 mV`, PCIe Gen3 x16 `8.0 GT/s`, TP=2) + Dual Intel Xeon Platinum 8160 (`48C/96T`, `754.5 GiB` DDR4, Dual-NUMA 2 MiB THP, AVX-512F/BW, no VNNI/BF16).
**Model:** `Blackfrost-Research/NemoChonk-Flash-422B-A24B-Derisked` (`RAD2`, IQ8R trunk/head + native OCP-MXFP4 experts + BF16 vision, `226.72 GiB`).
**Winning Config (`p2_share1`, commit `2f412c6c`):** `max-num-batched-tokens: 32768`, `checkpoint-interval: 16384`, `num-speculative-tokens: 3`, `draft-depth: adaptive`, `draft-depth-stop: 0.85`, `RADIANCE_ML5_DENSE_PASS_ROWS=4096`, `RADIANCE_ML5_SHEXP_PASS_ROWS=4096`, `RADIANCE_ARENA_HOLD_MS=50`, `RADIANCE_MOE_RUN_K3584_MAX_T=32`, `RADIANCE_GDP_CHUNK_SCRATCH_MAX_M=4096`, `RADIANCE_CPU_TAIL_GPU_SHARE=1`, `RADIANCE_CPU_TAIL_GPU_MIN_HOST=5`, `RADIANCE_CPUTAIL_DN_CHUNK=32`.

## 1. Master Comparison (`v2.1.0` vs Prior Releases)

| Metric | Stock (`v2.13.0`) | `v1.1.0` (`s2049` / `s4097`*) | `v2.0.0` (`32K`) | **`v2.1.0` (`32K`)** | vs `v2.0.0` / vs `v1.1.0` / vs Stock |
|---|---:|---:|---:|---:|---:|
| Cold prefill `1.1K` (`tok/s`) | — | 209.5 (`5.37s`) | 218.7 (`5.14s`) | **223.1** (`5.04s`) | `+2.0%` / `+6.5%` |
| Cold prefill `8.4K` (`tok/s`) | — | 798.3 (`10.53s`) | 969.4 (`8.67s`) | **991.1** (`8.48s`) | `+2.2%` / **`+24.1%`** |
| Cold prefill `19.6K` (`tok/s`) | — | 1,084.3 (`18.06s`) | 1,288.3 (`15.20s`) | **1,333.9** (`14.68s`) | `+3.5%` / **`+23.0%`** |
| Cold prefill `33.9K` (`tok/s`) | — | 1,347.7 (`25.14s`) | 1,585.6 (`21.37s`) | **1,613.0** (`21.01s`) | `+1.7%` / **`+19.7%`** |
| Cold prefill `67.7K` (`tok/s`) | — | 1,364.7 (`49.60s`) | 1,751.1 (`38.65s`) | **1,782.2** (`37.98s`) | `+1.8%` / **`+30.6%`** |
| Cold prefill `130.1K` (`tok/s`) | — | 1,510.6 (`86.11s`) | 1,873.4 (`69.44s`) | **1,881.3** (`69.15s`) | `+0.4%` / **`+24.5%`** |
| `130.1K` warm TTFT (`s`) / speedup | — | 0.18s | — | **0.17s** (`398.8×`, `100%` hit) | — |
| `c=1` warm median (`tok/s`) | 11.75 | 46.58 (`s2049`) / 50.15 (`s4097`*) | 46.47 | **48.56** | **`+4.5%`** / `+4.3%` (`s2049`) / **`4.13×`** |
| `c=1` peak (`tok/s`) | 14.30 | 50.75 (`s2049`) / 50.56 (`s4097`*) | 47.93 | **49.04** (`55.91`†) | `+2.3%` / **`3.43×`** |
| `c=2` aggregate (`tok/s`) | 12.84 | 52.25 | 52.76 | **61.19** (`[35.89, 34.38]`) | **`+16.0%`** / **`+17.1%`** / **`4.77×`** |
| `114.5K` warm (`tok/s`) | 8.16 | 34.17 | 35.30 | **39.44** (`prime 61.79s`) | **`+11.7%`** / **`+15.4%`** / **`4.83×`** |
| Agentic 8-turn wall (`s`) | 298.72 | 140.73 (`s2049`) / 135.52 (`s4097`*) | 123.86 | **123.52** | **`-0.3%`** / `-12.2%` / **`2.42×`** |
| Agentic cold T0 TTFT (`s`) | — | 40.99 (`s2049`) | 34.56 | **33.92** | **`-1.8%`** / **`-17.2%`** |
| Agentic warm T1–T7 TTFT med (`s`) | — | 7.38 (`s2049`) | 5.81 | **5.63** (`mean 6.56s`) | **`-3.1%`** / **`-23.7%`** |
| Agentic warm decode med / mean / pk | 11.55 / — / 13.37 | 43.78 / — / 46.15 (`s2049`) | 43.93 / 44.62 / 52.55 | **46.16 / 47.01 / 55.68** | **`+5.1%` med / `+6.0%` pk** |
| Vision PNG / SVG (`s`) | 8.27 / 9.56 | 4.44 / 4.92 | 5.23 / 5.84 | **3.95 / 5.11** | **`-24.5%` / `-12.5%`** |
| Tool call T1 / T2 (`s`) | — | 2.20 / 1.52 | 1.98 / 1.51 | **2.39 / 2.38** | pass |
| IQ / Cyber (refused) / Stress | 10/10 · 1/4 (0) | 9/10 · 4/4 (0) · 3/3 | 9/10 · 3/4 (0) · 3/3 | **10/10 · 4/4 (0) · 3/3** | **All green** |
| `CPU-TAIL` (`us/L` / `GB/s`) | — | 917–942 / 50–53 | 948–1,001 / — | **716–729 / 58.2–59.1** (`705.8 / 63.6`‡) | **`-24%` to `-28%` latency** |
| Permanent experts / `decode_pool` | — | 7.19 GiB / 16.91 GiB | 596.62 MiB** / 15.54 GiB | **3.69 GiB / 20.51 GiB** | **`+3.1 GiB` perm / `+5.0 GiB` pool** |
| Peak junction temps (`°C`) | — | — | `[96, 105]` | **`[94, 105]`** | `<108°C` safe |

> `*` Note (fixes `v2.0.0` doc discrepancy): `v1.1.0` `s2049` (`docs/pass4/w5_s2049_agentic_v1.1.0.json`) ran `140.73s` (`7.38s` warm TTFT, `43.78 med / 46.15 pk`, `46.58 med / 50.75 pk` `c=1`); `s4097` ran `135.52s` (`46.70 med / 48.25 pk`, `50.15 med / 50.56 pk` `c=1`).
> `**` Note (fixes `v2.0.0` doc discrepancy): `v2.0.0` winner logs recorded `596.62 MiB` permanent experts (not `8.39 MiB`).
> `†` `55.91 tok/s` (`39.97 ms` step) achieved in `10B-warm` `warm_p2_share1` trial 1. `‡` `705.8 us/L @ 63.6 GB/s` in `10B` `p2_share1`.
> Determinism check: `bit_identical: false` (`[71, 62, 71]`, exact prime list and sum `197`; unchanged async-mover behavior).

## 2. Pass 1 (`9B`) & Pass 2 (`10B`) A/B Matrices (`32K`, `temp=0.2` quick probe)

### Pass 1 (`9B` — VRAM Arena Recovery & Draft Timer Fix)

| Label | `dec_med` | `dec_avg` | `p2k5` | `p33k` | `33k_dec` | `experts` | `arena` | `ct_exp/L` | `ct_us/L` | `tok/step` | `maxT` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `p1_v200_ref` | 43.16 | 41.07 | 599.0 | 1,747.0 | 35.92 | 1,022.40 MiB | 10.74 GiB | 8.87 | 993.7 | 2.475 | `[93, 102]` |
| `p1_e1_e4_base` | **44.73** | 42.43 | 591.3 | 1,769.4 | 32.98 | 3.09 GiB | 8.75 GiB | 8.73 | 954.2 | 2.488 | `[99, 107]` |
| `p1_e6_gpu_share1` | 44.22 | **43.35** | 594.4 | 1,742.9 | 35.08 | 3.09 GiB | 8.75 GiB | 8.10 | 871.3 | 2.487 | `[96, 104]` |
| `p1_e6_gpu_share2` | 43.32 | 42.14 | 600.1 | 1,762.4 | 31.01 | 3.09 GiB | 8.75 GiB | 7.65 | **834.9** | 2.565 | `[99, 105]` |
| `p1_e5_mtp_shexp` | 42.99 | 41.07 | 592.1 | 1,773.3 | 34.77 | 3.09 GiB | 8.75 GiB | 9.10 | 1,001.7 | 2.535 | `[96, 104]` |
| `p1_e7_mtp_k4_s85` | 40.60 | 42.75 | 599.1 | 1,755.4 | 34.70 | 3.09 GiB | 8.75 GiB | 9.63 | 1,083.9 | 2.729 | `[96, 104]` |
| `p1_e7_mtp_k4_s80` | 42.37 | 41.24 | 589.2 | 1,760.0 | 35.19 | 3.09 GiB | 8.75 GiB | 9.26 | 1,020.2 | 2.736 | `[98, 105]` |
| `p1_e7_draft_mult5` | 43.77 | 42.34 | 588.7 | **1,776.7** | **36.12** | 3.09 GiB | 8.75 GiB | 9.03 | 985.7 | 2.513 | `[96, 103]` |
| `p1_dl_min_65` | 40.53 | 40.14 | 594.5 | 1,773.1 | 34.85 | 3.09 GiB | 8.75 GiB | 8.50 | 931.7 | 2.491 | `[99, 106]` |
| `p1_16k_compare` | 46.48 | 44.08 | 604.2 | 1,492.3 | 35.04 | 7.76 GiB | 4.94 GiB | 7.77 | 874.5 | 2.477 | `[96, 102]` |

### Pass 2 (`10B` — `gdp_chunk` Scratch Cap + AVX-512BW `R=1, WRows=8` MXFP4 + `DN_CHUNK=32`)

| Label | `dec_med` | `dec_avg` | `p2k5` | `p33k` | `33k_dec` | `experts` | `arena` | `ct_exp/L` | `ct_us/L` | `GB/s` | `tok/step` | `maxT` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `p2_base` | 45.57 | 45.78 | 606.0 | 1,769.5 | **39.15** | 3.69 GiB | 8.19 GiB | 8.37 | 789.1 | 62.1 | 2.420 | `[91, 102]` |
| **`p2_share1` ★** | 47.43 | **46.73** | 611.7 | **1,774.0** | 35.95 | 3.69 GiB | 8.19 GiB | 7.68 | **705.8** | **63.6** | 2.418 | `[95, 103]` |
| `p2_share2` | 35.01 | 37.13 | 607.4 | 1,770.7 | 30.77 | 3.69 GiB | 8.19 GiB | 6.98 | 741.5 | 55.1 | 2.434 | `[95, 104]` |
| `p2_fuse_ab1` | 46.33 | 43.99 | 601.9 | 1,759.2 | 32.93 | 3.69 GiB | 8.19 GiB | 7.85 | 754.9 | 60.9 | 2.430 | `[97, 106]` |
| `p2_dn64` | 42.34 | 40.52 | 609.7 | 1,768.6 | 37.19 | 3.69 GiB | 8.19 GiB | 7.55 | 799.8 | 55.2 | 2.408 | `[99, 106]` |
| `p2_k4_s85_sh1` | **47.56** | 44.07 | **614.2** | 1,765.8 | 36.89 | 3.68 GiB | 8.19 GiB | 7.85 | 874.8 | 52.5 | 2.621 | `[97, 106]` |
| `p2_k4_s80_sh1` | 42.78 | 40.70 | 609.8 | 1,758.8 | 29.76 | 3.68 GiB | 8.19 GiB | 7.99 | 865.4 | 54.0 | 2.682 | `[96, 103]` |

## 3. `profile-ops` Per-Step Comparison (Rank 0, Normalized to 36 Routed Layers)

| Metric | `v1.1.0` | `v2.0.0` | `v2.1.0-p1` | **`v2.1.0` (`p2_share1`)** |
|---|---:|---:|---:|---:|
| `prof_warm` median / peak (`tok/s`) | 43.00 / 43.20 | 40.53 / 42.13 | 39.43 / 41.26 | **44.99 / 47.58** |
| Compute `ms/step` | 37.120 | 39.311 | 37.054 | 46.213* |
| Host / CPU-TAIL / AR wait `ms/step` | 80.800 | 84.339 | 84.621 | **59.997 (`-29.1%`)** |
| **Total `ms/step`** | 117.919 | 123.650 | 121.675 | **106.210 (`-14.1%`)** |
| `ar_gather_rmsnorm_had_quant_i8g` (`ms/step`) | 2.020 | 3.265 | 2.411 | **1.775 (`-45.6%`)** |
| `gemm_nt_q` (`ms/step`) | 13.075 | 12.929 | 12.972 | 13.085 |
| `logits_gemm` (`ms/step`) | 1.777 | 1.767 | 1.774 | 1.774 |
| `gdp_update` (`ms/step`) | 0.819 | 0.800 | 0.804 | 0.809 |

> `*` With `RADIANCE_CPU_TAIL_GPU_SHARE=1`, 1 high-row-count host expert per layer runs on the GPU concurrently with CPU-TAIL, shifting ~9 ms of work from CPU wait into GPU `moe_gemm_q*` and cutting total wall time per step by `15.47 ms` (`-12.7%` vs P1, `-14.1%` vs `v2.0.0`).

## 4. `9D` Hermes Parameter Decisiveness Probe

| Config (`temp=1.0, top_p=1.0, min_p=0.005`) | Reasoning chars | Content chars | Hesitation hits | Quality (`ok/4`) | Total latency (`s`) |
|---|---:|---:|---:|---:|---:|
| `high_b4096_pp0` (old live default) | 18,786 | 1,137 | 31 | 3/4 (`debug_c` hit length) | 109.11 |
| `high_b2048_pp0` | 15,263 | 2,313 | 24 | 4/4 | 95.58 |
| `high_b2048_pp01` (`presence_penalty=0.1`) | 17,200 | 2,348 | 26 | 4/4 | 105.89 |
| **`low_b2048_pp0` (new `v2.1.0` default)** | **7,167 (`-61.8%`)** | **1,816** | **9 (`-71.0%`)** | **4/4** | **51.70 (`2.11×` faster)** |

## 5. Verification Gates
- `cargo test --offline --workspace --release` (`-D warnings`): **PASS**.
- `audit_cpu_isa.py --mode portable`: **`0` violations** across all binaries and `librad_rust.a`.
- `llvm-check.sh`: **PASS**.
- Full CTest suite on `2f412c6c`: **`232/232` PASS** (`chain_scalar_audit` `1160.80s`, `kbench_ref` `721.32s`, `engine_e2e_test` `292.12s`, `hostbench_test_perf` `2.50s` rerun / `2.40s` in runtime build).
- `r4d_selftest`: **`666/666`, `0 failure(s)`, `38 skipped`**.
- `audit_elf_spills.py`: **`0` new spills/scratch** on `moe_mxfp4_run_k512_kernel`, `ct_post_k`, or any TP=2 NemoChonk kernel.
- `CPU_TAIL_CHECK=1`: `share1` `rel l2 2.647e-04 / 2.063e-04`, `0` merge timeouts; `362,402` layers in Window #10C with **`0` merge timeouts** and **`0` OOMs**.
