# NemoChonk-Flash-422B-r9700-Radiance v2.4.0 Benchmarks

Date: `2026-12-27`  
Hardware: Dual AMD Radeon AI PRO R9700 (`gfx1201`, RDNA 4, `2 × 31.86 GiB`, TP=2, `235 W` / `-70 mV`, PCIe Gen3 ×16 `8.0 GT/s`) + Dual Intel Xeon Platinum 8160 (`48C/96T`, `754.5 GiB` DDR4, Dual-NUMA `2 MiB` THP, AVX-512BW/F, no VNNI/BF16).  
Image: `ghcr.io/drwolfen/nemochonk-flash-422b-r9700-radiance:v2.4.0` (`sha256:2d33bfd0b43cf4675619f48c090bf25ea407da5f19e490cc2669c3aee0dee8c0`, commit `a1b9bafcc018`).  
Baked `v2.4.0` config: `RADIANCE_CPU_TAIL_BALANCE=1`, `RADIANCE_CT_BAL_MIN_ROWS=16`, `RADIANCE_CPU_TAIL_PREFILL_MAX=8192`, `RADIANCE_PREFILL_STAGE_MIN_ROWS=8193`, `RADIANCE_ML5_{MOE,DENSE,SHEXP}_PASS_ROWS=8192`, `RADIANCE_ML5_GDP_PASS_ROWS=4096`, `RADIANCE_ML5_SHEXP_OVERLAP=2`, `RADIANCE_ML5_EARLY_ROUTED_PREP=1`, `RADIANCE_ARENA_MIN_LEVEL=256`, `RADIANCE_MM_PLANE_MAX_ROWS=4096`, `RADIANCE_AR_WRES_REG_MAX_N=8192`, `RADIANCE_MOE_RUN_K3584_MAX_T=32`, `RADIANCE_MOE_RUN_GU_K1536=0`, `RADIANCE_GEMM_I8A8_WIDE_OPT=0`, `RADIANCE_HEAT_DRAFT_MULT=1.0`.

> **CPU Governor Transparency Note:** The Pass 2 3-arm isolated decode probe (`p2_erp1_sh2`, **`68.65 med / 69.13 pk` `c=1`**, **`74.20` `c=2`**, `bit_identical=True [71, 71, 71]`) ran under `scaling_governor=powersave` (matching `v2.3.0`). The full Window #14 release suite (`66.10 med / 66.76 pk` `c=1`, **`79.97` `c=2`**, **`56.27` `114.5K`**, **`2,148.8` `130.1K`**) ran after switching host CPUs to `scaling_governor=performance`. Both datasets are reported side by side below.

## Headline Comparison (`v2.3.0` → `v2.4.0`)

| Metric | `v2.3.0` (`32K/4K`) | **`v2.4.0` (`32K/8K`, Window #14)** | Delta vs `v2.3.0` / vs Stock |
|---|---:|---:|---:|
| `c=1` warm decode median / peak (`tok/s` `↑`) | 58.03 / 62.20 | **66.10 / 66.76** (`68.65 / 69.13`†) | **+13.9% / +7.3%** (**`5.63×`** vs stock `11.75`) |
| `c=1` best decode step (`ms` `↓`) | 33.12 | **28.99** (`31.60`†) | **-12.5%** |
| `c=2` aggregate decode (`tok/s` `↑`) | 66.51 | **79.97** (`[47.61, 44.85]`; `74.20`†) | **+20.2%** (**`6.23×`** vs stock `12.84`) |
| `114.5K` warm decode (`tok/s` `↑`, `100%` hit) | 45.68 | **56.27** (`warm TTFT 0.727s`, `prime 55.27s`) | **+23.2%** (**`6.90×`** vs stock `8.16`) |
| Cold prefill `1.1K` (`1,125t`, `tok/s` `↑`) | 552.2 (`2.04s`) | **561.4** (`2.00s`) | +1.7% (`577–594` @ `512t` in 13B) |
| Cold prefill `1.8K / 4.0K / 6.0K` (`13B`, `tok/s` `↑`) | 1,128.4 / 586.0* / 830.3* | **1,274.7 / 1,808.8 / 2,044.5** | **+13.0% / `3.09×` / `2.46×`** |
| Cold prefill `8.4K` (`8,405t`, `tok/s` `↑`) | 1,001.5 (`8.39s`) | **1,019.4** (`8.25s`) | +1.8% |
| Cold prefill `19.6K` (`19,585t`, `tok/s` `↑`) | 1,829.2 (`10.71s`) | **1,874.3** (`10.45s`, warm **`0.08s` / `131.1×`**) | +2.5% |
| Cold prefill `33.9K` (`33,885t`, `tok/s` `↑`) | 1,876.0 (`18.06s`) | **2,046.5** (`16.56s`, warm `0.15s` / `107.6×`) | **+9.1%** |
| Cold prefill `67.7K` (`67,685t`, `tok/s` `↑`) | 1,925.3 (`35.16s`) | **2,131.7** (`31.75s`, warm **`0.12s` / `264.6×`**) | **+10.7%** |
| Cold prefill `130.1K` (`130,085t`, `tok/s` `↑`) | 1,917.8 (`67.83s`) | **2,148.8** (`60.54s`, warm **`0.17s` / `352.6×`**) | **+12.0%** (`cold dec 52.52`) |
| Agentic 8-turn wall (`s` `↓`, 23 tools) | 81.30 (`1,878` tok) | **78.76** (`1,994` tok, `+116` tok) | **-3.1%** (**`3.79×`** vs stock `298.72s`) |
| Agentic cold T0 TTFT (`s` `↓`) | 27.33 | **24.88** | **-9.0%** |
| Agentic warm T1–T7 TTFT med / mean (`s` `↓`) | 2.50 / 2.53 (`96.6%`) | **2.56 / 2.63** (`96.58%` hit) | parity |
| Agentic warm T1–T7 decode med / mean / pk (`tok/s` `↑`) | 52.41 / 52.43 / 58.11 | **57.82 / 58.47 / 64.51** | **+10.3% / +11.5% / +11.0%** |
| Suffix-assisted decode (`Suite 3` repeats, `tok/s` `↑`) | 86.0–88.8 | **92.1–102.7** | **+15.7%** (`DigitVocabTable` wired) |
| Vision PNG / SVG (`s` `↓`) | 3.36 / 3.69 | **3.65 / 3.26** | SVG **-11.7%**, pass |
| Tools T1 / T2 (`s` `↓`) | 1.91 / 1.31 | **1.67 / 1.11** | **-12.6% / -15.3%**, pass |
| `CPU-TAIL` (`us/L` `↓` / `GB/s` `↑`) | 572.4 / 567.6 (`63.3`) | **549.2 / 550.5 (`62.9 / 62.7`)** | **-4.1% lat**, **`1.3 us` skew**, `0` timeouts (`447K` L) |
| `profile-ops` decode step (`ms/step` `↓`, `blk.0`) | 99.28 (`45.81 + 53.47`) | **88.22 (`53.77 + 34.45`)** | **-11.15%** (wait **`-35.57%`**, `prof_warm 51.28/54.27`) |
| `profile-ops` pure `3.2K` prefill (`ms` `↓`) | 9,285.0 (`ar_wres 4,622.9`) | **4,880.4 (`ar_wres 499.7 / 480.9`)** | **-47.4%** (`ar_wres` **`9.25×–9.61×` faster**) |
| Permanent MoE experts / Arena (`GiB/card`) | 4.86 / 7.84 (`1.07` held) | **6.91 / 6.74 (`552.9 MiB` held)** | **`+2.05 GiB` perm experts** (`22.64 GiB` decode cap) |
| Quality / Low cyber / Stress / Temps (`°C`) | 10/10 · 4/4 · 4/4 · 3/3 · `[95, 105]` | **10/10 · 4/4 · 4/4 · 3/3 · `[94, 105]`** | **All green** (`bit_identical=True`†; `[71, 62, 71]` full‡) |

> `*` `b0_v23compat` (`4,096`-row cap) measured on the same `4,097..6,000` prompts in Window #13B where `v2.3.0` fell into un-staged GPU zero-copy (`586.0` @ `4.0K`, `830.3` @ `6.0K`).  
> `†` Step-1 isolated probe (`probe_p2_erp1_sh2.json`, `governor=powersave`): `c=1 = 68.65 med / 69.13 pk`, `c=2 = 74.20`, `bit_identical=True [71, 71, 71]`.  
> `‡` In the full Window #14 suite (`quality_v2_4.json`), `Suite 3` ran after `10` IQ + `4` cyber prompts populated `draft-suffix` SAM history, causing run 1 to verify an `M=8` suffix batch vs `M=4` on runs 0 & 2 (BF16 batch rounding -> `[71, 62, 71]`; all 3 returned the exact prime list and sum `197`).

## Per-Card VRAM & Elastic Residency Ledger (`31.86 GiB`/card)

| Subsystem | `v2.3.0` (`32K/4K`) | **`v2.4.0` (`32K/8K`)** | Delta |
|---|---:|---:|---:|
| **Already held** (driver context, code objects, AR pools, `ckpt_stage`) | `1.07 GiB` | **`552.94 MiB`** | **`-543 MiB/card`** |
| **Activation arena** (`fixed 44.99 MiB` + `82.19 MiB` scratch) | `7.84 GiB` | **`6.74 GiB`** | **`-1.10 GiB/card`** |
| — Arena usage by step level (`256 / 1024 / 4096 / 8192 / 16384`) | min `1024` | **`216.5 MiB / 535.0 MiB / 1.77 GiB / 3.18 GiB / 4.34 GiB`** | `RADIANCE_ARENA_MIN_LEVEL=256` |
| — Arena lent to expert slab (`256 / 1024 / 4096 / 8192 / 16384`) | `12.40 GiB` @ `<=1024` | **`11.38 / 11.07 / 9.83 / 8.42 / 2.32 GiB`** (`2,089` slots) | **`+5.53 GiB` at `4097..8192`** |
| **Hardware queues** (`3` queues/card @ `35.37 MiB`) | `266.11 MiB` | `266.10 MiB` | unchanged |
| **Elastic pool total** | `14.49 GiB` | **`16.43 GiB`** | **`+1.94 GiB/card`** |
| — **Permanent MoE experts** | `4.86 GiB` | **`6.91 GiB`** | **`+2.05 GiB/card`** (`L92` `52→95` perm, `max 130` dyn) |
| — **Prefill staging ring** | `5.04 GiB` (`>4096t`) | **`4.94 GiB`** (`>8192t`) | lent back for decode |
| — **`fp8` KV cache** (`2 × 262,144` = `524,368` tok) | `4.55 GiB` | **`4.59 GiB`** | lends up to `4.35 GiB` when idle |
| **Total decode expert capacity (`perm + lent`)** | `21.61 GiB` | **`22.64 GiB/card`** | **`+1.03 GiB/card`** |

## Window #13A — Correctness & `8192`-Row Verification

- **Offline Gates (`build_runtime_rc2.log`):** `cargo test --offline --workspace --release` (`-D warnings`) PASS, `audit_cpu_isa.py --mode portable` `0` violations, `docker/llvm-check.sh` PASS, **`232/232` CTests (`100%`, `0` failed)**, `audit_elf_spills.py --diff docs/v2_3_p1/spills_v230_p1.json`: **`DIFF OK: 0 new or increased spills`** (`ct_post_k` chunked LDS `29,460 B <= 48 KiB`, `0` spills).
- **`r4d_selftest`:** Full `666`-row pass in `13A` + targeted re-verification on `60a1dac8` (`ar_wres_i8g`, `moe_mxfp4_relu2_fp8`, `gemm_i8a8_gated`, `router_sigmoid`) and `v240-rc2` (`Window #14` `13C.0`): **`0` failure(s)**.
- **`CPU_TAIL_CHECK=1` (`PREFILL_MAX=8192`, `13a_cputail_check_8k.txt`):** `1,726` layers, **`107,164` checked rows/rank**, Rank 0 `rel l2 1.832e-04` (`max abs 1.953e-03`), Rank 1 `rel l2 2.115e-04` (`max abs 9.766e-04`), **`0` merge timeouts**.
- **In-step GDP checkpointing (`13a_ckpt_proof_on.json`, `50,834 → 50,881` tok):** Cold `26.876s` (`cached=0`) → Warm **`0.791s` (`cached=50,832`, `34.0×` faster)** vs control (`ckpt=off`) `26.726s`.

## Window #13B — 12-Arm Controlled A/B Matrix (Pass 1)

| Arm | `dec_med` | `dec_avg` | `p_512` | `p_1k0` | `p_1k8` | `p_3k2` | `p_4k0` | `p_6k0` | `p_8k0` | `p_33k` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `b0_v23compat` (`4K` cap) | 65.35 | 60.07 | 461.3 | 790.0 | 1,215.9 | 1,637.6 | 586.0 | 830.3 | 1,065.5 | 1,992.9 |
| `bal0_pm24` (`8K` static `PM=24`) | 60.78 | 62.38 | 404.6 | 823.9 | 1,258.1 | 1,735.4 | 1,802.2 | 2,032.5 | 1,069.3 | 2,175.1 |
| `erp0` (`ERP=0`) | 65.95 | 61.92 | 541.3 | 686.1 | 1,117.3 | 1,510.1 | 1,683.2 | 1,934.5 | 1,072.8 | 2,163.0 |
| `erp2` (`ERP=2`, `8K` dyn-bal) | **75.52** | **67.22** | 577.3 | 820.5 | **1,274.7** | 1,570.6 | **1,808.8** | **2,044.5** | 1,074.3 | **2,193.7** |
| `fuseab1` (`FUSE_AB=1`) | 72.63 | 64.42 | 565.8 | 837.9 | 1,186.6 | 1,727.6 | 1,774.9 | 2,055.3 | 1,071.4 | 2,188.2 |
| `mtpfp8kv` (`MTP_FP8_KV=1`) | 63.78 | 62.90 | 572.3 | 833.4 | 1,233.7 | 1,705.6 | 1,813.9 | 2,061.4 | 1,075.3 | 2,185.9 |
| `noar8192` (`AR_WRES<=4096`) | 70.82 | 66.00 | 567.8 | 831.8 | 1,258.5 | 1,633.2 | 1,786.3 | 2,001.4 | 1,066.2 | 2,140.8 |
| `nogu1536` (`GU_K1536=0`) | 64.08 | 60.93 | 568.2 | 795.3 | 1,244.5 | **1,737.0** | **1,835.8** | 2,051.4 | 1,071.4 | 2,187.8 |
| `nowideopt` (`WIDE_OPT=0`) | 60.13 | 61.66 | 560.1 | 696.5 | 1,250.7 | 1,602.4 | 1,812.4 | 2,026.3 | 1,071.7 | 2,187.4 |
| `shexp1` (`SHEXP_OVERLAP=1`) | 66.43 | 62.11 | 532.2 | 804.2 | 1,123.6 | 1,702.0 | 1,728.7 | 2,039.9 | 1,072.1 | **2,236.2** |
| `v24_p4k_erp1` (`4K`, `ERP=1`) | 70.44 | 64.00 | **593.7** | 838.2 | 1,094.9 | 1,714.8 | 592.1 | 848.1 | **1,081.0** | 2,165.2 |
| `v24_p8k_erp1` (`8K`, `ERP=1`) | 63.88 | 58.28 | 586.4 | **839.2** | 1,114.0 | 1,732.4 | 1,733.3 | 2,053.5 | 1,069.0 | 2,183.8 |

## Pass 1 (`Window #13C`) → Pass 2 3-Arm Decode Probe → Window #14

Window #13C caught Pass 1 decode regressions (`warm_decode 54.96`, `c=2 62.14`, `114.5K 41.72`, `19.6K 1,641.3`, `130.1K 1,899.5`). After diagnosing all 5 root causes from `profile-ops` and server logs (see [`docs/retrospective-v2.4.0.md`](retrospective-v2.4.0.md)), the Pass 2 3-arm empirical probe (`governor=powersave`, `bal_min_rows=16`, `d_mult=1.0`, `MAX_T=32`, `GU_K1536=0`, `WIDE_OPT=0`) selected **`p2_erp1_sh2`**:

| Arm | `c=1` Warm Med | `c=1` Peak | `decode_step_ms_best` | `c=2` Aggregate | Determinism (`Suite 3`) | Verdict |
|---|---:|---:|---:|---:|---|---|
| `v2.3.0` (baseline) | 58.03 | 62.20 | 33.12 ms | 66.51 | `True` | Baseline |
| `v240-rc` (Pass 1, `13C`) | 54.96 | 59.11 | — | 62.14 | `False` | Regressed |
| `probe_p2_erp0_sh1` (`ERP=0, SHEXP=1`) | 60.71 | 70.98 | 33.29 ms | 69.32 | — | +4.6% |
| `probe_p2_erp2_sh2` (`ERP=2, SHEXP=2`) | 63.74 | 67.20 | 33.54 ms | 72.83 | — | +9.8% |
| **`probe_p2_erp1_sh2` (`ERP=1, SHEXP=2`) ★** | **68.65** | **69.13** | **31.60 ms** | **74.20** | **`True [71, 71, 71]`** | **Shipped (`a1b9bafc`)** |
| **`Window #14` (`v240-rc2`, `perf` gov) ★** | **66.10** | **66.76** | **28.99 ms** | **79.97** | `[71, 62, 71]`‡ | **Official `v2.4.0`** |

## Pure-Phase `profile-ops` (`Window #14`)

- **Warm decode (`366` `blk.0` steps, `prof_warm 51.28 / 54.27 tok/s`):**
  - Rank 0: compute `53.77 ms/step` + wait `34.45 ms/step` = **`88.22 ms/step`** (**`-11.15%`** vs `v2.3.0` `99.28`, wait **`-35.57%`** vs `53.47 ms/step`; `ar_gather 1.88 ms/step`, `router_sigmoid_gemm_topk_scatter 283.76 ms` total).
  - Rank 1: compute `53.35 ms/step` + wait `34.92 ms/step` = **`88.27 ms/step`** (`0.06%` dual-rank skew; `ar_gather 1.20 ms/step`).
- **Pure `3.2K` prefill (`3,595t`, `1` step):**
  - Rank 0: compute **`4,880.44 ms`** (`wait 560.28 ms`), `ar_wres = 499.66 ms` (Rank 1: `4,894.33 ms`, `ar_wres = 480.90 ms`) — **`-47.4%` (`1.90×` faster)** vs `v2.3.0` `9,285.0 ms` (`ar_wres 4,622.86 ms` → **`9.25×–9.61×` faster**).
- **Pure `6.0K` prefill (`6,736t`, `2` `4096`-chunked `blk.0` GDP passes in `1` engine step):**
  - Rank 0: compute **`6,050.84 ms`** (`wait 570.39 ms`, `ar_wres 904.51 ms`; Rank 1: `6,055.14 ms`, `ar_wres 893.52 ms`).
- **Adaptive draft depth (`12,236` steps in `v2_4_winner_log.txt`):** shares `[1:0.444, 2:0.230, 3:0.326]`, `0` lawless rows; cycle times **`1`-draft `32.72 ms`** (`0.506` acc, `-7.6%`), **`2`-draft `38.96 ms`** (`1.266` acc, `-7.2%`), **`3`-draft `45.64 ms`** (`2.369` acc, `-6.7%`).
