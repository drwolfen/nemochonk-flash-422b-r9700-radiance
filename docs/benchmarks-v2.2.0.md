# Benchmarks — NemoChonk-Flash-422B Radiance `v2.2.0`

**Hardware:** Dual AMD Radeon AI PRO R9700 (`gfx1201`, `2 × 31.86 GiB` VRAM, `235 W` / `-70 mV`, PCIe Gen3 x16 `8.0 GT/s`, TP=2) + Dual Intel Xeon Platinum 8160 (`48C/96T`, `754.5 GiB` DDR4, Dual-NUMA 2 MiB THP, AVX-512F/BW, no VNNI/BF16).
**Model:** `Blackfrost-Research/NemoChonk-Flash-422B-A24B-Derisked` (`RAD2`, IQ8R trunk/head + native OCP-MXFP4 experts + BF16 vision, `226.72 GiB`).
**Winning Config (`p2_lag0_suf`, commit `63573768`):** `max-num-batched-tokens: 32768`, `checkpoint-interval: 16384`, `prefix-cache-mib: 32768`, `checkpoint-policy: keep-all`, `checkpoint-slots: 128`, `num-speculative-tokens: 3`, `draft-depth: adaptive`, `draft-depth-stop: 0.85`, `draft-depth-lag: 0`, `draft-hybrid: "on"`, `draft-suffix: "on"`, `RADIANCE_CPU_TAIL_PREFILL_MAX=2048`, `RADIANCE_CPU_TAIL_PREFILL_MAX_EXPERT_ROWS=16`.

## 1. Master Comparison (`v2.2.0` vs Prior Releases)

| Metric | Stock (`v2.13.0`) | `v1.1.0` (`s2049`/`s4097`*) | `v2.0.0` (`32K`) | `v2.1.0` (`32K`) | **`v2.2.0` (`32K`)** | vs `v2.1.0` / vs Stock |
|---|---:|---:|---:|---:|---:|---:|
| Cold prefill `1.1K` (`tok/s`) | — | 209.5 | 218.7 | 223.1 (`5.04s`) | **656.6** (`1.71s`) | **`2.95×`** |
| Cold prefill `8.4K` (`tok/s`) | — | 798.3 | 969.4 | 991.1 (`8.48s`) | **1,005.9** (`8.36s`) | `+1.5%` |
| Cold prefill `19.6K` (`tok/s`) | — | 1,084.3 | 1,288.3 | 1,333.9 (`14.68s`) | **1,349.7** (`14.51s`) | `+1.2%` |
| Cold prefill `33.9K` (`tok/s`) | — | 1,347.7 | 1,585.6 | 1,613.0 (`21.01s`) | **1,849.4** (`18.32s`) | **`+14.7%`** |
| Cold prefill `67.7K` (`tok/s`) | — | 1,364.7 | 1,751.1 | 1,782.2 (`37.98s`) | **1,789.4** (`37.82s`) | `+0.4%` |
| Cold prefill `130.1K` (`tok/s`) | — | 1,510.6 | 1,873.4 | 1,881.3 (`69.15s`) | **1,883.5** (`69.07s`) | `0.16s` warm (**`433.9×`**) |
| `c=1` warm median (`tok/s`) | 11.75 | 46.58 / 50.15 | 46.47 | 48.56 | **54.81** | **`+12.9%` / `4.66×`** |
| `c=1` peak (`tok/s`) | 14.30 | 50.75 / 50.56 | 47.93 | 49.04 (`55.91`†) | **56.40** (`57.58`†) | **`+15.0%` / `3.94×`** |
| `c=2` aggregate (`tok/s`) | 12.84 | 52.25 | 52.76 | 61.19 | **68.05** (`[40.32, 38.82]`) | **`+11.2%` / `5.30×`** |
| `114.5K` warm (`tok/s`) | 8.16 | 34.17 | 35.30 | 39.44 | **44.34** (`prime 61.71s`) | **`+12.4%` / `5.43×`** |
| Agentic 8-turn wall (`s`) | 298.72 | 140.73 / 135.52 | 123.86 | 123.52 | **97.06** | **`-21.4%` / `3.08×`** |
| Agentic cold T0 TTFT (`s`) | — | 40.99 / 38.57 | 34.56 | 33.92 | **30.44** | **`-10.3%`** |
| Agentic warm T1–T7 TTFT med (`s`) | — | 7.38 / 5.68 | 5.81 | 5.63 | **2.78** (`mean 3.97s`, `95.2%` hit) | **`2.03×` faster** |
| Agentic warm decode med / mean / pk | 11.55 / — / 13.37 | 43.78/46.15 · 46.70/48.25 | 43.93 / 44.62 / 52.55 | 46.16 / 47.01 / 55.68 | **50.34 / 51.33 / 57.75** | **`+9.1%` med / `+3.7%` pk** |
| Vision PNG / SVG (`s`) | 8.27 / 9.56 | 4.44 / 4.92 | 5.23 / 5.84 | 3.95 / 5.11 | **3.03 / 3.71** | **`-23.3%` / `-27.4%`** |
| Vision multi-turn cache (JPEG) | — | — | — | — | **4.17s → 1.67s (`2.50×`)** | New-session `2.39s` (`1.74×`) |
| Tool call T1 / T2 (`s`) | 7.39 / 4.42 | 2.20 / 1.52 | 1.98 / 1.51 | 2.39 / 2.38 | **1.77 / 1.26** | **`-25.9%` / `-47.1%`** |
| `CPU-TAIL` (`us/L` / `GB/s`) | — | 917–942 / 50–53 | 948–1,001 | 716–729 / 58.2–59.1 | **628.9 / 638.2 (`57.6 / 56.8`)** | **`-12.2%` lat; R0 < R1** |
| `already held` / Perm experts / `decode_pool` | — | — / 7.19 / 16.91 | — / 0.58 / 15.54 | 1.89 / 3.69 / 20.51 | **1.00 / 4.98 / 21.73 GiB** | **`-911 MiB` held / `+1.30` exp** |
| `profile-ops` step (`ms/step`, `blk.0` denom) | — | 117.92 | 123.65 | 111.97 (`352` steps) | **100.45 (`358` steps)** | **`-10.3%`** (`ar_gather -41.6%`) |
| IQ / Cyber (refused) / Stress / Det | 10/10 · 1/4 (0) | 9/10 · 4/4 (0) · 3/3 | 9/10 · 3/4 (0) · 3/3 | 10/10 · 4/4 (0) · 3/3 | **10/10 · 4/4 (0) · 3/3 · `true`**‡ | **All green** |
| Peak junction temps (`°C`) | — | — | `[96, 105]` | `[94, 105]` | **`[93, 103]`** | `-2°C` cooler |

> `*` `v1.1.0` `s2049` agentic ran `140.73s` (`7.38s` warm TTFT, `43.78/46.15`, `46.58/50.75` `c=1`); `s4097` ran `135.52s` (`46.70/48.25`, `50.15/50.56` `c=1`).
> `†` `11B-p2` warm probe: `warm_p2_lag0_suf` `57.36 med / 57.58 pk` (`decode_step_ms_best = 33.36 ms`); `warm_p2_base` `58.95 / 62.66`.
> `‡` Re-run `docs/v2_2_p2/quality_v2_2_r2.json` passed **`10/10` IQ, `4/4` cyber (`0` refused), `bit_identical=true`, `2/2` tools** (`R2_RC=0`). Initial `11C` run hit `quality_rc=1` (`9/10` IQ valid `--plain`, `2/4` cyber `shellcode_disasm`/`sigma_yara_ps` stochastic `temp=1.0` + `reasoning_effort=high` clipping `4096` `max_tokens` inside `<think>`). Separate `reasoning_effort=low` (production Hermes setting) cyber probe passed **`4/4`**, all `finish=stop`.

## 2. Pass 2 (`11B-p2`) 6-Arm High-Entropy A/B Matrix (`v220-p2`)

Prompts: `P1K7 = 1,806t` C++, `P2K5 = 2,846t` C++, `P33K = 34,239t`. All arms: `4.98 GiB/card` perm experts, `1,023.8 MiB` already held, `7.84 GiB` arena.

| Label | Config | `dec_med` | `dec_avg` | `p1k7` (`tok/s` / `s`) | `p2k5` (`tok/s` / `s`) | `p33k` (`tok/s`) | `33k_dec` |
|---|---|---:|---:|---:|---:|---:|---:|
| `p2_base` | `PM=0, lag=1, s85, suf=off` | 47.12 | 44.86 | 309.9 (`5.82s`) | 448.5 (`6.34s`) | 1,788.0 | 34.00 |
| `p2_pm8` | `PM=8, lag=1, s85, suf=off` | 52.59 | 48.62 | 479.6 (`3.77s`, `1.55×`) | 449.9 (`6.33s`) | 1,925.7 | 36.41 |
| `p2_pm16` | `PM=16, lag=1, s85, suf=off` | 47.66 | 45.93 | **622.2 (`2.90s`, `2.01×`)** | 450.3 (`6.32s`) | **1,966.9 (`+10.0%`)** | 38.20 |
| `p2_lag0_s75` | `PM=16, lag=0, s75, suf=off` | 47.62 | 46.76 | 619.8 (`2.92s`) | 448.9 (`6.34s`) | 1,952.4 | 37.45 |
| `p2_lag0_s85` | `PM=16, lag=0, s85, suf=off` | 51.80 | 50.54 | 620.8 (`2.91s`) | 450.0 (`6.33s`) | 1,950.6 | 31.22 |
| **`p2_lag0_suf` ★** | **`PM=16, lag=0, s85, suf=on`** | **52.84** | **52.25 (`+16.5%`)** | **620.2 (`2.92s`, `2.00×`)** | 450.4 (`6.32s`) | 1,960.7 | **41.56 (`+22.2%`)** |

## 3. Pass 1 (`11B-p1`) Warm & Config Sweep (`v220-p1`, Pre-`rad_block_moe_q` Unblock)

| Label | `dec_med` | `dec_avg` | `p1k7` | `p2k5` | `p33k` | Notes |
|---|---:|---:|---:|---:|---:|---|
| `v22_base` | 45.76 | 45.96 | 479.7 | 628.9 | 1,770.7 | `warm`: **`59.26 / 59.45`** |
| `v22_t22` | 47.94 | 45.66 | 486.1 | 630.8 | 1,788.2 | Rejected (`23` workers wins) |
| `v22_k4_s85` | 47.32 | 46.26 | 480.7 | 633.3 | 1,780.2 | Rejected (`warm`: **`51.76 / 53.33`**, `-7.50`) |
| `v22_hyb_off` | 48.56 | 48.23 | 483.6 | 630.5 | 1,790.7 | Rejected vs `lag=0` / `suf=on` |
| `v22_lag0` | 51.43 | 49.13 | 473.5 | 622.4 | 1,800.8 | Promoted to `11B-p2` |
| `v22_suf_on` | 51.49 | 48.96 | 485.4 | 631.2 | 1,778.1 | `warm`: `56.70 / 58.08`; promoted |

## 4. `profile-ops` Per-Step Comparison (Rank 0, Exact `blk.0` Calls Denominator)

| Metric | `v2.1.0` (`352` steps) | **`v2.2.0` (`358` steps)** | Delta |
|---|---:|---:|---:|
| `prof_warm` median / peak (`tok/s`) | 44.99 / 47.58 | **47.70 / 50.03** | **`+6.0% / +5.1%`** |
| Compute `ms/step` | 48.718 | **43.977** | **`-9.7%`** |
| Host / CPU-TAIL / AR wait `ms/step` | 63.250 | **56.475** | **`-10.7%`** |
| **Total `ms/step`** | 111.968 | **100.452** | **`-10.3%`** |
| `ar_gather_rmsnorm_had_quant_i8g` (`ms/step`) | 1.872 (`658.85 ms`) | **1.093 (`391.41 ms`)** | **`-41.6%`** |
| `ar_wres*` (`ms/step`) | 2.466 (`867.90 ms`) | **2.372 (`849.21 ms`)** | `-3.8%` |

## 5. Durability, Vision Cache & Verification Gates

- **P0 Prefix Cache 3-Cycle Durability (`~17,031` tok, `checkpoint-interval: 16384`, `keep-all`, `128` slots):**
  - Cycle 1 (cold): `start=51s`, `ttft=13.657s`, `cached=0`, saved **`220.9 MB`** (`220,867,152 B`).
  - Cycle 2 (restart, primary retained): `start=51s`, `alive_exists=true`, **`ttft=3.710s`, `cached=16384`**, rotated `.bak` (`220,867,152 B`).
  - Cycle 3 (corrupted primary via `busybox dd`): `start=51s`, fell back to `.bak`, **`ttft=3.733s`, `cached=16384`**.
- **P6 Live Pixtral Vision Cache (JPEG `4,570 B`):**
  - Log: `I vision cache reused 1 image(s), 1598104 bytes retained`, `swscaler_warning_lines: 0`.
  - Turn 1: `4.172s` → Turn 2 same session (new prompt): **`1.671s` (`2.50×`)** → Turn 3 new session (`DecodeCache`): **`2.393s` (`1.74×`)**.
- **Adaptive Draft (`10,004` steps):** `drafts/row 1.878`, `rounds/step 1.882`, depth shares **`[1:0.445 2:0.232 3:0.323]`** (`1: 37.1 ms / 0.542 acc`, `2: 44.6 ms / 1.267 acc`, `3: 52.2 ms / 2.336 acc`).
- **`CPU_TAIL_CHECK=1`:**
  - `decode_share1`: `rel l2 2.002e-04 / 1.945e-04`, `0` timeouts.
  - `T=1827 PM=8`: `rel l2 2.111e-04 / 1.795e-04`, `0` timeouts.
  - `T=1797 PM=16` (shipped winner): **`rel l2 2.101e-04 / 2.471e-04`**, `max abs 9.766e-04`, `0` timeouts.
- **CPU-TAIL Production Run (`366,287` layers):** **`628.9 / 638.2 us/L`** (`57.6 / 56.8 GB/s`), `0` merge timeouts (Rank 0 now beats Rank 1 by `9.3 us/L`).
- **Build & Test Gates:** `cargo test --offline --workspace --release` (`-D warnings`) PASS, `audit_cpu_isa.py --mode portable` `0` violations, `docker/llvm-check.sh` PASS, `r4d_selftest` **`666 rows in 430.7 s, 0 failure(s), 38 skipped`**, `audit_elf_spills.py` `DIFF OK: 0 new or increased spills` across `libr4d.so` (`11,598`), `libgeneric.so` (`1,423`), `spechub.so` (`10`), `glm.so` (`9`); `ct_merge_k` cold-fallback `sgpr_spill 7→8` waived (`priv=0, vgpr_spill=0`). CTest: `230/230` (`v220-p2` runtime export, `chain_scalar_audit` `921.30s` passed on `63573768`; `232/232` on `v220-p1`).
