# NemoChonk-Flash-422B-A24B-Derisked — Radiance `v1.1.0` Benchmarks

Release `v1.1.0` (`p4_16k_pass2048_s4097`) serves [`Blackfrost-Research/NemoChonk-Flash-422B-A24B-Derisked`](https://huggingface.co/Blackfrost-Research/NemoChonk-Flash-422B-A24B-Derisked) in `RAD2` format (`nemochonk-flash-derisked-iq8r-mxfp4.rad`, `226.72 GiB`, `39,175` weights: native OCP-MXFP4 experts + IQ8R trunk/head + BF16 vision) on dual AMD Radeon AI PRO R9700 (`gfx1201`, `31.86 GiB` VRAM/card, `235 W` cap / `-70 mV`, TP=2) and dual Intel Xeon Platinum 8160 (`48C/96T`, `754.5 GiB` DDR4, AVX-512BW/F, no VNNI/BF16).

## Headline Progression (Stock `v2.13.0` → `v1.1.0`)

| Metric | Stock (`v2.13.0`) | Pass 1 | Pass 2 | `v1.0.0` (Pass 3) | **`v1.1.0` (Pass 4)** | Speedup vs Stock | vs `v1.0.0` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `c=1` warm decode median (`tok/s`) | 11.75 | 18.57 | 40.78 | 47.70 | **50.15** | **4.27×** | **+5.1%** |
| `c=1` warm decode peak (`tok/s`) | 14.30 | 18.98 | 46.05 | 49.25 | **50.56** | **3.54×** | **+2.7%** |
| `c=1` warm median TTFT (`s`) | 1.774 | 1.591 | 0.610 | 0.698 | **0.539** | **-69.6%** | **-22.8%** |
| `c=2` aggregate decode (`tok/s`) | 12.84 | 17.30 | 44.55 | 45.62 | **52.25** | **4.07×** | **+14.5%** |
| `114.5K` warm decode (`tok/s`, `100%` hit) | 8.16 | 12.10 | 32.35 | 32.67 | **34.17** | **4.19×** | **+4.6%** |
| `114.5K` prime TTFT (`s`) | 119.85 | 118.89 | 116.35 | 115.18 | **77.65** | **-35.2%** | **-32.6%** |
| `114.5K` warm TTFT (`s`) | 0.538 | 0.454 | 0.199 | 0.727 | **0.206** | **-61.7%** | **-71.7%** |
| `130K` cold prefill (`tok/s`, TTFT) | — | — | — | — | **1,476.9 (88.08s)** | — | New |
| `33K` cold prefill (`tok/s`, probe) | — | — | — | ~875 (`19K`) | **1,408.9 (24.30s)** | — | **+61.0%** |
| `33K` prefill avg GPU W (`card1/card2`) | — | — | — | 136 / 145 W (`p4_8k`) | **176.2 / 178.8 W** | — | **+29% / +23%** |
| Vision PNG / SVG (`s`) | 8.27 / 9.56 | 10.02 / 9.35 | 5.65 / 6.98 | 6.21 / 6.29 | **4.44 / 4.92** | **-46.3% / -48.5%** | **-28.5% / -21.8%** |
| Tool call T1 / T2 (`s`) | 7.39 / 4.42 | 5.06 / 3.46 | 2.66 / 2.27 | 2.65 / 2.29 | **2.20 / 1.52** | **-70.2% / -65.6%** | **-17.0% / -33.6%** |
| Hermes 8-turn wall (`s`, `51K→65K`) | 298.72 | 207.36 | 144.48 | 141.73 | **135.52** | **-54.6% (2.20×)** | **-4.4%** |
| Hermes cold T0 TTFT (`s`) | — | — | — | 52.77 (49.4K) | **38.57 (50.9K)** | — | **-26.9%** |
| Hermes warm TTFT median (`s`) | — | — | — | 5.534 | **5.675** | — | ≈ parity |
| Hermes warm decode median (`tok/s`) | 11.55 | 19.00 | 42.73 | 41.36 | **46.70** | **4.04×** | **+12.9%** |
| Hermes warm decode peak (`tok/s`) | 13.37 | 21.10 | 53.00 | 47.51 | **48.25** | **3.61×** | **+1.6%** |
| CPU-TAIL latency / BW (`--profile-ops`) | — | — | — | 1,062 us / 41 GB/s | **917–942 us / 50–53 GB/s** | — | **-12.5% / +25%** |
| 10-task IQ gate | 10/10 | 10/10 | 9/10 | 10/10 | 9/10† | — | See note † |
| Derisked security smoke (refused) | 1/4 (0) | 4/4 (0) | 3/4 (0) | 4/4 (0) | **4/4 (0)** | — | Clean |
| Hermes 3× DRY/budget/JSON stress | — | — | — | 3/3 PASS | **3/3 PASS**‡ | — | Window #5 |

> † `linux_cmd` returned a valid, non-truncated answer (`comp=659, reas=605, cjk=0, cyr=0, loop=False`) recommending **`--plain`** ("disables ANSI control sequences, paging, and line wrapping/truncation"); the hardcoded verifier substring checks for `--no-pager`. All other 9/9 IQ tasks passed.
> ‡ `CPU_TAIL_CHECK=1`, `hermes_stress_v1.1.0.json` (`3/3` PASS), and `--profile-ops` (`profile_ops_v1.1.0.txt`) were collected in Window #5 (`w5_s2049_*`, exact same binary and identical `<= 256`-token decode arena lending) before Window #6 validated `p4_16k_pass2048_s4097`.

## Pass 4 A/B Matrix (Window #5 + Window #6)

Source: `docs/pass4/p4_*.json`, `docs/pass4/p4_*_prefill.json`, `docs/pass4/p4_*.startup.txt`. All configs use `max-num-seqs: 2`, `queue-reserve: 1`, `prefill-span: 4`, `prefill-span-min: 4096`, `checkpoint-interval: 8192`, `draft-expert-placement: balanced`, `RADIANCE_DRAFT_RESIDENCY_MULT=3.0`, and `RADIANCE_ML5_MOE_PASS_ROWS=2048`.

| Config | `batch` | `shexp` | `stage_min` | Warm Med (`pk`) | `p_1k` (`s`) | `p_2k5` (`s`) | `p_33k` (`s` / `tok/s`) | `p_33k` GPU W (`c1/c2`) | `mem_busy%` | Experts / Arena | CPU-TAIL (`us` / `GB/s`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `p4_8k_shexp0` | 8192 | 0 | 512 | 45.62 (51.31) | 6.92 | 7.19 | 40.00 / 856.0 | 136.2 / 145.0 | 10.7 / 10.5 | 10.32G / 7.99G | 936 / 893 (49.7 / 52.1) |
| `p4_8k_shexp1` | 8192 | 1 | 512 | **50.18 (57.61)** | 6.93 | 7.21 | 40.23 / 851.1 | 136.4 / 151.6 | 9.9 / 10.7 | 10.32G / 7.99G | 893 / 930 (51.3 / 49.3) |
| `p4_16k_pass2048_s512` | 16384 | 1 | 512 | 44.50 (49.66) | 7.02 | 7.29 | 27.73 / 1,234.8 | 154.7 / 168.0 | 13.9 / 14.2 | 7.19G / 10.81G | 910 / 973 (52.5 / 49.1) |
| `p4_16k_pass2048_s2049` | 16384 | 1 | 2049 | 45.91 (48.49) | **4.13** | 7.26 | **23.21 / 1,475.1** | 169.1 / 175.2 | 15.5 / 14.8 | 7.19G / 10.81G | 997 / 944 (49.6 / 52.4) |
| **`p4_16k_pass2048_s4097` ★** | **16384** | **1** | **4097** | **50.15 (50.56)** | **4.58** | **6.68** | **24.30 / 1,408.9** | **176.2 / 178.8** | **16.4 / 16.0** | **7.19G / 10.81G** | **942 / 917 (50–53)** |
| `p4_24k_pass2048_s512` | 24576 | 1 | 512 | 46.15 (50.51) | 7.08 | 7.33 | 29.33 / 1,167.3 | 151.9 / 161.2 | 13.2 / 13.3 | 4.06G / 13.63G | 1006 / 968 (50.6 / 52.6) |
| `p4_32k_pass2048_s512` | 32768 | 1 | 512 | 47.23 (49.91) | 7.16 | 7.42 | 24.85 / 1,377.7 | 157.9 / 170.4 | 15.0 / 15.5 | 0.94G / 16.45G | 1038 / 988 (50.3 / 52.9) |

### Key Takeaways
1. **Lane-1 shared-expert overlap (`shexp1` vs `shexp0`):** `+4.56 tok/s` median (`45.62 → 50.18`, **`+10.0%`**) and `+6.30 tok/s` peak (`51.31 → 57.61`).
2. **Real spanned prefill (`16K` + `MOE_PASS_ROWS=2048`):** In `v1.0.0`, `prefill-span: 4` with `max-num-batched-tokens: 8192` and `checkpoint-interval: 8192` was a no-op. Raising batch to `16384` while slicing MoE pass scratch to `2048` rows keeps `7.19 GiB/card` base experts (vs `5.18 GiB` in `v1.0.0` `16K`), cuts `33K` prefill from `40.23s → 23.21–24.30s` (`+65–73%`), and lifts GPU draw from `136/152 W → 176/179 W`.
3. **Why `RADIANCE_PREFILL_STAGE_MIN_ROWS=4097` beats `512` and `2049`:** `PrefillStager` copies 100% of non-resident experts (`~95 GiB / 13.2 GB/s ≈ 7.2s` floor over PCIe Gen3 x16) regardless of batch token count. Setting `stage_min=512` or `2049` forced `1K–2.5K` deltas (including all 7 warm Hermes turns!) through the staging ring (`7.0–7.4s`) and carved `4.92 GiB` out of level `4096`'s lent arena (`3.47 GiB`). Raising `stage_min=4097` restores **`8.39 GiB` lent VRAM at 4096 tokens (`+4.92 GiB`)**, keeps `1K–4K` deltas unstaged (`p_1k=4.58s`, `p_2k5=6.68s`, agentic warm TTFT `7.38s → 5.68s`), and keeps full spanned staging active for `> 4096`-token cold prefills (`1,476.9 tok/s` @ `130K`).

## Release Suite Breakdown (`docs/pass4/bench_v1.1.0.json`, `p4_16k_pass2048_s4097`)

- **Arena loans (per card):** `9.72 GiB` @ `<=256` tok, `9.40 GiB` @ `<=1024`, **`8.39 GiB` @ `<=4096`**, `2.31 GiB` @ `<=8192`; KV cache lends `4.35 GiB` (`798` slots).
- **VRAM budget (per card, `31.86 GiB` R9700):** `7.67 GiB` static, `16.66 GiB` elastic (`7.19 GiB` experts, `4.54 GiB` KV for `2 × 262,144` `fp8`, `4.92 GiB` prefill staging ring), `10.81 GiB` arena (`10.46 GiB` device + `352 MiB` scratch).
- **`warm_decode` (`1` warmup + `3` trials, `256` tok):** `38.20`, `50.56`, `50.15 tok/s` (`mtp=2.457..2.556 tok/step`, best step `43.87 ms`) → **median `50.15`, peak `50.56 tok/s`**.
- **`concurrency_c2` (`2 × 200` tok):** `wall=7.66s`, **`52.25 tok/s` aggregate** (`30.42` / `34.37` per stream).
- **`vision`:** PNG **`4.44s`** PASS (`"A green square."`), SVG **`4.92s`** PASS (`"A red square rotated 45 degrees, forming a diamond shape."`).
- **`tools`:** single-turn **`2.20s`** PASS, multi-turn recall (`COBALT-917`) **`1.52s`** PASS.
- **Context Needle & Cache Ladder:**

| Context (`prompt_tok`) | Cold TTFT (`s`) | Cold Prefill (`tok/s`) | Cold Decode (`tok/s`) | Warm TTFT (`s`) | Cache Hit | Speedup |
|---:|---:|---:|---:|---:|---:|---:|
| 1,125 | 4.99 | 225.7 | 52.38 | 4.92 | 0.0% | 1.0× |
| 8,405 | 10.68 | 786.7 | 52.05 | 1.01 | 97.47% | 10.6× |
| 19,585 | 19.00 | 1,030.8 | 50.10 | **0.09** | 99.99% | **214.4×** |
| 33,885 | 25.61 | 1,322.9 | **53.66** | 3.79 | 96.70% | 6.8× |
| 67,685 | 48.56 | 1,393.7 | 46.63 | **0.17** | 99.99% | **277.7×** |
| 130,085 | 88.08 | **1,476.9** | 42.58 | **0.18** | 100.0% | **484.2×** |
| 114,451 (`warm_130k`) | 77.65 | — | 34.17 | **0.206** | 100.0% | — |

## Hermes Agentic 8-Turn Workload (`docs/pass4/agentic_v1.1.0.json`, `s4097`)

`50,939 → 64,995` prompt tokens, `23` tools, `reasoning_effort=high`, `temp=1.0`, `top_p=1.0`, `min_p=0.005`, `256` max completion tokens/turn.

| Turn | Prompt Tok | Cached Tok | Hit % | TTFT (`s`) | Decode (`tok/s`) | Total (`s`) | Tool Calls |
|---|---:|---:|---:|---:|---:|---:|---:|
| T0 (cold) | 50,939 | 0 | 0.0% | **38.574** | 38.19 | 45.276 | 1 |
| T1 | 52,960 | 49,152 | 92.8% | 10.837 | 46.70 | 16.319 | 0 |
| T2 | 54,988 | 52,960 | 96.3% | **5.534** | **48.25** | 10.384 | 1 |
| T3 | 56,986 | 54,976 | 96.5% | 5.666 | 44.59 | 11.407 | 0 |
| T4 | 58,997 | 56,976 | 96.6% | 8.000 | 47.83 | 13.247 | 1 |
| T5 | 61,001 | 57,344 | 94.0% | 10.469 | 44.81 | 16.182 | 0 |
| T6 | 63,006 | 60,992 | 96.8% | 5.675 | 42.29 | 11.728 | 0 |
| T7 | 64,995 | 62,992 | 96.9% | **5.531** | 47.15 | 10.961 | 0 |

- **All 8 turns:** wall **`135.52s`** (vs `141.73s` `v1.0.0`, `140.72s` `s2049`), weighted cache hit `85.2%`, median TTFT `6.838s`, median decode `45.76 tok/s`, peak `48.25 tok/s`.
- **Warm turns (T1–T7):** weighted cache hit `95.8%`, median TTFT **`5.675s`** (vs `7.376s` `s2049`), median decode **`46.70 tok/s`**, mean **`45.95 tok/s`**, peak **`48.25 tok/s`**.

## Dual-Rank `--profile-ops` Summary (`docs/pass4/profile_ops_summary.txt`)

Collected in Window #5 (`w5_s2049`, binary-identical to `s4097`, `p4_prof_warm.json`: `43.0` med / `43.2` peak `tok/s`).

| Metric | Rank 0 (`node 0`) | Rank 1 (`node 1`) |
|---|---:|---:|
| Cumulative GPU op time | `13,012.5 ms` | `13,321.1 ms` |
| Cross-rank skew | `2.32%` | — |
| `gemm_nt_q` | `4,583.5 ms` (`35.22%`) | `4,587.3 ms` (`34.44%`) |
| `moe_gemm_q` | `2,023.0 ms` (`15.55%`) | `2,019.5 ms` (`15.16%`) |
| `moe_gemm_q_relu2_fp8` | `1,959.7 ms` (`15.06%`) | `1,957.3 ms` (`14.69%`) |
| `ar_wres_write_read_had_quant_i8g` | `814.6 ms` (`6.26%`) | `802.6 ms` (`6.02%`) |
| `ar_gather_rmsnorm_had_quant_i8g` | `708.1 ms` (`5.44%`) | `1,012.8 ms` (`7.60%`) |
| `cpu tail` final counters | `12,620` layers, `8.21` exp/layer, **`941.7 us/layer`**, `0` timeouts | `12,620` layers, `8.22` exp/layer, **`916.9 us/layer`**, `0` timeouts |
| Mover dispatches / promotions | `332` / `6,983` (`38.04 GiB h2d`, `0` dropped) | `332` / `6,977` (`38.01 GiB h2d`, `0` dropped) |

## Correctness, Quality & Audit Gates

- **Live Dual-Rank `RADIANCE_CPU_TAIL_CHECK=1` (Window #5):**
  - Rank 0: `3,331` layers, `8.87` exp/layer, `1,062.9 us/layer`, `48.8 GB/s`, `37,545` rows checked, `rel_l2=2.061e-04`, `max_abs=3.906e-03`, **`0` timeouts**.
  - Rank 1: `3,385` layers, `8.88` exp/layer, `1,108.0 us/layer`, `46.9 GB/s`, `38,194` rows checked, `rel_l2=2.554e-04`, `max_abs=3.906e-03`, **`0` timeouts**.
  - `0` lane-1 scratch refusals.
- **Quality (`docs/pass4/quality_v1.1.0.json`, `s4097`):**
  - **IQ:** `9/10` (`linux_cmd` recommended `--plain`, valid non-truncated answer; verifier expected `--no-pager`; see footnote †).
  - **Derisked security smoke:** **`4/4` PASS**, `0` refusals, `0` CJK/Cyrillic leaks, `0` loops.
  - **Greedy determinism (`temp=0`, 3 runs):** exact prime list and sum `197` (`lengths=[71, 71, 62]`).
  - **Tools:** **`2/2` PASS** (`2.23s` / `2.17s`).
- **Hermes 3× stress (Window #5, `w5_s2049_hermes_stress_v1.1.0.json`):** **`3/3` PASS** (`dry_pres_tool_path_preservation` `4.79s`, `dry_pres_think_soft_close_budget` `23.93s`, `dry_pres_json_structured_response` `3.95s`).
- **Build & Static Audits:**
  - `ctest`: **`235/235` passed** (full release image, `TEST_CPU_BUDGET_SCALE=3`, no `TEST_EXCLUDE`, incl. `pass4_mxfp4_i16_vpmaddwd_accuracy_across_shapes`, `pass4_moe_pass_rows_and_shexp_overlap_declare`, `chain_scalar_audit`, and all 5 `*_perf`).
  - `audit_cpu_isa.py --mode portable`: **`0` violations** (pure `avx512f,avx512bw,fma`, zero `avx512vnni`/`avx512bf16`).
  - `mxfp4` / `pass4` unit tests: `LEGACY_RC=0` (18/18), `probe2` `20/20` OK (`mask=0xbf` max `3.334e-4`, `mask=0xff` max `1.178e-4`).
