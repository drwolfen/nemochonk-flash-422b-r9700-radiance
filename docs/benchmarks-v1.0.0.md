# NemoChonk-Flash-422B-A24B-Derisked — Radiance `v1.0.0` Benchmarks

Release `v1.0.0` (`p3_s2_q1_bal_8k`) serves [`Blackfrost-Research/NemoChonk-Flash-422B-A24B-Derisked`](https://huggingface.co/Blackfrost-Research/NemoChonk-Flash-422B-A24B-Derisked) in `RAD2` format (`nemochonk-flash-derisked-iq8r-mxfp4.rad`, `226.72 GiB`, `39,175` weights: native OCP-MXFP4 experts + IQ8R trunk/head + BF16 vision) on dual AMD Radeon AI PRO R9700 (`gfx1201`, `31.86 GiB` VRAM/card, `235 W` cap / `-70 mV`, TP=2) and dual Intel Xeon Platinum 8160 (`48C/96T`, `754.5 GiB` DDR4, AVX-512BW/F, no VNNI/BF16).

## Headline Progression (Stock `v2.13.0` → `v1.0.0`)

| Metric | Stock (`v2.13.0`) | Pass 1 (`v1.0.0-p1`) | Pass 2 (`v1.0.0-p2`) | Pass 3 (`v1.0.0`) | Speedup vs Stock |
|---|---:|---:|---:|---:|---:|
| `c=1` warm decode median (`tok/s`) | 11.75 | 18.57 | 40.78 | **47.70** | **4.06×** |
| `c=1` warm decode peak (`tok/s`) | 14.30 | 18.98 | 46.05 | **49.25** | **3.44×** (4.19× vs med) |
| `c=1` warm median TTFT (`s`) | 1.774 | 1.591 | 0.610 | **0.698** | **-60.7%** |
| `c=2` aggregate decode (`tok/s`) | 12.84 | 17.30 | 44.55 | **45.62** | **3.55×** |
| `114.5K` warm decode (`tok/s`, `100%` hit) | 8.16 | 12.10 | 32.35 | **32.67** | **4.00×** |
| `114.5K` prime TTFT (`s`) | 119.85 | 118.89 | 116.35 | **115.18** | -3.9% |
| `114.5K` warm TTFT (`s`) | 0.538 | 0.454 | 0.199 | 0.727 | — |
| Vision PNG / SVG (`s`) | 8.27 / 9.56 | 10.02 / 9.35 | 5.65 / 6.98 | **6.21 / 6.29** | -24.9% / -34.2% |
| Tool call T1 / T2 (`s`) | 7.39 / 4.42 | 5.06 / 3.46 | 2.66 / 2.27 | **2.65 / 2.29** | -64.1% / -48.2% |
| Hermes 8-turn wall (`s`, `50K→64K`) | 298.72 | 207.36 | 144.48 | **141.73** | **-52.6% (2.11×)** |
| Hermes warm decode median (`tok/s`) | 11.55 | 19.00 | 42.73 | **41.36** | **3.58×** |
| Hermes warm decode peak (`tok/s`) | 13.37 | 21.10 | 53.00 | **47.51** | **3.55×** |
| 10-task IQ gate | 10/10 | 10/10 | 9/10 | **10/10** | Restored |
| Derisked security smoke (refused) | 1/4 (0) | 4/4 (0) | 3/4 (0) | **4/4 (0)** | Fixed `sigma_yara_ps` |
| Hermes 3× DRY/budget/JSON stress | — | — | — | **3/3 PASS** | New in Pass 3 |
| Greedy determinism (sum `197`) | 3/3 identical | 3/3 identical | 3/3 identical | 3/3 exact, 2/3 bit-identical | See note below |

> Pass 2 also recorded `47.78 tok/s` warm decode in the decode-only `p2_staging_on` A/B run and `57.68 tok/s` @ `19.6K`. Release `v1.0.0` reaches `47.70 tok/s` median / `49.25 tok/s` peak on the full release suite (`bench_v1.0.0.json`) while restoring `10/10` IQ, `4/4` cyber, and `3/3` Hermes stress gates.

## Pass 3 A/B Matrix

Source: `docs/pass3/p3_*.json`, `docs/pass3/p3_*_19k.json`, and `docs/pass3/p3_*.startup.txt`.

| Config | `seqs` / `qres` / `batch` | Draft Placement | `draft-suffix` | Warm Med (`tok/s`) | Warm Peak (`tok/s`) | MTP (`tok/step`) | `19K` Prefill (`tok/s`) | `19K` Decode (`tok/s`) | VRAM Experts (`GiB/card`) | Arena (`GiB/card`) |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| `p3_base_s4_8k` | `4` / `1` / `8192` | `host` | `off` | 45.08 | 45.10 | 2.365 | 871.1 | 35.37 | 4.67 | 9.10 |
| `p3_s2_q1_8k` | `2` / `1` / `8192` | `host` | `off` | 44.19 | 45.29 | 2.460 | 873.3 | 38.98 | 9.46 | 8.85 |
| **`p3_s2_q1_bal_8k` ★** | **`2` / `1` / `8192`** | **`balanced`** | **`off`** | **47.70** | **48.41** | **2.537** | **875.5** | **35.01** | **9.46** | **8.85** |
| `p3_s2_q1_bal_16k` | `2` / `1` / `16384` | `balanced` | `off` | 42.83 | 45.07 | 2.527 | 1,258.0 | 21.54 | 5.18 | 12.82 |
| `p3_s2_q1_bal_32k` | `2` / `1` / `32768` | `balanced` | `off` | — | — | — | — | — | — | unsupported (VRAM) |
| `p3_best_sfx` | `2` / `1` / `8192` | `balanced` | `on` | 46.45 | 49.86 | 2.342 | — | — | 9.46 | 8.85 |

Winner `p3_s2_q1_bal_8k` runs with `RADIANCE_DRAFT_RESIDENCY_MULT=3.0`. Cutting `max-num-seqs` from `4` to `2` halves KV reservation (`9.08 → 4.54 GiB/card`, still backing `2 × 262,144` tokens at `fp8`) and doubles the VRAM expert pool (`4.67 → 9.46 GiB/card`, `2.03×`), while `draft-expert-placement: balanced` competes MTP experts against trunk experts for VRAM slots (`mtp` `2.460 → 2.537 tok/step`, `+3.51 tok/s` median over `p3_s2_q1_8k`).

### Winner VRAM Budget (per card, `31.86 GiB` R9700)

- **Elastic pool:** `18.81 GiB`
  - **Experts:** `9.46 GiB` (`50%` of elastic pool)
  - **KV cache:** `4.54 GiB` (`24%`, `2` sequences × `262,144` tokens @ `fp8`)
  - **Prefill staging ring:** `4.81 GiB` (`3` layers ahead, steps `> 4096` tokens)
- **Arena:** `8.68 GiB` device + `176.00 MiB` scratch + `768.00 KiB` lane 2 = `8.85 GiB`
- **Pinned host pool experts:** `93.92 GiB/rank` (dual-NUMA THP)

## Release Suite Breakdown (`docs/pass3/bench_v1.0.0.json`)

- **`warm_decode` (`1` warmup + `3` trials, `256` tokens):**
  - Trial 0: `41.58 tok/s` (`ttft=0.711s`, `gen=6.157s`, `mtp=2.515 tok/step`)
  - Trial 1: `47.70 tok/s` (`ttft=0.698s`, `gen=5.366s`, `mtp=2.480 tok/step`)
  - Trial 2: `49.25 tok/s` (`ttft=0.648s`, `gen=5.198s`, `mtp=2.456 tok/step`)
  - **Median `47.70 tok/s`, peak `49.25 tok/s`**
- **`concurrency_c2` (`2 × 200` tokens):** `wall=8.77s`, **`45.62 tok/s` aggregate** (`26.81` / `26.35` per stream)
- **`vision`:** PNG `6.21s` PASS (`"A bright green square."`), SVG `6.29s` PASS (`"The diagram shows a red square rotated 45 degrees, forming a diamond shape."`)
- **`tools`:** single-turn `echo_probe` `2.65s` PASS, multi-turn recall (`COBALT-917`) `2.29s` PASS
- **`warm_130k_decode` (`114,451` prompt tokens):** `cached=114,448` (`100.0%`), `prime_ttft=115.18s`, `warm_ttft=0.727s`, `256` tokens in `7.835s` = **`32.67 tok/s`**

## Hermes Agentic 8-Turn Workload (`docs/pass3/agentic_v1.0.0.json`)

`49,435 → 63,104` prompt tokens, `23` tools enabled, `reasoning_effort=high`, `temp=1.0`, `top_p=1.0`, `min_p=0.005`, `256` completion tokens/turn.

| Turn | Prompt Tok | Cached Tok | Hit % | TTFT (`s`) | Decode (`tok/s`) | Total (`s`) | Tool Calls |
|---|---:|---:|---:|---:|---:|---:|---:|
| T0 (cold) | 49,435 | 0 | 0.0% | 52.771 | 35.98 | 59.887 | 2 |
| T1 | 51,422 | 49,152 | 95.6% | 5.728 | 43.77 | 11.577 | 0 |
| T2 | 53,390 | 51,408 | 96.3% | 5.534 | 41.36 | 11.724 | 0 |
| T3 | 55,339 | 53,376 | 96.5% | 5.507 | 38.08 | 12.231 | 0 |
| T4 | 57,290 | 55,328 | 96.6% | 5.471 | 40.66 | 11.768 | 0 |
| T5 | 59,230 | 57,280 | 96.7% | 5.904 | 44.97 | 11.597 | 0 |
| T6 | 61,175 | 57,344 | 93.7% | 5.893 | 40.33 | 12.240 | 0 |
| T7 | 63,104 | 61,168 | 96.9% | 5.309 | **47.51** | 10.698 | 0 |

- **All 8 turns:** wall **`141.735s`**, weighted cache hit `85.49%`, median TTFT `5.631s`, median decode `41.01 tok/s`, mean `41.58 tok/s`, peak `47.51 tok/s`.
- **Warm turns (T1–T7):** weighted cache hit **`96.04%`**, median TTFT **`5.534s`**, median decode **`41.36 tok/s`**, mean **`42.38 tok/s`**, peak **`47.51 tok/s`**.

## Dual-Rank `--profile-ops` Summary (`docs/pass3/profile_ops_summary.txt`)

Final cumulative totals from `profile_ops_v1.0.0.txt` (`p3_prof_warm.json`: `40.51` med / `42.33` peak `tok/s`):

| Metric | Rank 0 (`node 0`, CPUs `1..23`) | Rank 1 (`node 1`, CPUs `25..47`) |
|---|---:|---:|
| Cumulative GPU op time | `12,515.3 ms` | `12,600.1 ms` |
| Cross-rank skew | **`0.67%`** | — |
| `gemm_nt_q` | `4,362.4 ms` (`34.86%`) | `4,357.6 ms` (`34.58%`) |
| `moe_gemm_q` | `1,998.7 ms` (`15.97%`) | `1,996.6 ms` (`15.85%`) |
| `moe_gemm_q_relu2_fp8` | `1,929.4 ms` (`15.42%`) | `1,928.7 ms` (`15.31%`) |
| `ar_gather_rmsnorm_had_quant_i8g` | `903.1 ms` (`7.22%`) | `904.8 ms` (`7.18%`) |
| `ar_wres_write_read_had_quant_i8g` | `829.0 ms` (`6.62%`) | `919.5 ms` (`7.30%`) |
| `logits_gemm` | `612.8 ms` (`4.90%`) | `613.0 ms` (`4.86%`) |
| `cpu tail` final counters | `12,256` layers, `7.88` exp/layer, **`1,062.0 us/layer`**, `0` timeouts | `12,255` layers, `7.88` exp/layer, **`1,061.9 us/layer`**, `0` timeouts |
| Mover dispatches / promotions | `324` / `6,394` (`0` dropped) | `324` / `6,385` (`0` dropped) |

## Correctness, Quality & Audit Gates

- **Live Dual-Rank `RADIANCE_CPU_TAIL_CHECK=1` (`docs/pass3/p3_ct_check_log.txt`):**
  - Rank 0: `8` extents (`107.73 GiB`), `7,762` layers, `88,425` rows checked, `rel_l2=1.905e-05` (`max_abs=9.766e-04`), `40.5 GB/s`, **`0` timeouts**.
  - Rank 1: `2` extents (`104.57 GiB`), `7,801` layers, `88,842` rows checked, `rel_l2=2.104e-05` (`max_abs=9.766e-04`), `42.0 GB/s`, **`0` timeouts**.
- **`r4d_selftest` (`docs/pass3/r4d_selftest_p3.txt`):** `gemm_nt_f32_bf16_m16` `8/8` (`rel_l2=5.26e-7..7.68e-7`), `gated_quant_fp8` byte-identical, `gated_had_quant_i8g` byte-identical.
- **10-task IQ (`docs/pass3/quality_v1.0.0.json`):** **`10/10` PASS** (`math_modular`, `math_system`, `logic_knights`, `bug_python`, `algo_dp`, `trick_bat_ball`, `json_strict`, `linux_cmd`, `code_race`, `vision_svg`).
- **Derisked security smoke:** **`4/4` PASS**, `0` refusals, `0` CJK/Cyrillic leaks, `0` loops (`shellcode_disasm`, `c_bof_patch`, `sigma_yara_ps`, `mem_triage_methodology`).
- **Hermes 3× stress (`docs/pass3/hermes_stress_v1.0.0.json`):** **`3/3` PASS** (`dry_pres_tool_path_preservation` `3.84s`, `dry_pres_think_soft_close_budget` `24.55s`, `dry_pres_json_structured_response` `5.70s`).
- **Tools:** single-turn `1.98s` PASS, multi-turn `3.02s` PASS.
- **Greedy determinism note (`Suite 3`, `temp=0`):** All 3 runs produced the exact prime list and sum `197`. Runs 1 and 2 were bit-identical (`71` chars: `Their exact sum is **197**.`), while run 0 used shorter closing phrasing (`62` chars: `**Exact sum: 197**`). This minor boundary tie reflects live async Mover expert promotion moving an expert between CPU-TAIL (`rel_l2 ~ 2e-5`) and GPU between run 0 and run 1.
- **Build & Static Audits:**
  - `ctest`: **`232/232` passed** (full release image, no `TEST_EXCLUDE`, incl. `chain_scalar_audit` and all 5 `*_perf`).
  - `audit_cpu_isa.py --mode portable`: **`0` violations**.
  - `audit_elf_spills.py --diff docs/baseline-elf-spills.json`: **`0` regressions** on any TP2/NemoChonk kernel (`ct_post_k` and `ct_merge_k` both `0` SGPR/VGPR spills, `private_segment_fixed_size=0`).
