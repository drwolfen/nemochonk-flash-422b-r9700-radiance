# Changelog

All notable changes to `drwolfen/nemochonk-flash-422b-r9700-radiance` are documented in this file.

## [1.1.0] - 2026-12-24

Pass 4 release eliminating the `<150 W` spanned-prefill bottleneck and upgrading Skylake-SP `AVX-512BW` MXFP4 `CPU-TAIL` kernels on dual AMD Radeon AI PRO R9700 (`gfx1201`, TP=2) + dual Xeon Platinum 8160 (`AVX-512BW/F`).

### Performance Highlights (vs `v1.0.0` / vs Stock `v2.13.0`)
- **`c=1` warm decode:** `47.70 → 50.15 tok/s` median (**`+5.1%`**, **`4.27×` vs stock `11.75`**), `49.25 → 50.56 tok/s` peak (`57.61` peak on `p4_8k_shexp1`).
- **`c=2` aggregate decode:** `45.62 → 52.25 tok/s` (**`+14.5%`**, **`4.07×` vs stock `12.84`**).
- **`114.5K` prime / warm TTFT:** `115.18s → 77.65s` (**`-32.6%`**) / `0.727s → 0.206s` (**`-71.7%`**); warm decode `32.67 → 34.17 tok/s` (**`+4.6%`**).
- **`130K` cold prefill:** **`88.08s` (`1,476.9 tok/s`)**, warm TTFT `0.18s` (**`484.2×`**), decode `42.58 tok/s`.
- **`33K` prefill probe:** `~851 → 1,408.9 tok/s` (**`+65.6%`**; `1,475.1` on `s2049`); avg GPU draw **`136/152 W → 176.2/178.8 W`**.
- **Vision PNG / SVG:** `6.21 / 6.29s → 4.44 / 4.92s` (**`-28.5% / -21.8%`**).
- **Tool call T1 / T2:** `2.65 / 2.29s → 2.20 / 1.52s` (**`-17.0% / -33.6%`**).
- **Hermes 8-turn agentic (`51K→65K`, 23 tools):** wall `141.73s → 135.52s` (**`2.20×` vs stock `298.72s`**), cold T0 `52.77s → 38.57s` (**`-26.9%`**), warm TTFT `5.675s`, warm decode `41.36 → 46.70 tok/s` median (**`+12.9%`**, `48.25` peak).
- **CPU-TAIL MXFP4:** `1,062 → 917–942 us/layer` (**`-12.5%`**), **`40.5–42.0 → 49.6–52.9 GB/s`** (**`+25%`**), `0` merge timeouts.

### Added & Changed
- **Exact `pow2_raw` `AVX-512BW` `int16` MXFP4 `CPU-TAIL` (`core/runtime/cputail.{cpp,_state.h}`):**
  - Low-register-pressure `64 B`/4-block 2-half `vpmaddwd` kernel (`dot_mx_i16_loreg_avx512bw` / `dot_mx_i16_nw_avx512bw`, outer `_MM_HINT_T0`, pure `avx512f,avx512bw,fma` — zero `vnni`/`bf16`).
  - Exact power-of-2 raw-E4M3 scaling (`frexpf`/`ldexpf(1.0f, 15 - ex)`, folding `* sc_in` into `a_sc`), eliminating 32 float multiplies/block and achieving bit-exact Stage-1 quantization for exponent spread `<= 11`.
  - Short-circuited `mx_relu2c_f32` (`v >= 6.5*limit`) and added `RADIANCE_CPU_TAIL_MX_LEGACY=1` escape hatch.
- **Lane-1 Shared-Expert Overlap (`arch/mistrallarge5/mistrallarge5.cpp`):**
  - Overlaps `ffn_junc + step_shared` (lane 1) with `step_routed_compute` (lane 0), joining before `step_routed_ar_norm` (`RADIANCE_ML5_SHEXP_OVERLAP=1`, `+4.56 tok/s` median on 8K A/B).
- **Multi-Pass MoE Slice & Real `16K` Spanned Prefill (`arch/mistrallarge5/mistrallarge5.cpp`, `Dockerfile`):**
  - Added `RADIANCE_ML5_MOE_PASS_ROWS=2048` so `max-num-batched-tokens: 16384` activates real 2-interval spanned prefill (`checkpoint-interval: 8192`, `prefill-span: 4`) while preserving `7.19 GiB/card` base experts.
  - Restored `RADIANCE_PREFILL_STAGE_MIN_ROWS=4097` after Window #5/#6 proved `512`/`2049` triggered `PrefillStager`'s `7.2s` PCIe Gen3 x16 blind-copy floor on `1K–2.5K` deltas and forfeited `4.92 GiB` lent VRAM at level `4096` (`8.39 GiB` vs `3.47 GiB`).
- **Verification & Documentation:**
  - `235/235` CTests passed (`TEST_CPU_BUDGET_SCALE=3`, no `TEST_EXCLUDE`, incl. `pass4_mxfp4_i16_vpmaddwd_accuracy_across_shapes` and `pass4_moe_pass_rows_and_shexp_overlap_declare`).
  - `audit_cpu_isa.py --mode portable`: `0` violations.
  - Live `RADIANCE_CPU_TAIL_CHECK=1` (Window #5): Rank 0 `rel_l2=2.061e-04`, Rank 1 `rel_l2=2.554e-04`, `0` timeouts, `0` lane-1 scratch refusals.
  - `4/4` derisked security smoke (`0` refusals), `3/3` Hermes stress (Window #5), `2/2` tools, `9/10` IQ (`linux_cmd` returned valid `--plain`; verifier substring expects `--no-pager`).
  - Added `docs/benchmarks-v1.1.0.md`, `docs/retrospective-v1.1.0.md`, `docs/pass4/`, and updated SVG charts in `docs/charts/`.

## [1.0.0] - 2026-12-24

Initial production release optimizing [`Blackfrost-Research/NemoChonk-Flash-422B-A24B-Derisked`](https://huggingface.co/Blackfrost-Research/NemoChonk-Flash-422B-A24B-Derisked) (`IQ8R` trunk/head + native OCP-`MXFP4` experts + `BF16` vision, `226.72 GiB` `RAD2`) on dual AMD Radeon AI PRO R9700 (`gfx1201`, TP=2) + dual Xeon Platinum 8160 (`AVX-512BW/F`).

### Performance Highlights (vs Stock `v2.13.0` Baseline)
- **`c=1` warm decode:** `11.75 → 47.70 tok/s` median (**`4.06×`**), `14.30 → 49.25 tok/s` peak (**`3.44×`**).
- **`c=2` aggregate decode:** `12.84 → 45.62 tok/s` (**`3.55×`**).
- **`114.5K` warm decode (`100%` cache hit):** `8.16 → 32.67 tok/s` (**`4.00×`**).
- **Hermes 8-turn agentic (`50K→64K`, 23 tools):** wall time `298.72s → 141.73s` (**`-52.6%`, `2.11×` faster**); warm decode `11.55 → 41.36 tok/s` median (**`3.58×`**), `47.51 tok/s` peak.
- **Vision PNG / SVG:** `8.27 / 9.56s → 6.21 / 6.29s`.
- **VRAM expert pool:** doubled `4.67 → 9.46 GiB/card` (`2.03×`) via `max-num-seqs: 2`, `queue-reserve: 1`, and balanced MTP draft placement (`mtp=2.537 tok/step`).
- **Dual-rank balance:** `--profile-ops` Rank 0 `12,515.3 ms` vs Rank 1 `12,600.1 ms` (**`0.67%` skew**); CPU-TAIL `1,062.0` vs `1,061.9 us/layer` (`0` timeouts).

### Added
- **Pass 1 — Dual-NUMA THP, `gfx1201` Kernels & Upstream PR Ports (`0fd80f8d..e4755cee`):**
  - Dual-NUMA hugepage host pool (`RADIANCE_DUAL_NUMA_POOL=1`, `RADIANCE_PLE_NUMA_THP=1`), KFD preflight (`RADIANCE_KFD_PREFLIGHT=1`), DMA headroom pacing, batched `cputail` tables, `RADIANCE_MOVER_DEFER_BUSY=1`, `RADIANCE_MOVER_SKIP_STAGED=1`.
  - Upstream PR ports `#1643/#1644/#1645/#1673/#1680/#1681/#1684/#1685/#1687` and chained `gemm_nt_f32_bf16_m16`.
  - Skylake-SP AVX-512BW/F MXFP4 `CPU-TAIL` kernels, `shortcut-overlap: auto`, `aql.cpp:prefault()` NUMA locality fix, `relu2` zero-skip, and `audit_cpu_isa.py` / `audit_elf_spills.py` gates.
- **Pass 2 — Balanced Dual-Rank CPU-TAIL & 4-Row Blocked MXFP4 (`4b62af9c`):**
  - Raised `kCtMaxPools=16` and `kXpMaxPools=16` with largest-first `Mover::pool_extents()`, eliminating Rank-0 truncation behind the shared vision tower (`ar_gather` stall dropped `58.0% → 7.2%`).
  - Added 4-row weight-blocked `dot_mx_4w_avx512f`, zero-skip `mx_quant_blk32`, and fused Phase A+B kernels.
- **Pass 3 — Full Ling-3.2 `v3.4.0` Parity & Closure (`d92d429a`):**
  - **Hermes sampler & chatparse guards:** `RADIANCE_DRY_GEN_ONLY`, `RADIANCE_DRY_RESET_ON_THINK_CLOSE`, `RADIANCE_DRY_SKIP_CONSTRAINED`, `RADIANCE_DRY_SKIP_THINK`, `RADIANCE_THINK_FREEZE_BREAKER`, `RADIANCE_THINK_SOFT_CLOSE_FRAC=0.75`, `RADIANCE_RECOVER_UNCLOSED_THINK_JSON`.
  - **Scheduler, draft & suffix:** `RADIANCE_SPEC_RECOVERY_V2`, `RADIANCE_ADAPTIVE_COST_RESCALE`, `RADIANCE_SPEC_QUAD_PRIOR`, 4 context-length EMA draft buckets (`window_for_ctx`), `DigitVocabTable` stride-1 progression (`RADIANCE_SAM_PROGRESSION`), `SuffixGate` v2 (`RADIANCE_SUFFIX_GATE_V2`).
  - **Multi-level prefill stager & balanced draft placement:** `60%` ahead-staging guard, `arena_ring_off_` per-level ring lookup, `RADIANCE_PREFILL_STAGE_MIN_ROWS=4097`, `--draft-expert-placement auto|host|balanced`, `RADIANCE_DRAFT_RESIDENCY_MULT`.
  - **Host & kernel micro-opts:** `64 B`-aligned `CtAlignedBuf<T>`, auto-gated `fuse_ab` (`rows > 16 && n_items[0] >= 4 * n_thr`), zero-spill `kRowTile=4` in-place `ct_fallback_job_mxfp4` LDS reduction, `t.pend` back-dedup, `RelayoutPool` cap `32`, multi-threaded `TokenizerBridge::prewarm_token_caches()`, `NARROW_TOK` fast dispatch in `r4d_fused_quant.hip`.
  - All 12 Pass 3 runtime env flags baked into `Dockerfile`.
- **Verification & Documentation:**
  - `232/232` CTests passed (full release image, no `TEST_EXCLUDE`), `0` portable ISA violations, `0` TP2 kernel spill regressions, `3/3` `r4d_selftest` passed.
  - `CPU_TAIL_CHECK=1` verified on both ranks (`rel_l2=1.905e-05` / `2.104e-05`, `0` timeouts).
  - `10/10` IQ, `4/4` derisked security smoke (`0` refusals), `3/3` Hermes stress tests, vision PNG/SVG, and multi-turn tool calls passed.
  - Added SVG charts (`docs/charts/`), `docs/benchmarks-v1.0.0.md`, and `docs/retrospective-v1.0.0.md`.

### Notes / Operational Requirements
- Container runs as unprivileged UID/GID `65532:65532`; **`docker run` must include `--group-add 44 --group-add 992`** (`video` and `render` groups) to access `/dev/kfd` and `/dev/dri`.
- `max-num-batched-tokens: 32768` exceeds `31.86 GiB` VRAM per card and is unsupported on dual R9700; use `8192` (recommended balanced default) or `16384` (prefill-biased).
- Under `temp=0` greedy determinism (`Suite 3`), all 3 runs returned the exact prime list and sum `197` (runs 1 & 2 bit-identical; run 0 differed in closing phrasing due to live async Mover promoting experts between CPU-TAIL and GPU).
