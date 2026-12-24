# Changelog

All notable changes to `drwolfen/nemochonk-flash-422b-r9700-radiance` are documented in this file.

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
