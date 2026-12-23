# Pass 1 Retrospective — NemoChonk-Flash-422B-A24B-Derisked (2× AMD Radeon AI PRO R9700)

Date: 2026-12-23
Branch: `feat/v1.0.0-pass1-r9700-opt` (commit `e4755cee9e54`)
Target: `>= 23.50 tok/s` warm decode median (`>= 2.00×` vs stock `v2.13.0` baseline `11.75 tok/s`)

## 1. Pass 1 Results vs Stock Baseline

| Metric | Stock `v2.13.0` | Pass 1 Winner (`p1_winner`) | Pass 1 Best A/B (`ab_staging_on`) | Delta vs Baseline |
|---|---:|---:|---:|---:|
| Warm decode median (`c=1`) | 11.75 tok/s | 18.57 tok/s | **20.90 tok/s** | 1.58× (1.78× A/B) |
| Warm decode peak (`c=1`) | 14.30 tok/s | 18.98 tok/s | **21.58 tok/s** | 1.33× (1.51× A/B) |
| Warm TTFT (`c=1`) | 1.774 s | 1.591 s | **1.521 s** | -10.3% (-14.3%) |
| Agentic 8-turn warm (`49K->64K`) | 11.55 tok/s | **19.00 tok/s** | — | **+64.5%** |
| Agentic 8-turn wall time | 298.72 s | **207.36 s** | — | **-30.6%** |
| Concurrency (`c=2` aggregate) | 12.84 tok/s | **17.30 tok/s** | — | **+34.7%** |
| `114.5K` warm decode | 8.16 tok/s | **12.10 tok/s** | — | **+48.3%** |
| Cold prefill (`1.1K` / `8.4K` / `130.1K`) | 175.3 / 604.4 / — tok/s | **225.0 / 695.4 / 956.3 tok/s** | — | +28.4% / +15.1% |
| Quality IQ | 10/10 PASS | **10/10 PASS** | — | parity |
| Blackfrost Derisked cyber | 0/4 refused (1/4 done @2048) | **4/4 PASS (0/4 refused @4096)** | — | clean |
| Greedy determinism | 3/3 bit-identical | **3/3 bit-identical** | — | clean |
| Live `RADIANCE_CPU_TAIL_CHECK=1` | N/A | `13,460` rows, `rel_l2 = 2.233e-05`, `0` timeouts | — | PASS |

## 2. Phase B Isolated A/B Sweep (`warm_decode.median_decode_tok_s`)

| Run | Median | Peak | TTFT | MTP tok/step | ms/vt | Notes |
|---|---:|---:|---:|---:|---:|---|
| `ab_experts_ct1` | 17.41 | 18.05 | 1.696 s | 2.35–2.60 | 132–166 | `813` slab + `798` lent |
| `ab_width_ct1` | **19.80** | 20.26 | 1.569 s | 2.43–2.48 | 122–160 | `1784` slab + `1610` lent (`WIN_SPLIT=width`) |
| `ab_ct0` (`CPU_TAIL=0`) | 18.62 | 20.14 | 1.585 s | 2.39–2.48 | 120–168 | +1.18 tok/s even with Rank 0 disabled |
| `ab_ctcap8` (`MAX=8`) | 18.00 | 18.98 | 1.544 s | 2.17–2.54 | 122–158 | skewed while Rank 0 disabled |
| `ab_staging_on` | **20.90** | **21.58** | **1.521 s** | 2.54–2.74 | 119–161 | `856` slab + `1610` lent |
| `ab_nocouple` | 18.07 | 19.37 | 1.623 s | 2.18–2.35 | 121–169 | coupling + vocab + adaptive = **+1.73 tok/s** |
| `ab_noovl` | **20.51** | 20.72 | 1.536 s | 2.40–2.73 | 118–154 | skewed while Rank 0 disabled |
| `ab_wht6` | 18.69 | 19.95 | 1.546 s | 2.27–2.55 | 122–155 | `exact` beats `wht6` (+1.11 tok/s) |
| `ab_xprof` | 19.16 | 21.15 | 1.533 s | 2.41–2.46 | 119–152 | high peak, re-sweep in Pass 2 |

## 3. Mistakes, Root Causes & Wrong Assumptions Caught

1. **CRITICAL — `kCtMaxPools = 4` / `kXpMaxPools = 4` silently disabled Rank 0 CPU-TAIL (`58.0%` stall!):**
   - `--profile-ops` on `p1_prof` exposed a massive asymmetry between Rank 0 and Rank 1:
     - **Rank 0 (`sum=27,443 ms`):** `moe_gemm_q` **11,848 ms (43.2%, `2,668 us/call`)**, `moe_gemm_q_relu2_fp8` **11,750 ms (42.8%, `2,646 us/call`)**, `ar_gather_rmsnorm_had_quant_i8g` `69.4 ms (0.3%)`, **0 CPU-TAIL layers executed**!
     - **Rank 1 (`sum=22,941 ms`):** `ar_gather_rmsnorm_had_quant_i8g` **13,309 ms (58.0%, `3,021 us/call`, wait `4,587 ms`)**, `moe_gemm_q` `2,998 ms (13.1%, `675 us/call`)`, `moe_gemm_q_relu2_fp8` `2,850 ms (12.4%, `642 us/call`)`, **372,531 CPU-TAIL layers executed** (`1,027.4 us/layer`, `41.8 GB/s`).
   - **Root cause:** `Mover::pool_extents()` emits `ClassPools` in vector order and stops at `max = 4` (`kXpMaxPools` / `kCtMaxPools`). Rank 0 owns the shared 3.16 GiB vision encoder tower's extra `ClassPools`, which consumed all 4 extent slots before the 120 GiB routed expert host pool. Every routed expert pointer on Rank 0 failed `ct_in_pool()`, forcing Rank 0 to stream 100% of host experts over PCIe 3.0 x16 while Rank 1 waited `3.02 ms/layer` inside `ar_gather_rmsnorm_had_quant_i8g`!
   - **Wrong assumption:** We assumed `ct_open` returning `4 pool range(s)` on Rank 0 covered the routed expert pool without checking per-rank `cpu tail:` execution counts.

2. **`core/device/aql.cpp:prefault()` leaked NUMA-0 thread affinity onto Rank 1:**
   - Calling `touch(0, per)` on the calling thread permanently pinned the bring-up thread to NUMA node 0, leaving Rank 1 with zero allowed CPUs on node 1. Both ranks' 23 workers collided on Socket 0.
   - Fixed in `e4755cee` by running all `n_threads` slices on spawned threads — cutting Rank 1 CPU-TAIL from **`3753.2 -> 1487.3 us/layer` (`2.52×` faster)** in `ct_check`.

3. **Skewed Phase B A/B sweep:**
   - Because Rank 0 ran zero CPU-TAIL layers during Pass 1, `shortcut-overlap`, `prefill-staging`, `expert-profile`, and `RADIANCE_CPU_TAIL_MAX` measurements were distorted by the `3.02 ms/layer` Rank 0 PCIe stall. All of these must be re-swept cleanly in Pass 2 with balanced Dual-Rank CPU-TAIL.

4. **Minor build/harness/audit issues:**
   - Two C++ port typos (`core/place/heat.cpp:334` `nl -> n_layer_`, `core/engine.cpp:1515` `arena_ring_off_ -> PrefillStager::has_ring()`).
   - Non-root container UID `65532:65532` hit `Permission denied` writing `/out/nemochonk-expert-profile.json` until `chmod 777`.
   - Upstream PR `#1684`'s `#pragma unroll` over `R4D_ARWRES_MAX` in `libr4d/r4d_ar_wres.h` increased SGPR spills strictly in TP4-only `twoshot_4rank_coded_u4_kernel` (0 regressions on any TP2/NemoChonk kernel).
   - `ctx 8.4K` warm cache hit `97.47%` (`8192/8405`) vs strict `99%` because checkpoint interval granularity is `8192` tokens (expected).

## 4. Pass 2 Plan (Targeting `>= 23.50 tok/s`, Goal `26–32+ tok/s`)

1. **Fix Rank 0 host pool truncation:** Raise `kCtMaxPools` and `kXpMaxPools` from `4` to `16`; sort `Mover::pool_extents()` descending by extent size `(hi - lo)` so the ~120 GiB routed expert pool is always slot `0`, and warn if truncated. Log accepted pool extents in `ct_open`.
2. **MXFP4 AVX-512F v2 in `core/runtime/cputail.cpp`:**
   - Add 4-row weight-blocked `dot_mx_4w_avx512f` (used when `use512 && nr <= 4 && n + 4 <= n1` in Phases A and C).
   - Add zero-skip `mx_quant_blk32` helper (fast-skips all-zero 32-element blocks and zero elements after ReLU²).
   - Fuse Phase A + Phase B by default (`kGuChunk == 32`) into thread-local `tl_blk` so one barrier is eliminated between `w1+relu2` and `w2`, keeping `RADIANCE_CPU_TAIL_FUSE_AB=0` for A/B.
   - Expand `mxfp4_expert_matches_libref_semantics` to cover `nr = 1, 2, 3, 4, 5`.
3. **Strict Dual-Rank GPU Window #3:** Assert BOTH Rank 0 (`node 0 of the card`) AND Rank 1 (`node 1 of the card`) execute CPU-TAIL layers (`L > 0`, `rel_l2 < 5e-4`, `0` timeouts), then re-sweep all A/B toggles cleanly (`width` vs `experts`, `FUSE_AB`, `staging`, `shortcut-overlap`, `expert-profile`, `RADIANCE_CPU_TAIL_MAX` `8/6/5/default`, `CPU_TAIL=0`) and verify balanced Rank 0 vs Rank 1 `--profile-ops`.
