# Retrospective — NemoChonk-Flash-422B Radiance `v2.1.0` (Pass 1 → Pass 2)

This retrospective documents the root causes, incorrect assumptions, mistakes caught during verification, and validated wins across Pass 1 (`f9e73b47`, `1ac516a0`) and Pass 2 (`2f412c6c`) of `v2.1.0`.

## Objectives
1. Eliminate excessive chattiness and hesitation observed in live Hermes Agent sessions on `NemoChonk-Flash-422B-A24B-Derisked`.
2. Recover and surpass `v1.1.0` warm decode throughput (`50.15 tok/s` `c=1` med in `s4097`, `46.58 med / 50.75 peak` in `s2049`) while preserving `v2.0.0`'s `+18–28%` cold prefill throughput at `max-num-batched-tokens: 32768`.

---

## Key Mistakes & Wrong Assumptions Caught

### 1. Confusing "permanent experts" with steady-state `decode_pool`
- **Wrong assumption (initial Pass 1):** Reclaiming `activation arena` buffers (`Dense 1,545 MiB`, `Shared 491 MiB`, `mtp.concat 357.5 MiB`) was expected to directly recover all lost decode expert slots.
- **Reality discovered in Window #9:** Shrinking `activation arena` moves bytes from `lends` (`14.96 → 12.50 GiB`) into `permanent experts` (`596 MiB → 3.09 GiB`), which dramatically improves *post-prefill* decode (`p33k_dec: 29.27 → 32.98 tok/s`) and cold-start slot stability, **but leaves total steady-state `decode_pool` (`experts + lends_256 + kv_lent`) flat** unless *unlent* VRAM (`scratch` and `already held`) is reclaimed.
- **Fix in Pass 2:** Capping `gdp_chunk` scratch (`RADIANCE_GDP_CHUNK_SCRATCH_MAX_M=4096`) reclaimed **`575.31 MiB/card` of unlent scratch** (`657.50 → 82.19 MiB`), growing total `decode_pool` to **`20.51 GiB/card`** (well above `v1.1.0`'s `16.91 GiB` and `v2.0.0`'s `15.54 GiB`).

### 2. Incomplete audit of `whole=1` `909.06 MiB` AR pools
- **Mistake in Pass 1:** Windowing `ar_wres_write` and `ar_wres_write_read_had_quant_{i8g,iq8r}` left `cArGatherRmsNormHadQuant{I8g,Iq8r}` (`r4d_rows.cpp:6001,6007`) on `r4d_rad_ar_ln_init`.
- **Mistake in Pass 2:** Windowing `cArGatherRmsNormHadQuant*` still left one `184,549,376`-element (`909.06 MiB`) `whole=1` pool active: `cArRmsNorm` (`r4d_rows.cpp:5977`).
- **Status & next opportunity (`v2.2.0`):** Even with `cArRmsNorm` unwindowed, Pass 2 already hit `47.43 tok/s` `32K` A/B (`+8.60 tok/s` vs `v2.0.0` `38.83`), `55.91 tok/s` peak unprofiled warm (`39.97 ms` best step), and `705.8 us/L` CPU-TAIL. Windowing `cArRmsNorm` in a future `v2.2.0` pass remains a clean `-898.7 MiB/card` upside.

### 3. Host-domain scratch validated against device `arena_.scratch_bytes()`
- **Mistake in Pass 1 (`rad_builder.cpp:695`):** Excluding `RAD_DOMAIN_HOST` from `prog_.scratch_bytes` saved `46.50 MiB/card` of VRAM, but broke all 17 CPU-only `engine_e2e_test` subtests because `core/runtime/ctx.cpp:427` enforced `r.scratch_bytes <= arena_.scratch_bytes()` unconditionally even for `RAD_DOMAIN_HOST` ops.
- **Root-cause fix (`1ac516a0`):** Allocated 4 KiB-aligned lazy host scratch (`ensure_host_scratch()`) in `Ctx` and restricted device `arena_.scratch_bytes()` checks and `scratch_take()` strictly to `d != RAD_DOMAIN_HOST`. This also prevents CPU-only `libref` ops from writing into device VRAM scratch.

### 4. `ar_row_decl_ok()` & `r4d_selftest` hardcoded single-shot dispatch count
- **Mistake in Pass 1:** Moving `ar_wres_write*` to `r4d_rad_ar_ln_win_init` failed 9 CTests because `kernelcommon/rad_ar_entry.h` lacked `rad_ar_wres_write` and `rad_ar_wres_write_read_had_quant_i8g` in `ar_row_decl_ok()`. Fixed in `f9e73b47`.
- **Mistake in Pass 1 `9A.1b`:** `libr4d/r4d_selftest.cpp:36922` asserted `12` launches per arm (assuming `whole=1`), flagging `24` (`M=1024`) and `48` (`M=2048`) windowed launches even though every single numerical check passed byte-identically. Fixed in `2f412c6c`; `10A.1` achieved **`666/666`, `0 failure(s)`**.

### 5. `OuterPf` LFB flooding and coarse `kDnChunk=64` in Skylake-SP `CPU-TAIL`
- **Observation:** Pass 1 `CPU-TAIL` ran at `954–1,182 us/L` (`51–53 GB/s`). The upfront `for (off = 0; off < ng*16; off += 64)` prefetch loop flooded Skylake-SP's 10-entry LFB, `mx_e8m0_to_f32` branched per block, and `kDnChunk=64` left `w2` tail stragglers across 23 workers (`768 / 64 = 12` items/job — less than 1 item per worker!).
- **Fix in Pass 2 (`2f412c6c`):** Branchless 1 KiB `kMxE8m0Lut`, in-loop 1-line-ahead `_mm_prefetch`, specialized `R=1, WRows=8` AVX-512BW microkernel (`dot_mx_i16_r1_8w_avx512bw`), `R==1` fused scale, `noinline` `mx_quant_blk32_i16`, and `RADIANCE_CPUTAIL_DN_CHUNK=32` (`24` items/job).
- **Measured gain:** `CPU-TAIL` dropped **`1,181.7 → 905.3 us/L`** (`share0`, `-17.2%` per expert) and **`954.2 → 705.8 us/L @ 63.6 GB/s`** (`p2_share1`, **`-26.0%`** vs Pass 1, **`-29.5%`** vs `v2.0.0`). In `10B` A/B, `DN_CHUNK=32` beat `DN_CHUNK=64` by **`+5.09 tok/s`**.

### 6. Over-aggressive `GPU_SHARE=2` and forced `FUSE_AB=1`
- **Hypothesis tested in `10B`:** Steering 2 host experts back to GPU zero-copy (`share=2`) and forcing Phase A+B fusion at decode (`FUSE_AB=1`) might further speed decode.
- **Measured result:** `GPU_SHARE=1` was the clear sweet spot (`47.43 med / 46.73 avg`); `GPU_SHARE=2` collapsed to `35.01 tok/s` (excessive PCIe Gen3 x16 reads stalled the GPU stream). Unfused `FUSE_AB=auto` (`47.43`) beat `FUSE_AB=1` (`46.33`) by `+1.10 tok/s`.

### 7. Hermes Agent chattiness was a prompt/reasoning-budget bug, not sampling
- **Initial suspicion:** Wrong sampling params (`temp`, `min_p`, `presence_penalty`).
- **Audit result:** Sampling (`temp=1.0, top_p=1.0, min_p=0.005`) already matched upstream recommendations. Actual causes were `reasoning_effort=high` + `thinking_token_budget=4096` (`61–62%` output in `[THINK]`, `perhaps` 304× in 112 turns), full prior-turn `[THINK]` replay on `provider: custom` (210 KB hesitant history), `display.interim_assistant_messages: true` streaming 42/112 tool blurbs, and `auxiliary.goal_judge` inheriting `enable_thinking: true` (15s timeouts on LFM3).
- **`9D` probe result:** `low_b2048_pp0` (`reasoning_effort=low`, `thinking_token_budget=2048`, `presence_penalty=0.0`) cut reasoning chars **`-61.8%`**, hesitation hits **`-71.0%`**, and total latency **`2.11×` faster** (`109.11s → 51.70s`) while improving accuracy **`3/4 → 4/4`**. (`presence_penalty=0.1` worsened chattiness vs `0.0`.)
- **Hermes Patch `0009`:** Strips `reasoning_content`/`reasoning` on assistant rows strictly before the active turn's `user` message while preserving active-turn tool-loop reasoning for 100% KV prefix cache hits.

### 8. Two `v2.0.0` documentation discrepancies corrected
- `v1.1.0` agentic comparison mixed `s2049` (`140.73s`, `7.38s` warm TTFT med) with `s4097` (`135.52s`, `46.70 med / 48.25 pk`).
- `v2.0.0` permanent experts in `32K` winner logs were **`596.62 MiB`** (not `8.39 MiB`).

### 9. `hostbench_test_perf` 1% timing flake under parallel CPU load
- Inside the full un-excluded `build_test.log` (`231/232`), `hostbench_test_perf` missed two tight wall-clock checks by ~1% (`1.53 vs <1.5 ns`, `99 vs >100 MB/s`). Passed cleanly on isolated rerun (`2.50s`) and inside `v210-p2` runtime build (`2.40s`, `230/230`).

---

## Remaining High-ROI Targets (`v2.2.0` Backlog)
1. **Window `cArRmsNorm` (`libr4d/r4d_rows.cpp:5977`):** Reclaim the final `898.7 MiB/card` `whole=1` AR pool (`already held: 1.89 GiB → ~1.01 GiB`, pushing permanent experts `3.69 → ~4.57 GiB/card`).
2. **Adaptive `K=4` (`draft-depth-stop=0.85`):** In `10B-warm`, `K=4` achieved **`61.6 ms` for `2.956` accepted (`64.2 tok/s`)** and `47.92 med / 51.33 peak` (`+0.86 med` vs `K=3`). Once `cArRmsNorm` frees another `~900 MiB/card`, evaluate `K=4` as default for coding/agentic workloads.
3. **`ik_llama.cpp #3281` AVX-512BW 2×16-row MXFP4 tile:** Evaluate further CPU-TAIL gains beyond `63.6 GB/s`.
