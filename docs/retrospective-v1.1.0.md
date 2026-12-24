# NemoChonk-Flash-422B-A24B-Derisked — Pass 4 (`v1.1.0`) Retrospective

Pass 4 targeted the `<150 W` GPU power ceiling observed on live Hermes sessions and the CPU-TAIL MXFP4 latency ceiling (`1,062 us/layer` at `40.5–42.0 GB/s`) in `v1.0.0`. Every winning change landed cleanly in `v1.1.0` (`p4_16k_pass2048_s4097`), lifting `c=1` warm decode to **`50.15 tok/s`** (`4.27×` stock), `c=2` to **`52.25 tok/s`**, `130K` cold prefill to **`1,476.9 tok/s`**, `p_33k` GPU draw to **`176–179 W`**, and Hermes 8-turn wall time to **`135.52s`** (`cold T0 -26.9%`, `warm decode +12.9%`).

## What Worked

1. **Exact Power-of-2 Raw-E4M3 `int16` AVX-512BW MXFP4 Kernel (`pow2_raw` + `vpmaddwd`)**
   - `dot_mx_i16_loreg_avx512bw` processes `64 B` (4 blocks = 128 weights) per iteration in two 32-byte halves to keep live ZMMs well below 32 (zero register spills even at `R=4`), using outer `_MM_HINT_T0` prefetching and Skylake-SP-safe `avx512f,avx512bw,fma` (no `vnni`/`bf16`).
   - Replaced non-power-of-2 `16384.0f / am` scaling with exact `frexpf`/`ldexpf(1.0f, 15 - ex)` on raw E4M3 values (folding `* sc_in` into `a_sc`). This eliminated 32 float multiplies per block and guaranteed bit-exact Stage-1 quantization for every E4M3 block with exponent spread `<= 11` (no `int16`/`int32` overflow: max `|x * inv| <= 30720`, `2*12*30720 = 737,280`).
   - **Impact:** CPU-TAIL dropped **`1,062 us/layer → 917–942 us/layer` (`-12.5%`)**, effective DRAM bandwidth jumped **`40.5–42.0 → 49.6–52.9 GB/s` (`+25%`)**, `CPU_TAIL_CHECK=1` passed both ranks (`rel_l2 = 2.061e-4 / 2.554e-4`, `0` timeouts).
   - `RADIANCE_CPU_TAIL_MX_LEGACY=1` remains available as a validated escape hatch (`18/18` legacy tests pass).

2. **Lane-1 Shared-Expert Overlap (`RADIANCE_ML5_SHEXP_OVERLAP=1`)**
   - Overlapped `ffn_junc + step_shared` on lane 1 alongside `step_routed_compute` on lane 0, joining before `step_routed_ar_norm` and keeping full CUs on solo AR #2 (`lc.overlap_lane = !m.shexp_overlap && lane1_win && fuse_ar_wres`).
   - **Impact (`p4_8k_shexp1` vs `p4_8k_shexp0`):** **`+4.56 tok/s` median (`45.62 → 50.18`, `+10.0%`)**, **`+6.30 tok/s` peak (`51.31 → 57.61`)**.

3. **Real 16K Spanned Prefill via `RADIANCE_ML5_MOE_PASS_ROWS=2048`**
   - In `v1.0.0`, `prefill-span: 4` with `max-num-batched-tokens: 8192` and `checkpoint-interval: 8192` was a silent no-op (`prefill_shared_tok = 8192`).
   - Because `PrefillStager` retires a layer only at the next layer's first op, multi-pass `MoeQ::step_rows` at `2048` rows shrinks `egu/eff/edn` scratch without re-streaming PCIe across passes.
   - Raising `max-num-batched-tokens` from `8192 → 16384` enabled real 2-interval spanned prefill while retaining `7.19 GiB/card` base experts (vs `5.18 GiB` in `v1.0.0` `16K`).
   - **Impact:** `114.5K` prime TTFT **`115.18s → 77.65s` (`-32.6%`)**, `33K` prefill **`851 → 1,409–1,475 tok/s` (`+65–73%`)**, `130K` cold prefill **`1,476.9 tok/s`**, GPU power draw **`136/152 W → 176/179 W`**, `mem_busy` **`10% → 16%`**.

4. **Raising `RADIANCE_PREFILL_STAGE_MIN_ROWS` Back to `4097` (Key Empirical Discovery)**
   - Window #5 showed `s512` and `s2049` penalized `1K–2.5K` deltas (`7.0–7.4s` vs `4.1–5.8s` unstaged) and forced warm Hermes turns slightly over `2048` tokens through the staging ring (`T1/T2/T4 = 7.38s` vs `T5/T6 = 5.77/5.92s`).
   - Root cause: `PrefillStager` blindly streams 100% of non-resident experts (`~95 GiB / 13.2 GB/s ≈ 7.2s` floor on PCIe Gen3 x16) for any step above `stage_min`, and every ringed arena level forfeits its staging region from lent expert VRAM (`3.47 GiB` vs `8.39 GiB` at level `4096`).
   - Window #6 (`p4_16k_pass2048_s4097`) restored **`+4.92 GiB` lent VRAM at 4096 rows**, cut Hermes warm TTFT `7.38s → 5.68s`, cut `p_2k5` `7.26s → 6.68s`, lifted `c=1` warm decode `45.91 → 50.15 tok/s`, lifted `c=2` `48.76 → 52.25 tok/s`, and pushed Hermes 8-turn wall to **`135.52s`**.

## Mistakes, Surprises & Abandoned Approaches

| Hypothesis / Approach | Outcome | Why Dropped |
|---|---|---|
| `i8_vpmaddubsw` (`64 B`) | Disqualified | `rel_l2 = 5.5e-3..7.1e-3` (fails accuracy). |
| `_MM_HINT_NTA` prefetch | Disqualified | `~2×` slower than `_MM_HINT_T0` on Skylake-SP DDR4. |
| `fp32_64b` (`vpshufb + cvtepi8_epi32 + cvtepi32_ps + fmadd`) | Disqualified | Benchmarked `1.50–2.85×` slower than `dot_mx_i16_loreg_avx512bw`. |
| Non-pow2 `16384.0f / am` scaling in `i16` MXFP4 | Replaced | Introduced `±0.5/16384` rounding noise on all 32 elements (`w1_rel = 6.8e-5`), causing BF16/E4M3 tie flips in 2-stage tests; replaced with exact `pow2_raw`. |
| `RADIANCE_PREFILL_STAGE_MIN_ROWS=512` / `2049` | Reverted to `4097` | Triggered `7.2s` blind PCIe Gen3 x16 copy floor on small deltas and lost `4.92 GiB` lent VRAM at level `4096`. |
| Offline `--check` for VRAM sizing | Mistake caught | `core/main.cpp` returns right after `check_plugin_options`, without probing VRAM/arena; tested `24K`/`32K` directly inside Window #5. |
| `linux_cmd` IQ prompt substring check | Benign mismatch | Model answered `--plain` (non-truncated, `659` tok, `0` leaks/loops); hardcoded verifier checked `--no-pager`. |

## Next Optimization Ideas (Post-`v1.1.0`)

1. **Test `p4_24k_pass2048_s4097` & `p4_32k_pass2048_s4097`:** Both `24K` and `32K` fit in VRAM with `MOE_PASS_ROWS=2048`; testing them with `s4097` (instead of `s512`) could push `33K–130K` prefill toward `1,600–1,800 tok/s` if decode stays `>= 47 tok/s`.
2. **Demand-driven / delta-aware `PrefillStager`:** Skip staging non-resident experts when `rows <= 4096` is already achieved by `s4097`; a true `router-predicted` or partial staging ring could recover the `10.5s` spikes seen when Hermes turns cross `checkpoint-interval: 8192` boundaries.
3. **Thermal headroom check:** During back-to-back long Suite 2 generations, `card2` junction peaked at `98°C` at `186 W` (`card1=86°C / 149 W`). Check case airflow / fan curve on `card2` before raising power caps or sustained prefill duty cycle.
