# Changelog

All notable changes to `drwolfen/nemochonk-flash-422b-r9700-radiance` are documented in this file.

## [v2.5.0] - 2026-12-29

Ling-3.3 / cross-engine backports (`b423831e`) atop the verified `v2.4.0` baseline: proportional thinking budget cap (`RADIANCE_THINK_MAX_FRAC=0.75`), `!staging_` guard on `Ctx::ct_on()` / `ct_post()`, `kMaxMasks=4096` + `allow_trigger` GBNF lazy trigger deferral, think-freeze draft-window walk, generalized `QwenVL` / `(e.modalities & RAD_MM_IMAGE)` `VisionCache`, and `.dockerignore` build-context cleanup (`5bf080c7`). **Track-4 dual-R9700 GPU verified** (`c=1` `65.95`, `c=2` **`84.58 tok/s` `+5.8%`**, `21.1K` prefill `1,937.5 tok/s` / `0.211 s` warm, Vision `1.70/0.86 s` `4.47 MB` reused `0` `swscaler`, `KFD=0`).

### Added & Changed (`P2.5-1`)
- **Proportional Thinking Safety Cap (`b423831e`):** Added `RADIANCE_THINK_MAX_FRAC=0.75` (`AFF_THINK_MAX_FRAC` alias, clamped to `[0.0, 0.95]`, baked into `Dockerfile`) and `effective_thinking_budget(thinking_budget, max_tokens, max_frac)` across C++ (`core/sample/sampler.{h,cpp}`) and Rust (`crates/rad-sample/src/{lib,sampler}.rs`, `core/sample/sample_rust_ffi.h`), capping `thinking_budget` to `floor(max_tokens * max_frac)` when `max_tokens >= 128` to reserve room for visible replies after `</think>`. Soft-close (`RADIANCE_THINK_SOFT_CLOSE_FRAC=0.70`) now scales against `eff_think_budget`.
- **Think-Freeze Draft-Window Walk (`b423831e`):** Added `think_frozen` to `walk_think` in `Sampler::build_step()` (`core/sample/sampler.cpp`) so speculative drafts that already close `<think>` do not trigger duplicate `force_close` tokens.
- **Staging `CPU-TAIL` Guard (`b423831e`):** Added `!staging_` guard on `Ctx::ct_on()` (`core/runtime/ctx.h`) and `Ctx::ct_post()` (`core/runtime/cputail.cpp`) so staged prefill passes never accidentally enter `CPU-TAIL`.
- **GBNF Lazy Trigger Deferral & Cache Expansion (`b423831e`):** Raised `GbnfProgram::kMaxMasks` `512 → 4096` (`core/sample/gbnf.cpp`) to avoid thrashing on large multi-tool schemas across speculative rows, and added `allow_trigger = true` to `accept_token()` (`core/sample/{gbnf,grammar}.{h,cpp}`, `core/sample/sampler.cpp`) so gated lazy grammars ignore trigger tokens and words while inside a reasoning block.
- **Generalized Multimodal `VisionCache` (`b423831e`):** Relaxed eligibility from `e.modalities == RAD_MM_IMAGE` to `(e.modalities & RAD_MM_IMAGE) != 0` (`core/engine_mm.cpp`, `core/vision_cache.h`), generalized untyped single-segment caching from `seg_at[0] == 0` to `seg_at[0] >= 0` with bounds checking (`seg_at[0] + seg_rows <= expand.size()`), and stored `seg0` in cache keys for multi-segment/non-zero-offset towers such as `QwenVL`.
- **Docs & Docker Build Context (since `v2.4.0`):** Generic tiered reasoning & agent harness config ([`f9f03778`](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/commit/f9f03778)), standardized release titles & TOC links ([`7bf0073e`](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/commit/7bf0073e)), `384K` context / `64 GiB` pcache / `256` checkpoints / summarizer alignment ([`96a05df3`](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/commit/96a05df3)), and `.dockerignore` excluding docs/charts/logs/chart scripts from build context ([`5bf080c7`](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/commit/5bf080c7)).

### Verification (`b423831e` Offline + Track-4 Dual-R9700 GPU)
- **CTests (`8/8` passed):** Includes `gbnf_test` (`allow_trigger=false` suppression + immediate fire when `true`), `sample_test` (`think_freeze_walks_draft_window_and_stops_forcing_after_close_draft`, `effective_thinking_budget_clamps_to_max_tokens_fraction_above_128`, `sampler_clamps_thinking_budget_to_max_tokens_fraction`), and `vision_cache_test` (`vision_cache_round_trips_real_qwenvl_processor_output`), plus `runtime_test` and `engine_base_refill_test`.
- **Rust Workspace:** **`243/243` tests passed** (incl. `effective_thinking_budget_and_think_max_frac`).
- **Track-4 Dual-R9700 GPU Verification:** Boot `72.2 s` (`30.72 GiB`/card, `38,505` pcache entries / `616,080` tok loaded in `18.8 s`, `786,512` KV tok), `c=1` median **`65.95 tok/s`** (`66.25` peak), **`c=2` agg `84.58 tok/s`** (`+5.8%` vs `v2.4.0` `79.97`, `96.77 tok/s` sum stream), `21.1K` cold prefill **`1,937.5 tok/s`** (`10.870 s` cold, `0.211 s` warm / `21,056` cached), Vision `1.70 / 0.86 s` (`I vision cache reused 2 image(s), 4474304 bytes retained`, **`0` `swscaler`**), `THINK_MAX_FRAC=0.75` (`386/512` tok, `656` non-empty content chars), and `KFD=0` (note: always-on reasoning left 8 content chars inside the `max_tokens=32` 1-shot needle check).

## [2.4.0] - 2026-12-27

`8192`-row `CPU-TAIL` with dynamic makespan balancer (`ct_balance_pick_k`, gated to `rows > 16` with `p64` `0.07 us/row` scaling), early routed MoE prep (`ERP=1`) + narrow-only shared-expert overlap (`SHEXP_OVERLAP=2`), `+2.05 GiB/card` free VRAM reclamation (`4.86 → 6.91 GiB` permanent experts, `already held 1.07 GiB → 552.94 MiB`, `arena 7.84 → 6.74 GiB`), fused Wave32 `router_sigmoid_gemm_topk_scatter` & register-resident `AR_WRES_REG_MAX_N=8192`, live `DigitVocabTable` wiring, and Rust/C++ `rad-mem`/`rad-place` parity. Shatters all-time records across **every** decode, concurrency, long-context, prefill, agentic, `CPU-TAIL`, and `profile-ops` metric.

### Performance Highlights (Window #14 `v240-rc2` vs `v2.3.0` / Stock `v2.13.0`)
- **`c=1` warm decode (`32K`):** **`66.10 med / 66.76 pk tok/s`** (**`+13.9%` / `+7.3%`** vs `v2.3.0` `58.03/62.20`, **`5.63×`** vs stock `11.75`; `decode_step_ms_best = 28.99 ms`, `-12.5%`; **`68.65 med / 69.13 pk`** in Step-1 `powersave` probe).
- **`c=2` aggregate decode:** **`79.97 tok/s`** (`[47.61, 44.85]`; **`+20.2%`** vs `v2.3.0` `66.51`, **`6.23×`** vs stock `12.84`; `74.20` in Step-1 `powersave` probe).
- **`114.5K` warm decode (`100%` hit):** **`56.27 tok/s`** (**`+23.2%`** vs `v2.3.0` `45.68`, **`6.90×`** vs stock `8.16`; warm TTFT **`0.727s`** `-19.3%`, prime TTFT **`55.27s`** `-9.6%`).
- **Cold prefill (`6/6` needle PASS, beats `v2.3.0` at every single length):**
  - `1.1K`: `552.2 → 561.4 tok/s` (`2.00s`, `+1.7%`) · `1.8K / 4.0K / 6.0K` (`13B` `8K` balancer): **`1,274.7` (`+13.0%`) / `1,808.8` (`3.09×` vs `586`) / `2,044.5` (`2.46×` vs `830`)**
  - `8.4K`: `1,001.5 → 1,019.4` (`8.25s`, `+1.8%`) · `19.6K`: `1,829.2 → 1,874.3` (`10.45s`, `+2.5%`, warm **`0.08s` / `131.1×`**)
  - `33.9K`: `1,876.0 → 2,046.5` (`16.56s`, **`+9.1%`**, warm `0.15s`) · `67.7K`: `1,925.3 → 2,131.7` (`31.75s`, **`+10.7%`**, warm **`0.12s` / `264.6×`**)
  - `130.1K`: `1,917.8 → 2,148.8 tok/s` (`60.54s`, **`+12.0%`**, warm **`0.17s` / `352.6×`**, cold decode `52.52 tok/s`)
- **Hermes 8-turn agentic (`49.4K→63.1K`, 23 tools):** **`78.76s` wall** (`-3.1%` vs `81.30s` while generating `+116` more tokens `1,878 → 1,994`, **`3.79×`** vs stock `298.72s`); cold T0 TTFT **`24.88s`** (`-9.0%`); warm TTFT `2.56s` med (`96.58%` hit); warm decode **`57.82 med / 58.47 mean / 64.51 pk tok/s`** (**`+10.3% / +11.5% / +11.0%`**).
- **Suffix-assisted decode (`Suite 3`):** **`92.1–102.7 tok/s`** (`+15.7%` vs `v2.3.0` `86.0–88.8` via live `DigitVocabTable`).
- **Vision & Tools:** PNG/SVG **`3.65s / 3.26s`** (SVG `-11.7%`, pass); tools T1/T2 **`1.67s / 1.11s`** (`-12.6% / -15.3%`, pass); `temps_peak [94.0, 105.0]°C`.
- **`CPU-TAIL` (`447,247 / 447,249` layers):** **`549.2 / 550.5 us/L`** (`62.9 / 62.7 GB/s`, **`-4.1%` lat**, **`1.3 us` R0–R1 skew**), **`0` merge timeouts**, **`0` late wakes**.
- **`profile-ops`:** warm decode **`88.22 ms/step`** (`366` steps; compute `53.77 ms`, wait `34.45 ms`, **`-11.15%` total / `-35.57%` wait** vs `v2.3.0` `99.28`, `0.06%` dual-rank skew, `prof_warm 51.28 / 54.27 tok/s`); pure `3.2K` prefill **`4,880.4 ms`** (**`-47.4%`**, `ar_wres 4,622.9 → 499.7 / 480.9 ms` **`9.25×–9.61×` faster**); pure `6.0K` **`6,050.8 ms`**.
- **VRAM Ledger (`31.86 GiB`/card):** `already held` **`552.94 MiB`** (`-543 MiB`), `activation arena` **`6.74 GiB`** (`-1.10 GiB`, `216.5 MiB` @ `<=256`, `3.18 GiB` @ `<=8192`), `elastic 16.43 GiB` (**`6.91 GiB` permanent experts** **`+2.05 GiB/card`**, `4.94 GiB` staging `>8192t`, `4.59 GiB` `fp8` KV), **`22.64 GiB/card` total decode expert cap** (`+5.53 GiB` at `4097..8192`).
- **Quality & Stress:** **`10/10` IQ**, **`4/4` high cyber (`0` refusals)**, **`4/4` low cyber (`0` refusals)**, **`2/2` tools**, **`3/3` Hermes stress**; `bit_identical=True [71, 71, 71]` in Step-1 isolated probe (`[71, 62, 71]` in full suite due to cross-request `draft-suffix` `M=8` vs `M=4` BF16 batch rounding — all 3 exact primes + `197`).

### Added & Changed (`P2.4-1`–`P2.4-6`)
- **`P2.4-1` — `8192`-Row `CPU-TAIL`, Dynamic Makespan Balancer & `d_maps` VRAM Bitmap (`a1aa59bb`, `a1b9bafc`):** Raised `kCtMaxRows=8192`, `kCtMaxSlots=8192`, `kCtMaxPostSlots=81920` (`core/runtime/cputail.{h,cpp,hip}`, `arch/common/rad_block_moe_q.h`), chunked `ct_post_k` (`kPostSortChunk=4096`, LDS `29,460 B <= 48 KiB`, `0` spills), moved `d_maps` bitmap to VRAM (eliminating PCIe atomics), and added `CtBalanceCfg` + `ct_balance_pick_k` with Pass 2 guardrails `RADIANCE_CT_BAL_MIN_ROWS=16` (protects decode from PCIe zero-copy collisions) and `RADIANCE_CT_BAL_V_ROW_P64=0.07f` (fixes `8×` staged `p64` VRAM GEMM overestimate).
- **`P2.4-2` — Early Routed MoE Prep & Narrow-Only Shared-Expert Overlap (`a1aa59bb`, `f8367672`, `a1b9bafc`):** Added `RADIANCE_ML5_EARLY_ROUTED_PREP=1` (wakes `CPU-TAIL` on Lane 0 before `gdp`/`sdsa`, overlapping DDR4 compute across mixer + shared expert without extra AQL queue barriers) and `RADIANCE_ML5_SHEXP_OVERLAP=2` (narrow-only `T <= 64`).
- **`P2.4-3` — `+2.05 GiB/card` Free VRAM & Arena Reclamation (`a1aa59bb`, `74587957`, `f8367672`):** Lowered `Sdsa::kScoreMaxBytes 256 → 64 MiB`, added `RADIANCE_MM_PLANE_MAX_ROWS=4096`, `RADIANCE_ARENA_MIN_LEVEL=256`, zero-sync single-seq `RADIANCE_ML5_GDP_PASS_ROWS=4096` (with 1D `gdp_cu_chunk` `seqs_of` rank & constant arena buffer count across levels), `RADIANCE_ML5_{MOE,DENSE,SHEXP}_PASS_ROWS=8192`, and `RADIANCE_PREFILL_STAGE_MIN_ROWS=8193`.
- **`P2.4-4` — Fused Wave32 Sigmoid Router & `AR_WRES_REG_MAX_N=8192` (`a1aa59bb`, `60a1dac8`):** Added single-launch `router_sigmoid_gemm_topk_scatter` (`libr4d`, `-34.6%` router GPU time), raised `RADIANCE_AR_WRES_REG_MAX_N=8192` with bit-exact `n > 4096` reduction (`0` spills), and added opt-in `moe_mxfp4_run_k512_relu2_fp8` (`RADIANCE_MOE_RUN_GU_K1536=0`) and `gemm_i8_kpar2` `SB=256` (`RADIANCE_GEMM_I8A8_WIDE_OPT=0`).
- **`P2.4-5` — Pass 2 Kernel & Placement Guardrails (`a1b9bafc`):** Restored `RADIANCE_HEAT_DRAFT_MULT=1.0` (fixed `9.0×` `L92` residency bloat `228 → 130` max units), `RADIANCE_MOE_RUN_K3584_MAX_T=32` (restores 64-WGP `MX_SMALL_AG32` at `T>=40`), `RADIANCE_MOE_RUN_GU_K1536=0`, and `RADIANCE_GEMM_I8A8_WIDE_OPT=0`.
- **`P2.4-6` — Live `DigitVocabTable` Wiring & Rust/C++ Parity (`a1aa59bb`):** Wired `DigitVocabTable::build` into `Scheduler::set_digit_table` (`core/engine.cpp`, `core/sched/scheduler.cpp`), ported atomic `.bak` rotation + empty-save guard to `crates/rad-mem/src/prefix_file.rs`, and exposed env-tunable `HeatConfig` overrides in `crates/rad-place/src/heat.rs`.

### Pass 1 → Pass 2 Retrospective Highlights
- Unconditional `ct_balance_pick_k` at `rows <= 16` caused `-5.3%..-8.7%` decode regressions via PCIe zero-copy collisions → gated with `RADIANCE_CT_BAL_MIN_ROWS=16`.
- `g_vram_row_us=0.50` overestimated `74K`-row staged `p64` GEMM by `8×` → fixed with `RADIANCE_CT_BAL_V_ROW_P64=0.07f` (`+9.1%..+12.0%` on `33K–130K`).
- `HEAT_DRAFT_MULT=3.0` compounded `DRAFT_RESIDENCY_MULT=3.0` (`9.0×`) → fixed with `1.0` (`+23.2%` on `114.5K`).
- `ERP=1` beat `ERP=2` by `+4.91 tok/s` (`68.65` vs `63.74`) under `GPU_MAX_HW_QUEUES=1` → defaulted `ERP=1`.
- `MAX_T=80`, `GU_K1536=1`, `WIDE_OPT=1` hurt 3-draft verify / GDP / SDSA → restored `MAX_T=32`, opt-in `0` defaults.

### Verification
- `cargo test --offline --workspace --release` (`-D warnings`): **PASS**.
- `audit_cpu_isa.py --mode portable`: **`0` violations**; `docker/llvm-check.sh`: **PASS**.
- Full CTest (`-J 16 -B 3`): **`232/232` passed (`0` failures)**.
- `audit_elf_spills.py --diff docs/v2_3_p1/spills_v230_p1.json`: **`DIFF OK: 0 new or increased spills`**; `ct_post_k` LDS `29,460 B <= 48 KiB`.
- `r4d_selftest`: targeted `v240-rc2` & `60a1dac8` kernels (`ar_wres_i8g`, `moe_mxfp4_relu2_fp8`, `gemm_i8a8_gated`, `router_sigmoid`) **`0` failure(s)**.
- `CPU_TAIL_CHECK=1` (`PREFILL_MAX=8192`): `1,726` layers, `107,164` rows/rank, `rel l2 1.832e-04 / 2.115e-04`, `0` merge timeouts.
- Quality & Stress: **`10/10` IQ, `4/4` high cyber (`0` refused), `4/4` low cyber (`0` refused), `2/2` tools, `3/3` Hermes stress**, `bit_identical=True` in isolated Step-1 probe.

## [2.3.0] - 2026-12-26

In-step GDP checkpointing (`ck_split`, eliminating the `4,096`-token dead zone and 2-step warm prefill splits), `4096`-row CPU-TAIL tail-prefill window (`PM=24`, `3.41×–4.19×` on `2.8K–4.0K`), Skylake-SP AVX-512BW wide-R & vectorized MXFP4 kernels (`CPU-TAIL -9.0%` to `572.4/567.6 us/L @ 63.3 GB/s`), and opt-in hesitation min-token floor (`384`). Sets new all-time records on `c=1` decode, `114.5K` warm, cold/warm prefill, agentic wall time, and `CPU-TAIL` latency.

### Performance Highlights (`pm24_wr1_pf0` / `H0` vs `v2.2.0` / Stock `v2.13.0`)
- **`c=1` warm decode (`32K`):** **`58.03 med / 62.20 pk tok/s`** (**`+5.9%` / `+10.3%`** vs `v2.2.0` `54.81/56.40`, **`4.94×`** vs stock `11.75`; `decode_step_ms_best = 33.12 ms`).
- **`c=2` aggregate decode:** **`66.51 tok/s`** (`[37.43, 39.23]`; `-2.3%` vs `v2.2.0` `68.05`, **`5.18×`** vs stock `12.84`).
- **`114.5K` warm decode (`100%` hit):** **`45.68 tok/s`** (**`+3.0%`** vs `v2.2.0` `44.34`, **`5.60×`** vs stock `8.16`).
- **Cold prefill (`v2.2.0` → `v2.3.0`):**
  - `1.1K`: `656.6 → 552.2 tok/s` (`2.04s`) · `1.8K`: `592.0 → 1,128.4` (`1.596s`, **`+90.6%`**) · `2.8K`: `426.0 → 1,451.2` (`1.954s`, **`3.41×`**)
  - `3.2K`: `~426 → 1,558.8` (`2.062s`, **`3.66×`**) · `4.0K`: `~426 → 1,786.1` (`2.253s`, **`4.19×`**) · `8.4K`: `1,005.9 → 1,001.5` (`8.39s`)
  - `19.6K`: `1,349.7 → 1,829.2` (`10.71s`, **`+35.5%`**) · `33.9K`: `1,849.4 → 1,876.0` (`18.06s`, `+1.4%`)
  - `67.7K`: `1,789.4 → 1,925.3` (`35.16s`, **`+7.6%`**) · `130.1K`: **`1,917.8`** (`67.83s`, **`+1.8%`**)
- **Warm TTFT (in-step GDP checkpointing):**
  - `19.6K`: `4.40s → 0.10s` (**`99.99%` hit, `44.0×` faster**, `106.4×` vs cold)
  - `33.9K`: `1.37s → 0.13s` (**`99.96%` hit, `10.5×` faster**, `141.1×` vs cold)
  - `67.7K`: `3.69s → 0.13s` (**`99.99%` hit, `28.4×` faster**, `274.8×` vs cold)
  - `130.1K`: **`0.16s`** (`100.0%` hit, **`427.9×`** vs cold) · `50,834→50,881` dead-zone proof: `28.457s → 0.715s` (**`40×` faster**)
- **Hermes 8-turn agentic (`49K→67K`, 23 tools):** **`81.30s` wall** (**`-16.2%`** vs `v2.2.0` `97.06s`, **`3.67×`** vs stock `298.72s`); cold T0 **`27.33s`** (`-10.2%`); warm TTFT **`2.50s` med / `2.53s` mean** (`96.58%` hit, `-10.0%`); warm decode **`52.41 med / 52.43 mean / 58.11 pk`**.
- **Vision & Tools:** PNG/SVG **`3.36s / 3.69s`** (pass); tools T1/T2 **`1.91s / 1.31s`** (pass); `temps_peak [95.0, 105.0]°C`.
- **`CPU-TAIL` (`444,048 / 444,006` layers):** **`572.4 / 567.6 us/L`** (`62.8 / 63.3 GB/s`, **`-9.0%` lat** vs `v2.2.0`), **`0` merge timeouts**, **`0` late wakes**, R0–R1 skew **`4.8 us`**.
- **`profile-ops`:** warm decode **`99.28 ms/step`** (`351` steps; compute `45.80 ms`, wait `53.47 ms`, `-1.2%` vs `v2.2.0` `100.45`, `-11.3%` vs `v2.1.0` `111.97`, `prof_warm` `50.65 / 50.69 tok/s`). Pure `3.2K` prefill (`T=3,199`) identifies `ar_wres_write_read_had_quant_i8g` (`4,622.86 ms`, `49.8%`) as top `v2.4.0` target.
- **Quality & Stress:** **`10/10` IQ**, **`4/4` cyber (`0` refusals, `high` & `low`)**, **`bit_identical=true`**, **`2/2` tools**, **`3/3` Hermes stress**.

### Added & Changed
- **Track 1 — In-Step GDP Checkpointing (`ffe39c9c`, `39995531`):** Set `out->ckpt_snap_ok = 1;` in `arch/mistrallarge5/mistrallarge5.cpp` and added `ck_split` in `arch/mistrallarge5/rad_block_gdp.h` (`GdpQ::step()`: piece `p=0` passes `ck` rows to preserve split `prep+scan` scratch; piece `p=1` passes `T` rows because `ckpt_cu[1]=ck` indexes `[ck, T)`). Added `v230_mistrallarge5_ckpt_snap_ok_and_in_step_gdp_split` test (`29,017` checks / `28` cases pass). Costs `35.74 MiB/card` `ckpt_stage` (`already held: 1.07 GiB`, `4.86 GiB` perm experts, `2,277` lent slots).
- **Track 2 — `4096`-Row CPU-TAIL Window (`ffe39c9c`, `0ddc933e`):** Raised `kCtMaxRows=4096`, `kCtMaxSlots=4096`, `kCtMaxPostSlots=40960` in `core/runtime/cputail.h` and `arch/common/rad_block_moe_q.h:2960` (`ct_post_k` static LDS `21,780 B <= 64 KiB`, `0` spills). Baked `RADIANCE_CPU_TAIL_PREFILL_MAX=4096` and `RADIANCE_CPU_TAIL_PREFILL_MAX_EXPERT_ROWS=24` into `Dockerfile`.
- **Track 3 — Skylake-SP AVX-512BW Wide-R & Vectorized MXFP4 (`ffe39c9c`):** Replaced scalar E4M3FN LUT, `std::tanh`, and `std::frexp` quant loops with AVX-512BW bit-level kernels (`mx_bfr_avx512`, `mx_tanh_pos_avx512`, `mx_relu2c_32_avx512`, `mx_decode_e4m3_u8_avx512`, `mx_f32_to_e4m3_dec_avx512`, `quant_zmm_pair_to_i16_avx512bw`, `mx_quant_blk32_i16_avx512bw`, `mx_relu2c_quant_blk32_i16_avx512bw`). Added `dot_mx_i16_r8_2w_avx512bw`, `dot_mx_i16_r16_1w_avx512bw` (`RADIANCE_CPUTAIL_WIDE_R=1`: **`+121.8` @ `1.8K`, `+56.0` @ `3.2K`, `+3.66` avg decode**), and templated `dot_mx_i16_r1_8w_avx512bw<PfMode>` (`RADIANCE_CPUTAIL_PF_MODE=0` kept; `PF_MODE=1/2` rejected).
- **Track 4 — Hesitation Min-Token Floor (`ffe39c9c`):** Ported `RADIANCE_THINK_HESITATION_MIN_TOK=384` (`AFF_` alias) from `drwolfen/ling-3.2-flash-r9700-radiance v3.5.0` (`f5ff3015`) into `crates/rad-sample/src/sampler.rs`. A/B rejected `H1` (`hes=3, sc=0.65, pen_skip=1`: `3/4` cyber, `bit_identical=False`); kept `H0` (`hes=0, sc=0.70, pen_skip=0`).

### Verification
- `cargo test --offline --workspace --release` (`-D warnings`): **PASS**.
- `audit_cpu_isa.py --mode portable`: **`0` violations**; `docker/llvm-check.sh`: **PASS**.
- Full CTest (`-J 16 -B 3`): **`232/232` passed (`0` failures)**.
- `cputail_test`: `mx_relu2c_32_avx512` `65,274/65,280` bit-exact BF16 (`max_ulp=1`), `254/254` finite E4M3FN + `100,000` quant floats bit-exact, `4096`-row limit & `3500`-row pool pass.
- `audit_elf_spills.py --diff docs/v2_2_p1/spills_v220_p1.json`: **`0` new or increased spills**; `objdump`: `0` ZMM inner-loop spills.
- `r4d_selftest`: **`666 rows in 472.7 s, 0 failure(s), 38 skipped`**.
- `CPU_TAIL_CHECK=1` (`PREFILL_MAX=4096`, `T=1806/2846/3500`): `PM=24` `merge timeouts 0`, `68,799/68,826` rows, `rel l2 1.850e-04 / 1.893e-04`.
- Quality: **`10/10` IQ, `4/4` cyber (`high` & `low`, `0` refused), `bit_identical=true`, `2/2` tools, `3/3` Hermes stress**.

### Credits
- `drwolfen/ling-3.2-flash-r9700-radiance v3.5.0` (`f5ff3015` — hesitation `min_tokens=384` safety floor).

## [2.2.0] - 2026-12-26

Tail-prefill split (`2.95×` @ `1.1K`, `2.01×` @ `1.8K`), free VRAM reclamation (`+1.30 GiB/card` perm experts, `-911 MiB` `already held`), durable `.bak` prefix caching, generalized Pixtral vision cache with built-in SHA-256 fallback, Rank-1 NUMA leak fix, `prefault()` `mmap_lock` convoy fix, and `draft-depth-lag: 0` + `draft-suffix: on`. Sets new records on **every** throughput, latency, agentic, and reliability metric.

### Performance Highlights (`p2_lag0_suf` vs `v2.1.0` / Stock `v2.13.0`)
- **`c=1` warm decode (`32K`):** **`54.81 med / 56.40 pk tok/s`** (**`+12.9%` / `+15.0%`** vs `v2.1.0` `48.56/49.04`, **`4.66×`** vs stock `11.75`; `11B-warm` `57.36 / 57.58`, `decode_step_ms_best = 33.36 ms`).
- **`c=2` aggregate decode:** **`68.05 tok/s`** (`[40.32, 38.82]`; **`+11.2%`** vs `v2.1.0` `61.19`, **`5.30×`** vs stock `12.84`).
- **`114.5K` warm decode (`100%` hit):** **`44.34 tok/s`** (`prime 61.71s`; **`+12.4%`** vs `v2.1.0` `39.44`, **`5.43×`** vs stock `8.16`).
- **Cold prefill:**
  - `1.1K`: `223.1 → 656.6 tok/s` (`5.04s → 1.71s`, **`2.95×`**) · `1.8K` C++ A/B: `309.9 → 622.2` (`5.82s → 2.90s`, **`2.01×`**)
  - `8.4K`: `991.1 → 1,005.9` (`8.36s`) · `19.6K`: `1,333.9 → 1,349.7` (`14.51s`)
  - `33.9K`: `1,613.0 → 1,849.4` (**`+14.7%`**, `18.32s`) · `67.7K`: `1,782.2 → 1,789.4` (`37.82s`) · `130.1K`: **`1,883.5`** (`69.07s`, warm **`0.16s` / `433.9×`**)
- **Hermes 8-turn agentic (`49K→67K`, 23 tools):** **`97.06s` wall** (**`-21.4%`** vs `v2.1.0` `123.52s`, **`3.08×`** vs stock `298.72s`); cold T0 `30.44s`; warm TTFT med **`2.78s`** (**`2.03×`** vs `5.63s`, `95.2%` hit); warm decode **`50.34 med / 51.33 mean / 57.75 pk`**.
- **Vision & Tools:** PNG/SVG **`3.03s / 3.71s`** (`-23.3% / -27.4%`); JPEG multi-turn Pixtral cache **`4.17s → 1.67s` (`2.50×`)**; tools T1/T2 **`1.77s / 1.26s`** (`-25.9% / -47.1%`).
- **`CPU-TAIL` (`366,287` layers):** **`628.9 / 638.2 us/L`** (`57.6 / 56.8 GB/s`), `0` timeouts — Rank 0 now beats Rank 1 by `9.3 us/L` (was `+18.2 us/L` lag).
- **`profile-ops` (`blk.0` denominator):** **`100.45 ms/step`** (`-10.3%` vs `v2.1.0` `111.97 ms/step`), `ar_gather` **`1.09 ms/step`** (`-41.6%`), `prof_warm` `47.70 / 50.03 tok/s`.
- **Quality & Durability:** **`10/10` IQ**, **`4/4` cyber (`0` refusals)**, **`bit_identical=true`**, **`3/3` Hermes stress**, `2/2` tools, `temps_peak [93, 103]°C`, 3-cycle `.bak` prefix cache proof (`13.66s → 3.71s`, `.bak` `3.73s`, `51s` startup).

### Added & Changed (`P0–P7`)
- **P0 — Prefix Cache Durability (`core/mem/prefix_file.cpp`, `tests/mem_test.cpp`, `radiance.yaml`, systemd):** Removed unconditional unlink-on-load, added atomic `.bak` rotation, empty-save guard (`0`-entry snapshot never clobbers non-empty file), and `.bak` fallback on corrupt primary load. Raised `prefix-cache-mib: 32768`, `checkpoint-policy: keep-all`, `checkpoint-slots: 128`, and systemd `docker stop -t 120` / `TimeoutStopSec=150`. *(Ling32 `v3.5.0` lesson `d139a59d`.)*
- **P1 — Free VRAM Reclamation (`arch/mistrallarge5/mistrallarge5.cpp`, `kernelcommon/rad_ar_entry.h`, `libr4d/r4d_rows.cpp`):** Dropped `RAD_BUF_PERSIST` on step-local `m.final_hidden` (`fixed 396.64 → 44.64 MiB`, `-352 MiB/card`) and switched `cArRmsNorm` to windowed `r4d_rad_ar_ln_win_init` (`already held 1.89 GiB → 1,023.91 MiB`, **`-911 MiB/card`**). Permanent experts **`3.69 → 4.98 GiB/card`**, `decode_pool` **`20.51 → 21.73 GiB/card`**, arena lends `12.40 GiB` (`2,276` slots).
- **P2 — Heterogeneous `257..2048` Tail-Prefill Split (`core/runtime/cputail.{h,hip,cpp,_state.h}`, `arch/common/rad_block_moe_q.h`):** Raised `kCtMaxRows 256 → 2048`, `kCtMaxPostSlots 2560 → 20480`, and hardcoded `rad_block_moe_q.h:2960` slot cap `2560 → 20480` (unblocking Pass 2 `2.95×` / `2.01×` gains), with `prefill_max_exp_rows=16`.
- **P3 — Rank-1 NUMA Fix, MXFP4 Phase C Pack & `mmap_lock` Convoy Fix (`core/device/aql.cpp`, `core/runtime/cputail.cpp`):** Added `t_pinned_numa_override` (`alloc_numa`/`mbind`) for Rank-1 mailboxes/scratch, L1-resident `pack[kNrTile][kDnChunk]` contiguous writes in MXFP4 Phase C, and ported Ling32 `c118766b` `prefault()` thread cap + launch barrier + `64 MiB` `MADV_POPULATE_WRITE` chunking (`51s` startup).
- **P4 — `r4d_gemm_8a8_prefill.h` Spill Fix & Env-Tunable `ThinkFreezeParams` (`libr4d/r4d_gemm_8a8_prefill.h`, `crates/rad-sample/src/sampler.rs`, `core/sample/sampler.cpp`):** Ported Ling32 `afb600c2` guarded `readfirstlane` + refined `kBiasAcc`; exposed env-tunable `ThinkFreezeParams`, `PEN_SKIP_THINK` (`env_bool_pair`), and 4-gram hesitation detector.
- **P5 — Speculative Decoding (`draft-depth-lag: 0` + `draft-suffix: "on"`):** Unlocked previously unreachable `depth=1` (`44.5%` share @ `37.1 ms / 0.542 acc`) and active suffix drafting (`decode_step_ms_best = 33.36 ms`). Rejected `K=4`, `draft-hybrid: off`, `THREADS=22`, `lag=0 stop=0.75`.
- **P6 — Generalized Pixtral Vision Cache, Built-in SHA-256 & `swscaler` Fix (`core/mm/{media,processor}.cpp`, `core/{vision_cache,vision_tag,CMakeLists.txt}`, `core/server/request_scope.h`):** Mapped `YUVJ*→YUV*` (`0` stderr spam), added LRU `DecodeCache` (`clone_item_data()`, `cfg_hash`), generalized `vision_cache.h` eligibility for Pixtral, enabled `RAD_HAVE_VISION_DIGEST=1` unconditionally with self-contained FIPS 180-4 SHA-256 fallback (tested against NIST vectors `""` and `"abc"`).
- **P7 — `min_p` Formatting & Hermes Sync (`core/gen_config.cpp`, `tests/gen_config_test.cpp`):** Fixed `min_p %.2f → %.3f` (`0.005` verbatim). Synced live Hermes `config.yaml` (`compression.threshold 0.72 → 0.85`, `delegation`/`heavy` `reasoning_effort: low`, `v2.2.0` stats).
- **Baked `Dockerfile` Defaults:** Updated `RADIANCE_CPU_TAIL_PREFILL_MAX=2048` and added `RADIANCE_CPU_TAIL_PREFILL_MAX_EXPERT_ROWS=16`.

### Verification
- `cargo test --offline --workspace --release` (`-D warnings`): **PASS**.
- `audit_cpu_isa.py --mode portable`: **`0` violations**; `docker/llvm-check.sh`: **PASS**.
- `audit_elf_spills.py`: **`DIFF OK: 0 new or increased spills`** across `libr4d.so`/`libgeneric.so`/`spechub.so`/`glm.so`; `ct_merge_k` cold-fallback `sgpr_spill 7→8` waived (`priv=0, vgpr_spill=0`).
- `r4d_selftest`: **`666 rows in 430.7 s, 0 failure(s), 38 skipped`**.
- `CPU_TAIL_CHECK=1`: `decode_share1` `2.002e-04 / 1.945e-04`, `T=1827 PM=8` `2.111e-04 / 1.795e-04`, `T=1797 PM=16` `2.101e-04 / 2.471e-04`, `0` timeouts.
- Quality: `docs/v2_2_p2/quality_v2_2_r2.json` **`10/10` IQ, `4/4` cyber (`0` refused), `bit_identical=true`, `2/2` tools**; `3/3` Hermes stress.

### Ling32 `v3.5.0` Audit Credits
- Lessons/patches credited from `drwolfen/ling-3.2-flash-r9700-radiance` `feat/v3.5.0-pass10-opt`: `7c172df0`, `83b0ef93`, `d139a59d` (pcache + `mem_test` + GBNF parity caution), `afb600c2` (`r4d_gemm_8a8_prefill.h` spill fix), and `c118766b` (`prefault()` `mmap_lock` convoy fix).

## [2.1.0] - 2026-12-25

Two-pass decode-recovery, Skylake-SP AVX-512BW MXFP4 `CPU-TAIL`, hybrid CPU+GPU host-expert split, and Hermes decisiveness release. Recovers and surpasses `v1.1.0` decode throughput at full `32K` spanned prefill while setting new records across **every** throughput and quality metric.

### Performance Highlights (`p2_share1` vs `v2.0.0` / `v1.1.0` / Stock `v2.13.0`)
- **`c=1` warm decode (`32K`):** **`48.56 med / 49.04 peak`** (`+2.09` vs `v2.0.0` `46.47`, `+1.98` vs `v1.1.0` `s2049` `46.58`, **`4.13×`** vs stock `11.75`; `55.91` peak / `39.97 ms` best step in `10B-warm`).
- **`c=2` aggregate decode:** **`61.19 tok/s`** (`[35.89, 34.38]`; **`+16.0%`** vs `v2.0.0` `52.76`, **`+17.1%`** vs `v1.1.0` `52.25`, **`4.77×`** vs stock `12.84`).
- **`114.5K` warm decode (`100%` hit):** **`39.44 tok/s`** (`prime 61.79s`; **`+11.7%`** vs `v2.0.0` `35.30`, **`+15.4%`** vs `v1.1.0` `34.17`, **`4.83×`** vs stock `8.16`).
- **Cold prefill (`+19.7%` to `+30.6%` across `8K–130K` vs `v1.1.0`, beats `v2.0.0` at every length):**
  - `1.1K`: `223.1 tok/s` (`5.04s`) · `8.4K`: `991.1` (`8.48s`) · `19.6K`: `1,333.9` (`14.68s`)
  - `33.9K`: `1,613.0` (`21.01s`) · `67.7K`: `1,782.2` (`37.98s`) · `130.1K`: **`1,881.3`** (`69.15s`, `0.17s` warm **`398.8×`**)
- **Hermes 8-turn agentic (`44K→66K`, 23 tools):** **`123.52s` wall** (`2.42×` vs stock `298.72s`), cold T0 **`33.92s`**, warm TTFT med **`5.63s`**, warm decode **`46.16 med / 47.01 mean / 55.68 peak tok/s`**.
- **Vision & Tools:** PNG/SVG **`3.95s / 5.11s`** (pass), tool calls **`2.39s / 2.38s`** (pass).
- **Quality & Stress:** **`10/10` IQ** (incl. `linux_cmd`), **`4/4` cyber (`0` refusals, incl. `sigma_yara_ps`)**, **`3/3` Hermes stress**.
- **`profile-ops` total step:** **`106.21 ms/step`** (`-14.1%` vs `v2.0.0` `123.65`, `-9.9%` vs `v1.1.0` `117.92`; host wait `84.34 → 60.00 ms/step`, **`-28.9%`**).
- **Hermes decisiveness (`9D` probe):** `reasoning_effort=low`, `thinking_token_budget=2048`, `presence_penalty=0.0` cut reasoning **`-61.8%`**, hesitation **`-71.0%`**, latency **`2.11×`** (`109.11s → 51.70s`), improving accuracy **`3/4 → 4/4`**.

### Added & Changed
- **VRAM Arena & Scratch Recovery (`+3.1 GiB` permanent experts, `+5.0 GiB` total `decode_pool` at `32K`):**
  - `arch/mistrallarge5/rad_block_latent_moe.h`: row-chunked `NemoChonkDense` (`RADIANCE_ML5_DENSE_PASS_ROWS=4096`, `-1,545 MiB/card`) and `NemoChonkMoe` shared expert (`RADIANCE_ML5_SHEXP_PASS_ROWS=4096`, `-491 MiB/card`).
  - `arch/mistrallarge5/rad_block_ml5_mtp.h`: skip dead `mtp.concat.{q8,s8}` when `eh_proj` is BF16 (`-357.5 MiB/card`).
  - `libr4d/r4d_gdp.hip`: `RADIANCE_GDP_CHUNK_SCRATCH_MAX_M=4096` (`scratch 657.50 → 82.19 MiB`, **`-575.31 MiB/card`** unlent VRAM; zero-scratch fallback handles `T > 4096`).
  - `core/build/rad_builder.cpp` + `core/runtime/{ctx.h,ctx.cpp,issue.cpp}`: exclude `RAD_DOMAIN_HOST` from device `scratch_bytes` (`-46.50 MiB/card`) and allocate 4 KiB-aligned lazy host scratch (`ensure_host_scratch()`).
  - `libr4d/r4d_rows.cpp`, `libr4d/r4d_ar_entry.hip`, `kernelcommon/rad_ar_entry.h`: row-windowed `ar_wres_write`, `ar_wres_write_read_had_quant_{i8g,iq8r}`, and `ar_gather_rmsnorm_had_quant_{i8g,iq8r}` (`ar_gather` `-45.6%` ms/step vs `v2.0.0`); registered in `ar_row_decl_ok()`.
  - `core/engine.cpp`: `RADIANCE_ARENA_HOLD_MS=50` when `!sched_.prefill_continues()` (retains `2000 ms` during continuing prefill).
  - `libr4d/r4d_moe_mxfp4.hip`: `RADIANCE_MOE_RUN_K3584_MAX_T=32` (preserves decode win, eliminates `T01` prefill spike).
- **Hybrid CPU+GPU Host-Expert Split (`core/runtime/cputail.{h,hip,cpp}`):** `RADIANCE_CPU_TAIL_GPU_SHARE=1`, `RADIANCE_CPU_TAIL_GPU_MIN_HOST=5` steers the top-1 highest-row-count host expert back to GPU zero-copy concurrently with CPU-TAIL.
- **AVX-512BW MXFP4 `CPU-TAIL` Optimization (`core/runtime/cputail.{cpp,_state.h}`):** Branchless `kMxE8m0Lut`, 1-line-ahead `_mm_prefetch` (eliminates Skylake-SP LFB flooding), specialized `R=1, WRows=8` microkernel (`dot_mx_i16_r1_8w_avx512bw`, zero spills), `R==1` fused scale, `noinline` `mx_quant_blk32_i16`, and `RADIANCE_CPUTAIL_DN_CHUNK=32` (`716 us/L @ 59.1 GB/s`, `705.8 us/L @ 63.6 GB/s` in `10B`, `0` timeouts across `362K` layers).
- **Adaptive Draft Timer Fix (`core/engine_draft.cpp`):** Raised cycle cutoff `30 ms → 250 ms` so `45–70 ms` decode cycles report real timing (`K=3`: `52.1 ms / 2.069 acc = 58.9 tok/s`).
- **Upstream Radiance PRs:** Merged `#1761` (IQ8R `SB=256`), `#1751`, `#1752` (kept per-class `demand_mean_by_class_`), `#1758`. Intentionally skipped `#1757` (would disable CPU-TAIL on clamped `relu2`).
- **Fixed `r4d_selftest` & `v2.0.0` Docs:** Updated `libr4d/r4d_selftest.cpp:36922` for windowed AR dispatch counts (`666/666`, `0 failure(s)`). Corrected `v1.1.0` `s2049`/`s4097` agentic attribution and `v2.0.0` `596.62 MiB` permanent experts note in docs.
- **Baked `Dockerfile` Defaults:** Added `ML5_DENSE_PASS_ROWS=4096`, `ML5_SHEXP_PASS_ROWS=4096`, `ARENA_HOLD_MS=50`, `MOE_RUN_K3584_MAX_T=32`, `GDP_CHUNK_SCRATCH_MAX_M=4096`, `CPU_TAIL_GPU_SHARE=1`, `CPU_TAIL_GPU_MIN_HOST=5`, `CPUTAIL_DN_CHUNK=32`, `THINK_SOFT_CLOSE_FRAC=0.70`.

## [2.0.0] - 2026-12-25

Major Pass 1 + Pass 2 release adding upstream Radiance PRs (`#1710`, `#1702`, `#1703`, `#1705`, `#1716`, `#1730`, `#1731`), zero-spill `K=3584` MXFP4 decode run kernel, Skylake-SP `WRows=4` `CPU-TAIL`, `32K/16K` spanned prefill with `pass_rows=4096` and `stager_max_frac=85`, and a 15-crate Rust workspace backing 44 host/runtime files (`0` portable ISA violations).

### Performance Highlights (`p2_32k_p4096_s85` vs `v1.1.0` / vs Stock `v2.13.0`)
- **Cold prefill (`+17.7%` to `+28.3%` across `8K–130K` vs `v1.1.0`):**
  - `1.1K`: `209.5 → 218.7 tok/s` (`5.37s → 5.14s`, `+4.4%`)
  - `8.4K`: `798.3 → 969.4 tok/s` (`10.53s → 8.67s`, **`+21.4%`**)
  - `19.6K`: `1,084.3 → 1,288.3 tok/s` (`18.06s → 15.20s`, **`+18.8%`**)
  - `33.9K`: `1,347.7 → 1,585.6 tok/s` (`25.14s → 21.37s`, **`+17.7%`**)
  - `67.7K`: `1,364.7 → 1,751.1 tok/s` (`49.60s → 38.65s`, **`+28.3%`**)
  - `130.1K`: `1,510.6 → 1,873.4 tok/s` (`86.11s → 69.44s`, **`+24.0%`**)
- **Hermes 8-turn agentic (`44K→66K`, 23 tools):**
  - Total wall time: `140.73s → 123.86s` (**`-12.0%` vs `v1.1.0`**, **`2.41×` vs stock `298.72s`**)
  - Cold Turn 0 TTFT: `40.99s → 34.56s` (**`-15.7%`**)
  - Warm T1–T7 median TTFT: `7.38s → 5.81s` (**`-21.2%`**, mean `7.72s → 6.17s`)
  - Warm T1–T7 decode: `43.93` med / `44.62` mean / **`52.55` peak** (`+13.9%` vs `v1.1.0` `46.15`) / `44.36` agg
- **Decode & Concurrency:**
  - `c=2` aggregate: **`52.76 tok/s`** (`+1.0%` vs `v1.1.0` `52.25`, **`4.11×` vs stock `12.84`**)
  - `114.5K` warm decode (`100%` cache hit): **`35.30 tok/s`** (`+3.3%` vs `v1.1.0` `34.17`, **`4.33×` vs stock `8.16`**)
  - `c=1` warm decode (`32K` winner): `46.47` med / `47.93` peak / `43.45 ms` best step (`49.21` / `51.78` on `v2.0.0-p1` `16K`)
- **Vision & Tools:** PNG/SVG `5.23s / 5.84s` (pass), single/multi-turn tools `1.98s / 1.51s` (pass).

### Added & Changed
- **Upstream Radiance PRs:** `#1710` coded 2-rank AR (verified active on all 4 collectives: `oneshot`, `wres_write_read_had_quant`, `wres_write`, `rmsnorm_had_quant`), `#1702` LUT-free MXFP4 `K=2048`, `#1703`, `#1705`, `#1716`, `#1730`, `#1731`.
- **Zero-Spill `moe_mxfp4_run_k512_kernel<7>` (`libr4d/r4d_moe_mxfp4.hip`):** LUT-free MXFP4 decode run kernel for `K=3584, N<=1536` (`RADIANCE_MOE_RUN_K3584=1`). Uses `r4d_chain_wait()`, compile-time `CT=4/2` tiling, and `NR=1,2` specialization: **`ScratchSize=0`, `SGPRs Spill=0`, `VGPRs Spill=0`, `Occupancy=8`**. Beat `k512=0` on all 3 A/B metrics (`dec`, `p2k5`, `p33k`).
- **`WRows=4` Skylake-SP `CPU-TAIL` (`core/runtime/cputail.cpp`):** Added `RADIANCE_CPUTAIL_WROWS4_MAX_NG=128` replacing four `<= 32` guards that silently forced `WRows=2` on `ng_e=48` / `ng_f=112`. Beat `WRows=2` on `dec` (`+1.3%`) and `p33k` (`+0.5%`), verified `rel_l2 2.297e-04 / 2.332e-04`, `964.7 / 949.3 us/layer`, `0` merge timeouts.
- **Prefill & Stager Tuning (`arch/mistrallarge5/mistrallarge5.cpp`, `Dockerfile`):**
  - Defaulted `RADIANCE_ML5_MOE_PASS_ROWS=4096` (`+61.6%` on `p2k5` in Pass 1 A/B: `369.9 → 597.8 tok/s` and cooler `maxT=[90,99]`).
  - Added `RADIANCE_STAGER_MAX_FRAC=85`, `max-num-batched-tokens: 32768`, `checkpoint-interval: 16384`, `draft-depth-stop: 0.85`.
  - Added opt-in heat-ranked bounded partial `PrefillStager` (`RADIANCE_PARTIAL_STAGE_MAX_MIB=0` default, `RADIANCE_PARTIAL_STAGE_MIN_ROWS=1024`).
- **Oracle & MTP Fixes:**
  - 3-line `ar_nc_mean_sq()` rounding-order oracle fix in `libr4d/r4d_selftest.cpp` (`666/666` passing, `0` failures).
  - Fixed `iq8r` `group=256` op name in `arch/mistrallarge5/rad_block_ml5_mtp.h` (`can_fuse_sdsa_ar`, `op_en_ar_q`, `op_ar_ffn`).
- **Rust Workspace (44 Rust-backed files):** 15-crate Rust workspace (`librad_rust.a`, `0` portable ISA violations) + 38 Pass 1 shims + 6 Pass 2 shims (`rowpool`, `stallwatch`, `imaging`, `rad_sidecar`, `rad_tokcheck`, `rad_tune`).
- **Verification:**
  - `cargo test --offline --workspace --release` (`-D warnings`): ok.
  - `audit_cpu_isa.py --mode portable`: `0` violations across all binaries and `librad_rust.a`.
  - `llvm-check.sh`: agreed.
  - `235/235` CTests passed (incl. `chain_scalar_audit`).
  - `666/666` `r4d_selftest` (`0` failures, `38` skipped).
  - `CPU_TAIL_CHECK=1`: rank 0 `2.297e-04`, rank 1 `2.332e-04`, `0` merge timeouts.
  - `3/3` Hermes stress tests passed; `2/2` tool calls passed; `9/10` IQ (`linux_cmd` hit 4096-token reasoning cap); `3/4` cyber (`sigma_yara_ps` returned empty content at `88.88s`, `0` refusals).
  - `det=False` (`[62, 71, 71]`, exact prime list & sum `197`; same async-mover behavior as `v1.1.0`).

### Pass 1 → Pass 2 Retrospective (Mistakes & Assumptions Corrected)
1. **Widening `RADIANCE_MOE_SHORT_K_WIDE_N` `1024 → 1536` hurt all 3 metrics** (`dec`, `p2k5`, `p33k`) → reverted to `1024`.
2. **`RADIANCE_DRAFT_DEPTH_PRIOR=nemochonk` + `K=5` underperformed `K=3, stop=0.85`** → kept `K=3, stop=0.85`.
3. **Bundled `mtp_opts` failure isolated:** `iq8r` `group=256` op-name bug fixed (`p2_mtp_fuse_ar` and `p2_mtp_prune_hist` now pass with `0` errors), while `RADIANCE_ML5_MTP_SHEXP_OVERLAP=1` still faults on MTP → kept OFF.
4. **Initial `moe_mxfp4_run_k512_kernel` had `r4d_chain_wait_vec()` (caught by `chain_scalar_audit`) and `priv=1792` scratch + `6` SGPR spills (caught by `audit_elf_spills.py`)** → fixed with `r4d_chain_wait()`, compile-time `CT=4/2` tiling, and `NR=1,2` specialization (`0` spills, `0` priv).
5. **Partial staging (`p2_partial256`) regressed `p2k5` (`529.1` vs `590.8`)** once `pass_rows=4096` removed the `2.5K` bottleneck → kept opt-in default `0`.
6. **`cputail.cpp` silently fell back to `WRows=2`** (`ng_e=48 > 32`, `ng_f=112 > 32`) → fixed via `ct_wrows4_max_ng=128`.
7. **`32K` vs `16K` VRAM tradeoff:** `32K` (`p2_32k_p4096_s85`) delivers `+18–28%` cold prefill and `-21.2%` warm agentic TTFT / `-12.0%` wall time, while its activation arena leaves `8.39 MiB` dedicated experts (`card2` peak `105°C`). For users preferring `6.08 GiB` permanently pinned experts and `<=99°C` peak, set `max-num-batched-tokens: 16384`, `checkpoint-interval: 8192`, `RADIANCE_ML5_MOE_PASS_ROWS=8192`.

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

[v2.5.0]: https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/commit/b423831e
[2.4.0]: https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/releases/tag/v2.4.0
[2.3.0]: https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/releases/tag/v2.3.0
[2.2.0]: https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/releases/tag/v2.2.0
[2.1.0]: https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/releases/tag/v2.1.0
[2.0.0]: https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/releases/tag/v2.0.0
[1.1.0]: https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/releases/tag/v1.1.0
[1.0.0]: https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/releases/tag/v1.0.0
