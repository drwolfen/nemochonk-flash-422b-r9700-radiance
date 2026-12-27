# NemoChonk-Flash-422B-r9700-Radiance v2.4.0 Retrospective

Date: `2026-12-27`

## What Worked (Big Wins)
1. **`8192`-row `CPU-TAIL` window + dynamic makespan balancer (`ct_balance_pick_k`) + `d_maps` VRAM bitmap + chunked `ct_post_k` (`a1aa59bb`, `a1b9bafc`):**
   - Doubled `kCtMaxRows`/`kCtMaxSlots` (`4096 → 8192`) and `kCtMaxPostSlots` (`40960 → 81920`) while chunking `ct_post_k` (`kPostSortChunk=4096`) to stay at **`29,460 B <= 48 KiB` LDS with `0` spills** and moving `d_maps` to VRAM to eliminate PCIe atomics.
   - Crushed the `4097..8192` prefill cliff (`4.0K` `586.0 → 1,808.8 tok/s` **`3.09×`**, `6.0K` `830.3 → 2,044.5 tok/s` **`2.46×`**), slashed pure `3.2K` `profile-ops` GPU time **`9,285.0 → 4,880.4 ms` (`-47.4%`)** with `ar_wres` **`9.25×–9.61×` faster** (`4,622.9 → 499.7 / 480.9 ms`), and pushed `CPU-TAIL` across `447K` live layers down to **`549.2 / 550.5 us/L` (`62.9 GB/s`, `-4.1%` lat, `1.3 us` R0–R1 skew, `0` timeouts)**.
2. **Early routed MoE prep (`RADIANCE_ML5_EARLY_ROUTED_PREP=1`) + narrow-only shared-expert overlap (`RADIANCE_ML5_SHEXP_OVERLAP=2`, `T <= 64`) (`a1aa59bb`, `a1b9bafc`):**
   - Waking `CPU-TAIL` on Lane 0 before `gdp`/`sdsa` overlaps DDR4 host-expert compute across the entire mixer + shared expert without introducing an extra dual-lane AQL fork/join barrier under `GPU_MAX_HW_QUEUES=1`.
   - Slashed `profile-ops` per-step wait **`53.47 → 34.45 ms/step` (`-35.6%`)** and total step time **`99.28 → 88.22 ms/step` (`-11.15%`)**, driving `c=1` warm decode to **`66.10` (`68.65` probe, `+13.9%..+18.3%`)**, `c=2` aggregate to **`79.97 tok/s` (`+20.2%`)**, and Hermes 8-turn warm decode to **`57.82 med / 64.51 pk` (`+10.3% / +11.0%`)**.
3. **`+2.05 GiB/card` free VRAM reclamation (`4.86 → 6.91 GiB` permanent experts, `already held 1.07 GiB → 552.94 MiB`, `arena 7.84 → 6.74 GiB`):**
   - Combined `Sdsa::kScoreMaxBytes 256 → 64 MiB`, `RADIANCE_MM_PLANE_MAX_ROWS=4096`, `RADIANCE_ARENA_MIN_LEVEL=256`, zero-sync single-seq `RADIANCE_ML5_GDP_PASS_ROWS=4096`, `RADIANCE_ML5_{MOE,DENSE,SHEXP}_PASS_ROWS=8192`, and `RADIANCE_PREFILL_STAGE_MIN_ROWS=8193`.
   - Raised total decode expert capacity to **`22.64 GiB/card`** (`+1.03 GiB` vs `v2.3.0`, **`+5.53 GiB` at `4097..8192`**), lifted `L92` permanent residency `52 → 95` slots, and boosted `114.5K` warm decode **`45.68 → 56.27 tok/s` (`+23.2%`)**.
4. **Fused Wave32 `router_sigmoid_gemm_topk_scatter` & register-resident `AR_WRES_REG_MAX_N=8192` (`a1aa59bb`, `60a1dac8`):**
   - Cut decode router GPU time **`-34.6%`** (`104.9 → 68.6 ms` in equivalent window) and kept `n=5632` TP2 `ar_wres_write_read_had_quant_i8g` register-resident with `0` spills and bit-exact `n > 4096` reduction.
5. **Live `DigitVocabTable` progression wiring & Rust/C++ parity (`a1aa59bb`):**
   - Wired `DigitVocabTable::build` into `Scheduler::set_digit_table` (`engine.cpp` + `scheduler.cpp`), lifting suffix-assisted decode (`Suite 3`) **`86.0–88.8 → 92.1–102.7 tok/s` (`+15.7%`)**; ported atomic `.bak` rotation + empty-save guard to `crates/rad-mem/src/prefix_file.rs` and env-tunable `HeatConfig` overrides to `crates/rad-place/src/heat.rs`.

## Mistakes Made & Incorrect Assumptions Corrected in Pass 2 (`Window #13C` → `a1b9bafc` → `Window #14`)

Window #13C (`v240-rc`, Pass 1) proved that prefill and agentic gains were real, **but** exposed severe decode regressions (`c=1 58.03 → 54.96`, `c=2 66.51 → 62.14`, `114.5K 45.68 → 41.72`, `19.6K 1,829 → 1,641`, `130.1K 1,918 → 1,900`, `IQ 8/10`, `bit_identical=False`). Diagnosing those regressions via `profile-ops` and server logs uncovered six incorrect Pass 1 assumptions — every one fixed and verified in Pass 2 (`a1b9bafc` / `Window #14`):

1. **Mistake 1 — Running `ct_balance_pick_k` unconditionally on narrow decode (`rows <= 16`):**
   - *Wrong assumption:* A single continuous makespan model would beat static `GPU_SHARE=1` across all step sizes `1..8192`.
   - *What actually happened:* On decode/verify (`rows <= 16`, `n_host >= 10`), `ct_balance_pick_k` steered `2–4` host experts over PCIe Gen3 ×16 zero-copy, colliding with host-staged TP2 all-reduces (`-5.3%` `c=1`, `-6.6%` `c=2`, `-8.7%` `114.5K`).
   - *Pass 2 fix:* Added **`RADIANCE_CT_BAL_MIN_ROWS=16`** (`cputail.{h,cpp,hip}`), keeping `GPU_SHARE=1, GPU_MIN_HOST=5` on decode/`C=2` and reserving `ct_balance_pick_k` for `rows > 16` prefill.
2. **Mistake 2 — Using decode-calibrated `g_vram_row_us = 0.50 us/row` for `8,192`-row staged `p64` prefill:**
   - *Wrong assumption:* Per-row VRAM MoE time scales linearly from decode (`0.50 us/row`) up to `74,000` staged expert-rows.
   - *What actually happened:* `0.50 us/row` overestimated GPU `p64` tiled GEMM time by `~8×` (`38.8 ms` estimated vs `~4.8 ms` actual), causing `ct_balance_pick_k` to offload the remaining `15%` unstaged experts onto `CPU-TAIL` (`+0.58s` per `8,192`-row pass, dragging `19.6K–130.1K` below `v2.3.0`).
   - *Pass 2 fix:* Added **`RADIANCE_CT_BAL_V_ROW_P64 = 0.07f`** when `n_vram_rows > 4096`. Long cold prefill jumped from a regression to **`+9.1%..+12.0%` all-time records** (`33.9K 2,046.5`, `67.7K 2,131.7`, `130.1K 2,148.8 tok/s`).
3. **Mistake 3 — Double-multiplying MTP draft residency (`RADIANCE_HEAT_DRAFT_MULT=3.0` × `RADIANCE_DRAFT_RESIDENCY_MULT=3.0` = `9.0×`):**
   - *Wrong assumption:* Raising the new `heat.rs` draft multiplier to `3.0` mirrored `RADIANCE_DRAFT_RESIDENCY_MULT=3.0`.
   - *What actually happened:* The two multipliers compounded to `9.0×`, bloating MTP Layer 92 from `123` to `228` resident units and starving trunk MoE layers (`+8,360` readmits).
   - *Pass 2 fix:* Set **`RADIANCE_HEAT_DRAFT_MULT=1.0`**. Max residency dropped back to `130` units/layer, lifting `114.5K` warm decode **`41.72 → 56.27 tok/s` (`+23.2%` vs `v2.3.0`)**.
4. **Mistake 4 — Assuming `EARLY_ROUTED_PREP=2` (dual-lane overlap) beats `EARLY_ROUTED_PREP=1` (Lane 0 pre-mixer wake) under `GPU_MAX_HW_QUEUES=1`:**
   - *Wrong assumption:* `Window #13B` saw `erp2` lead `erp0` (`75.52` vs `65.95` on short decode), so `ERP=2` was baked in `f8367672`.
   - *What actually happened:* In Pass 2's controlled 3-arm probe (`probe_p2_erp{0,1,2}_sh*`), **`ERP=1` beat `ERP=2` by `+4.91 tok/s` (`68.65` vs `63.74`)** because waking `CPU-TAIL` on Lane 0 before `gdp`/`sdsa` avoids an extra dual-lane AQL fork/join barrier on a single hardware queue while still overlapping DDR4 compute across the entire mixer + narrow shared expert (`SHEXP_OVERLAP=2`).
   - *Pass 2 fix:* Defaulted **`RADIANCE_ML5_EARLY_ROUTED_PREP=1`**.
5. **Mistake 5 — Extending `48`-block `moe_mxfp4_run_k512` to `MAX_T=80` / `GU_K1536=1` and `GEMM_I8A8_WIDE_OPT=1` (`SB=256, KW=2`):**
   - *Wrong assumption:* Expanding the narrow decode run kernel to `T=80` and fusing `gate_up` + `SB=256` `kpar2` would speed up 3-draft verify (`M=4`) and `C=2` (`M=8`).
   - *What actually happened:* At `T=40..80`, `48`-block `run_k512` underutilizes R9700's `64` WGPs (`+33..38%` slower than `MX_SMALL_AG32`, costing `3.3 ms/step`), and `KW=2` `gemm_i8_kpar2` lost `2×` K-parallelism on `N=15360` GDP (`+9.5%`) and `N=4608` SDSA (`+20.6%`) while changing K-reduction order across `M<=16` vs `M>=17`.
   - *Pass 2 fix:* Restored **`RADIANCE_MOE_RUN_K3584_MAX_T=32`** and made **`RADIANCE_MOE_RUN_GU_K1536=0`** and **`RADIANCE_GEMM_I8A8_WIDE_OPT=0`** opt-in.
6. **Mistake 6 — Early Pass 1 kernel/graph subtleties & post-reset `card1` KFD hang:**
   - Caught by `r4d_selftest` and fixed before shipping: bit-exact `n > 4096` `ar_wres_i8g` reduction and `a_order=token` indexing in `moe_mxfp4_run_k512_relu2_fp8` (`60a1dac8`), 1D `gdp_cu_chunk` `seqs_of` rank and constant arena buffer count across plan levels (`74587957`), plus a post-reset `card1` KFD queue wedge cleared by host reboot and guarded in `scripts/v24_full_suite.sh` via `--name "${CNAME}-selftest"` + `timeout -k 10 180`.

## Next `v2.5.0` Investigation Candidates
- **Per-step GPU compute (`53.77 ms/step` vs `34.45 ms/step` wait):** For the first time in NemoChonk's history, decode is now **GPU-compute-dominated** (`61%` GPU compute vs `39%` host/CPU-TAIL wait). Further decode wins will come from `moe_gemm_q_relu2_fp8` / `moe_gemm_q` RDNA 4 WMMA scheduling and `mtp.draft_head` (`24,576 × 5,632`) BF16 logits GEMM (`259 us/call`), rather than host wait alone.
- **Cross-request `draft-suffix` SAM isolation:** Investigating per-conversation SAM scoping or deterministic `M`-bucketed verify rounding could keep `Suite 3` `bit_identical=True` even after heavy prior session traffic without sacrificing the `92.1–102.7 tok/s` suffix-assisted decode win.
