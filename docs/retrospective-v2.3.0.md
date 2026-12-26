# NemoChonk-Flash-422B-r9700-Radiance v2.3.0 Retrospective

Date: `2026-12-26`

## What Worked (Big Wins)
1. **In-step GDP checkpointing (`ckpt_snap_ok = 1`, `ck_split` in `rad_block_gdp.h`):**
   - Eliminated the `4,096`-token no-snapshot dead zone after every `16,384` interval boundary AND eliminated 2-step warm prefill splits.
   - `19.6K` warm TTFT fell **`4.40s → 0.10s` (`44.0×`)**; `33.9K` fell **`1.37s → 0.13s` (`10.5×`)**; `67.7K` fell **`3.69s → 0.13s` (`28.4×`)**; `50,834→50,881` cold→warm fell **`28.46s → 0.715s` (`40×`)**.
   - Agentic 8-turn wall dropped **`97.06s → 81.30s` (`-16.2%`, `3.67×` vs stock)** with **`96.6%` warm cache hit**.
   - Critical detail caught before coding: Piece `p = 0` passes `ck` rows (not `T`) so `gdp_chunk` keeps split `prep+scan` scratch, while Piece `p = 1` passes `T` rows because `ckpt_cu[1] = ck` indexes `[ck, T)`.
2. **`4096`-row CPU-TAIL window (`kCtMaxRows=4096, kCtMaxSlots=4096, kCtMaxPostSlots=40960`) + `PM=24`:**
   - Eliminated the `2049..4096` dead zone (`28.4%` of live Hermes `v2.2.0` wall time).
   - `P1K8` **`+90.6%`** (`592 → 1,128.4`), `P2K8` **`3.41×`** (`426 → 1,451.2`), `P3K2` **`3.66×`** (`~426 → 1,558.8`), `P4K0` **`4.19×`** (`~426 → 1,786.1`), `P19.6K` cold **`+35.5%`** (`1,349.7 → 1,829.2`).
   - `ct_post_k` static LDS stayed compact at **`21,780 B` (`<= 64 KiB`)** with `0` spills.
3. **Skylake-SP AVX-512BW wide-R & vectorized MXFP4 micro-kernels (`cputail.cpp`):**
   - Replaced scalar E4M3FN LUT, scalar `std::tanh`, and scalar `std::frexp` quant loops with bit-level AVX-512BW (`65,274/65,280` bit-exact BF16 `max_ulp=1`, `254/254` finite E4M3FN + `100,000` quant floats bit-exact, `0` ZMM inner-loop spills).
   - Added `dot_mx_i16_r8_2w_avx512bw` and `dot_mx_i16_r16_1w_avx512bw`: **`+121.8 tok/s` (`+12.1%`) on `1.8K`**, **`+56.0 tok/s` (`+3.7%`) on `3.2K`**, **`+3.66 tok/s` avg decode** vs `WIDE_R=0`.
   - `CPU-TAIL` dropped **`628.9 → 572.4 / 567.6 us/L` (`63.3 GB/s`, `-9.0%`)** across `444K` real layers, slashing Rank 0 vs Rank 1 skew from `9–56 us` down to **`4.8 us`**, lifting `c=1` warm decode to **`58.03 med / 62.20 peak tok/s` (`4.94×` vs stock)** and `114.5K` warm to **`45.68 tok/s` (`5.60×`)**.

## Mistakes Caught & Assumptions Corrected
1. **Assumed `RADIANCE_THINK_HESITATION_MAX_NGRAM_REPEAT=3` (`H1` from Ling32 `v3.5.0`) would help NemoChonk:** It regressed `sigma_yara_ps` to empty content (`3/4` cyber), broke `bit_identical` (`False`), and lengthened `logic_knights`/`code_race` reasoning. Shipped the `min_tokens=384` safety floor in `sampler.rs` as an opt-in guard, kept `H0` (`hes=0, soft_close=0.70, pen_skip_think=0`) default.
2. **Assumed `PF_MODE=1` (intra-row T0) or `PF_MODE=2` (wr+8 T1) would beat `wr+8 T0` (`PF_MODE=0`):** Both regressed short decode (`58.32` / `61.08` vs `66.96 tok/s`). Kept `PF_MODE=0`.
3. **Host `CTest` `RAD_TEST_CPU_BUDGET` contention:** Running `-j 20` CTest alongside `r4d_selftest` tripped 12 CPU-budget timers (`0` functional failures). Rerunning with `-J 16 -B 3` passed `232/232` cleanly.
4. **HuggingFace IPv6 upload hang (from `v2.2.0`):** Host has a broken IPv6 route to `huggingface.co`; monkeypatching `socket.getaddrinfo` to filter `AF_INET` resolves it in `< 2s`.
5. **Minor test typo (`l.bl.mix == 'M'` instead of `l.bl.mixer == 'M'`):** Fixed in `39995531` before final build.

## Optional Host Sysfs Tuning Notes (Requires `sudo`)
Current host readings observed on `2026-12-26`:
- `/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor`: **`powersave`** (recommend `performance` during inference to reduce CPU-TAIL frequency ramp latency)
- `/sys/module/amdgpu/parameters/cwsr_enable`: **`1`** (enabled)
- `/proc/sys/vm/swappiness`: **`10`**
- `/sys/class/drm/card{1,2}/device/power/control`: **`auto`** (note: engine warns `od-runtime-suspend` with `-70 mV` offset; consider `echo on` to prevent OD re-upload failures on resume)

```bash
# Optional one-shot host tuning (reverts on reboot):
echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
echo on | sudo tee /sys/bus/pci/devices/0000:1a:00.0/power/control /sys/bus/pci/devices/0000:3d:00.0/power/control
```

## Next `v2.4.0` Targets
- Pure `3.2K` prefill `profile-ops` shows `ar_wres_write_read_had_quant_i8g` at **`4,622.86 ms` (`49.8%`)** — cross-rank AR stall waiting behind imbalanced `CPU-TAIL` / MoE rows. Balancing tail-expert assignment across TP ranks (or overlapping AR with routed tail) is the single highest-leverage `v2.4.0` prefill win.
- Remove unused helper warning `quant_blk32_to_i16_avx512bw` in `core/runtime/cputail.cpp`.
