# NemoChonk-Flash-422B `v2.2.0` Implementation Plan (Derived from Ling32 `v3.5.0` Audit)

> **Status:** **PLAN ONLY — DO NOT IMPLEMENT** until the running Ling32 `v3.5.0` session (`feat/v3.5.0-pass10-opt`, currently at `c118766b`) completes GPU Window 1 & Window 2 testing and its measured outcomes are folded back into this plan.
> **Baseline:** `nemochonk-flash-422b-r9700-radiance` `v2.1.0` (`a330ebf9` / `main @ e7455a1a`), live on `:8000` (`hermes-gateway.service` on `:9120`).
> **Constraint:** No engine code edits and no service restarts while Ling32 `v3.5.0` runs.

---

## 1. Cross-Engine Audit Summary (Ling32 `v3.5.0` vs NemoChonk `v2.1.0`)

Audited Ling32 `feat/v3.5.0-pass10-opt` commits `7c172df0`, `83b0ef93`, `d139a59d`, `afb600c2`, and `c118766b` against NemoChonk `v2.1.0`.

### Already Implemented in NemoChonk `v2.1.0` (Skip)

| Item | NemoChonk Evidence |
|---|---|
| `RADIANCE_ARENA_HOLD_MS=50` | `core/engine.cpp:3674` (baked into `Dockerfile` `ENV`) |
| `4K` dense & shared-expert chunking | `Dockerfile:375-376` (`RADIANCE_ML5_DENSE_PASS_ROWS=4096`, `RADIANCE_ML5_SHEXP_PASS_ROWS=4096`) |
| Lazy host-domain scratch | `1ac516a0` already present |
| `RADIANCE_CPU_TAIL_GPU_SHARE=1` | Enabled & verified in `v2.1.0` (`CPU_TAIL_CHECK=1` rel L2 `2.647e-04 / 2.063e-04`) |
| Adaptive draft-depth cycle cap `30 → 250 ms` | `core/engine_draft.cpp` |
| `kCtMaxPools=16` | `core/runtime/cputail.h` |
| `DigitVocabTable` fix (`self.digits.as_ref()`) | `crates/rad-sched/src/suffix.rs:554` |
| Heat placement (`min_gain=2.5f`, `layer_floor_frac=0.50f`) | `core/place/heat.h:54,60` |
| `regex.rs` dead-state memo, `ngram.rs` `may_repeat`, `gbnf.rs` `GRE_CHAR_NOT` | Ported in `v2.x` |
| Upstream PRs `#1751`, `#1752`, `#1758`, `#1761` | All 4 ported & credited in `v2.1.0` |
| Hermes `9D` decisiveness (`low_b2048_pp0` + Patch `0009`) | Live (`reasoning_effort=low`, `thinking_token_budget=2048`, `presence_penalty=0.0`, prior-turn reasoning strip) |

### Not Applicable to NemoChonk (Skip)

- `bailing_hybrid`, `LingKda`, `LingMla`, and KDA `H=32/64` selftest coverage (Mistral Large 5 architecture uses SDSA/GDP + MLA-style latent FFN, not KDA).
- `draft-coupling` gap (`mistrallarge5` already supports `draft-coupling: on`).

---

## 2. Prioritized `v2.2.0` Implementation Tracks

### P0 — Prefix Cache Durability & Graceful Shutdown Safety

**Current Bugs:**
- `core/mem/prefix_file.cpp:428` unconditionally calls `std::remove(path.c_str())` on load — before validation or shutdown completion. A crash or `SIGKILL` destroys the entire warm prefix cache.
- `core/mem/prefix_file.cpp:240` (`write_save`) has no guard against overwriting a valid non-empty cache file with `0` entries.
- `/home/ydj/.config/systemd/user/nemochonk-radiance.service:8,60` sets `TimeoutStopSec=60` and `ExecStop=/usr/bin/docker stop -t 45 nemochonk-radiance`. An `8–9 GiB` prefix cache flush under load risks `SIGKILL` (`status=137`).

**Changes:**
1. Remove the unconditional `std::remove(path.c_str())` on load in `core/mem/prefix_file.cpp:428`.
2. Add atomic `.bak` rotation on save + empty-save guard (`snap` with `0` entries must never clobber a non-empty file) + `.bak` fallback on corrupt primary load.
3. Raise systemd shutdown budget in `nemochonk-radiance.service`: `docker stop -t 120` and `TimeoutStopSec=150`.
4. **Ling32 lesson (`d139a59d`):** Update `tests/mem_test.cpp` in the **same commit** to assert retained primary file and `.bak` fallback behavior.

**Verification:** Unit tests in `mem_test`, plus forced clean restart confirming warm `8.4K` TTFT stays `~0.3s` (no cache wipe).

---

### P1 — Free VRAM Reclamation (`+1.25+ GiB/card` at `32K`) + `K=4 s85` Re-eval

**Targets (without sacrificing `262K` context or `32K/16K` batch):**
1. **`m.final_hidden` (`~352 MiB/card`):** `arch/mistrallarge5/mistrallarge5.cpp:808` allocates `[32768, 5632]` BF16 with `RAD_BUF_PERSIST`. Verified used only within a single step (`mistrallarge5.cpp:1411,1417,1577,1581` and `arch/mistrallarge5/rad_block_ml5_mtp.h:542`). Dropping `RAD_BUF_PERSIST` makes it shrinkable for decode loans.
2. **Final `whole=1` AR pool `cArRmsNorm` (`-898.7 MiB/card`):** `libr4d/r4d_rows.cpp:5977` currently binds `r4d_rad_ar_ln_init` instead of windowed `r4d_rad_ar_ln_win_init` (compare neighbors at lines `5971`, `5983`, `5989`). Switching to windowed init shrinks `already held 1.89 GiB → ~1.01 GiB`.
3. **Remaining `32K` activation audit:** Inspect `rad_block_gdp.h` and `rad_block_sdsa.h` for any unchunked `32K` persistent/arena buffers.
4. **Re-evaluate `K=4 s85` MTP depth:** Once extra expert slots land in VRAM, re-run A/B on `K=4 s85` (previously spiked to `64.2 tok/s` when drafting 4 in `10B-warm`).

**Verification:** Startup VRAM ledger diff (`already held`, `experts`, `slots/card`), `CPU_TAIL_CHECK=1`, `10B-warm` + `8`-turn agentic A/B.

---

### P2 — Heterogeneous `1.1K–4.4K` Warm Hermes Tail Prefill Split

**Evidence from `nemochonk-expert-profile.json` (`12,960` entries / `93` layers, `top_k=10` across `36` trunk routed layers):**
Scaled to `T=2048` (`20,480` slots/layer):
- Coldest `256` experts (`~49.8 GiB/rank` PCIe traffic) average only **`1.44` rows (prefill)** / **`2.60` rows (decode)**.
- **`51.2%`** of cold experts receive **`<= 8` rows**.
- **`60.8%`** of cold experts receive **`<= 16` rows**.

Currently, warm Hermes turns (`1.1K–4.4K` uncached) fall above `kCtMaxRows=256` (`core/runtime/cputail.h:55`) and run un-staged PCIe zero-copy. Splitting low-row-count experts to DDR4 `CPU-TAIL` in parallel with GPU zero-copy for heavy experts directly attacks warm agentic TTFT (`5.63s` median in `v2.1.0`).

**Changes:**
1. Raise `kCtMaxRows` (`256 → 2048`) and add `kCtMaxPostSlots=16384` + `prefill_max_exp_rows` split threshold in `core/runtime/cputail.{h,hip,cpp}` and `core/runtime/cputail_state.h`.
2. **NemoChonk-specific pitfalls (MUST verify before coding):**
   - `kCtMaxEmbd=5632` vs Ling32 `4096` (`+37.5%` wider hidden dim).
   - `kCtMaxSlots` currently `2560` (`256 * 10`); naive `2048 * 10 = 20,480` explodes `x.plane` (`[kCtMaxSlots][5632]` BF16 = `220 MiB` pinned/rank) and `gbuf` (`[kCtMaxSlots][2][7168]` f32 = `1.09 GiB`/rank!). Keep `x.plane` / `gbuf` sized to **`kCtMaxPostSlots`** (or dynamically compacted CPU-side slot list), NOT raw `T * top_k`.
   - `ct_post_k` / `ct_merge_k` LDS footprint must stay **`<= 64 KiB`** on `gfx1201`.

**Verification:** `CPU_TAIL_CHECK=1` at `T=1024/2048`, `1.1K` / `2K` / `4K` prefill sweep, `8`-turn agentic warm TTFT delta, and peak RSS/pinned-RAM check.

---

### P3 — Rank-1 NUMA-0 Leak Fix, MXFP4 Phase C L1-Tile Packing & `aql.cpp` `mmap_lock` Convoy Fix

1. **Rank-1 NUMA-0 allocation leak (`core/runtime/cputail.cpp:2113-2156`):**
   - `x->box`, `x->done`, `x->plane`, `x->maps`, `x->hst` (`rad_dev_alloc(..., RAD_MEM_HOST_PINNED)`) and `CtAlignedBuf` scratch (`a_q`, `a_bias`, `a_sc`, `gbuf`, `mx_a_even`, `mx_a_odd`, `mx_a16_even`, `mx_a16_odd`, `mx_a16_sc`) allocate on calling-thread NUMA 0 for Rank 1, causing cross-socket UPI traffic on every layer.
   - Fix: set `rad_dev_set_pinned_numa_override(rank_node)` around Rank-1 pinned allocations and first-touch `CtAlignedBuf` buffers from Node 1.
2. **MXFP4 Phase C strided writes (`core/runtime/cputail.cpp:1767-1824`):**
   - Phase C writes `x.plane[row + 0..3]` directly to pinned RAM with `11.26 KiB` (`5632 * 2 B`) stride per row `r`.
   - Fix: stage into L1-resident `alignas(64) uint16_t pack[kNrTile][kDnChunk]` then issue contiguous `memcpy` into `x.plane`.
   - Also audit `rcnt >= 9` weight re-unpacking inside `dot_mx_i16_nw_avx512bw` (`cputail.cpp:616`).
3. **`prefault()` `mmap_lock` convoy fix (Ling32 lesson `c118766b`):**
   - `core/device/aql.cpp:5768-5792` mirrors the pre-fix Ling32 pattern: spawns up to `44` threads without a start barrier and invokes unchunked `MADV_POPULATE_WRITE`.
   - `pthread_create` acquires `down_write(&mm->mmap_lock)` and convoys behind `MADV_POPULATE_WRITE`'s read lock during THP direct compaction.
   - Fix (port `c118766b`): cap `max_t = min(16, max(4, hw / online_numa_nodes() / 2))`, add `std::atomic<bool> go{false}` launch barrier before workers call `madvise`, and chunk `MADV_POPULATE_WRITE` at `64 MiB`.

**Verification:** `numastat -p` showing Rank-1 scratch/mailboxes on Node 1, `cputail` us/layer micro-bench (decode & `T=2048`), container startup time (`mmap_lock` convoy eliminated), `CPU_TAIL_CHECK=1`.

---

### P4 — `r4d_gemm_8a8_prefill.h` `RB=0` VGPR Spill Fix & Env-Tunable `ThinkFreezeParams`

1. **`r4d_gemm_8a8_prefill.h` VGPR spill fix (Ling32 lesson `afb600c2`):**
   - Lines `164-165` execute unconditional `__builtin_amdgcn_readfirstlane(bm/bn)`.
   - Line `238` sets `constexpr bool kBiasAcc = (RB != 0) || (SB == kBlock) || (SB == 256u);`.
   - Guard `bm`/`bn` `readfirstlane` with `if constexpr (!ROWM)` and refine `kBiasAcc` to `(RB != 0) || ROWF || (!ROWM && SB == 256u)` (verify exact `ROWM`/`ROWF` symbols and ELF spill diff before keeping).
2. **Env-tunable `ThinkFreezeParams`:**
   - `crates/rad-sample/src/sampler.rs:120-225` hardcodes `ThinkFreezeParams::default()`.
   - Expose env overrides for freeze thresholds in `crates/rad-sample/src/sampler.rs` + `core/sample/sampler.cpp` so anti-loop tuning requires no rebuild.
3. **GBNF parity caution (Ling32 lesson `d139a59d`):**
   - `crates/rad-sample/src/gbnf.rs:179,1869,3442` defines/calls `match_partial_char`. Do **not** alter GBNF matching without checking oracle parity tests first.

**Verification:** Hot-kernel ELF spill check (`0` spills), `cargo test --offline --workspace --release`, `r4d_selftest` (`666/666+`), `232/232+` CTests, `audit_cpu_isa.py --mode portable`.

---

## 3. Lessons Logged from Ling32 `v3.5.0` (Update After Window 1/2 Finish)

| Commit | Lesson | Applied to NemoChonk Plan |
|---|---|---|
| `83b0ef93` | Local-class member templates fail on HIP/clang; hoist `KdaLocalPool`-style helpers to file scope | Noted for any `r4d_selftest` additions |
| `d139a59d` | Retaining pcache + `.bak` fallback breaks old `mem_test` expectations; `match_partial_char` must match oracle | P0 includes `tests/mem_test.cpp`; P4 adds GBNF parity guard |
| `afb600c2` | Unconditional `readfirstlane(bm/bn)` + overbroad `kBiasAcc` spills VGPRs on `RB=0` prefill GEMMs | Added to P4 with ELF spill diff gate |
| `c118766b` | `pthread_create` convoys behind `MADV_POPULATE_WRITE` on `mm->mmap_lock` during THP compaction; gate threads + chunk `64 MiB` | Added to P3 (`core/device/aql.cpp:5768-5792`) |
| *Pending* | Ling32 Window 1 & 2 GPU benchmark outcomes (measured throughput, VRAM reclaim, tail-prefill split gain/loss, `K` sweep, `ThinkFreezeParams`) | **Gate: re-audit before executing P0–P4** |

---

## 4. Execution Gate

Before creating a `v2.2.0` feature branch or stopping `:8000`:
1. Confirm Ling32 `v3.5.0` GPU Window 1 & 2 results and retrospective are complete.
2. Drop any item that regressed or failed to pay off on Ling32 (unless NemoChonk's `mistrallarge5` / `MXFP4` geometry clearly differs).
3. Fold any newly discovered Ling32 bugfixes into Sections 2–3.
4. Execute P0 → P1 → P2 → P3 → P4 with standard single-GPU-window discipline, full `CTest` / `cargo test` / `r4d_selftest` / `CPU_TAIL_CHECK=1` / `audit_cpu_isa.py` gates, and stop Hermes/engine only when idle.
