# NemoChonk-Flash-422B `v2.2.0` Implementation Plan (Derived from Ling32 `v3.5.0` Audit + Live `v2.1.0` Monitoring)

> **Status:** **SHIPPED (`v2.2.0`)** — Implemented, verified, benchmarked, and released on `feat/v2.2.0-pass1` (merged to `main` as `v2.2.0`). See [`docs/benchmarks-v2.2.0.md`](benchmarks-v2.2.0.md) and [`docs/retrospective-v2.2.0.md`](retrospective-v2.2.0.md) for measured outcomes and Pass 1 → Pass 2 lessons.
> **Baseline:** `nemochonk-flash-422b-r9700-radiance` `v2.1.0` (`a330ebf9` / `main @ 50027748`).
> **Shipped Outcome Highlights:** `c=1` `54.81 / 56.40 tok/s` (`+12.9%` / `4.66×` vs stock), `c=2` `68.05 tok/s` (`+11.2%` / `5.30×`), `114.5K` warm `44.34 tok/s` (`+12.4%` / `5.43×`), cold prefill `1.1K` `656.6 tok/s` (`2.95×`) / `33.9K` `1,849.4` (`+14.7%`) / `130.1K` `1,883.5` (`0.16s` warm `433.9×`), 8-turn agentic wall `97.06s` (`-21.4%` / `3.08×` vs stock, warm TTFT `2.78s` `2.03×` vs `v2.1.0`), durable `.bak` prefix cache (`13.66s → 3.71s`, `.bak` `3.73s`, `51s` startup), live Pixtral vision cache (`4.17s → 1.67s` `2.50×`, `0` swscaler warnings), permanent experts `3.69 → 4.98 GiB/card` (`decode_pool 21.73 GiB`), `CPU-TAIL` `628.9 / 638.2 us/L` (`0` timeouts across `366K` layers). Next `v2.3.0` target: raise `kCtMaxRows 2048 → 4096` to double `2K–4K` prefill (`p2k5=2,846t`).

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

## 2. Live Engine Monitoring & Parameter Validation Audit (`v2.1.0`, 2.5h Hermes Production Traffic)

Captured `2026-12-25 19:37Z–22:07` from live `nemochonk-radiance` (`:8000` logs + `/metrics`), `sysfs`, and Hermes `audit.db` / `state.db` / `session_metrics.db`.

### Telemetry Snapshot (`189` Completed Hermes Turns)

- **Volume & reliability:** `189` completed requests (`100%` `tool_calls`, `0` `stop`, `0` `length`, `0` 4xx/5xx, `0` preemptions, `191/191` solo / `0` concurrent overlap, `0` merge timeouts across `1,521,536` `CPU-TAIL` layers).
- **Wall-time split:** **`4,007.3s` total = `1,837.0s` prefill/TTFT (`45.8%`) + `2,170.3s` decode (`54.2%`)**.
- **Token throughput:** `22,051,548` prompt tokens (`20,461,056` cached = `92.79%` linear / `93.81%` GPU block hit, `1,590,492` uncached), `105,154` gen tokens (`46,063` reasoning = `43.8%`, `med=115` reason / `med=390` gen / `max=1,665` reason).
- **Decode speed:** **`48.60 tok/s` median** (`49.51` mean, `25.20–75.90` range; `decode_step_seconds_best = 38.75 ms`, `recent = 46.31 ms`; `39,766` decode steps, `2.640 tok/step`).
- **`CPU-TAIL`:** Rank 0 **`742.8 us/L @ 60.5 GB/s`** vs Rank 1 **`724.6 us/L @ 62.0 GB/s`** (`+18.2 us/L` Rank-0 lag).

### Uncached Prefill Bucket Breakdown (`sum_ttft = 1,837.0s`)

| Uncached Tokens | `n` | `sum_ttft` | `%` of TTFT | `%` of Wall | `med_ttft` | `med_pp` (`tok/s`) | `med_dec` (`tok/s`) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `0..256` | `7` | `13.2s` | `0.7%` | `0.3%` | `1.84s` | `69.1` | `28.5` |
| **`257..1024`** | `42` | **`201.0s`** | **`10.9%`** | **`5.0%`** | `5.21s` | **`132.7`** | `53.3` |
| **`1025..2048`** | `43` | **`285.7s`** | **`15.6%`** | **`7.1%`** | `6.35s` | **`191.8`** | `48.5` |
| **`2049..4096`** | `26` | **`190.6s`** | **`10.4%`** | **`4.8%`** | `6.96s` | **`433.2`** | `49.6` |
| `4097..8192` | `28` | **`281.1s`** | **`15.3%`** | **`7.0%`** | `8.37s` | `600.3` | `48.8` |
| `8193..16384` | `17` | `179.0s` | `9.7%` | `4.5%` | `9.60s` | `1,108.3` | `46.6` |
| `16385..32768` | `9` | `135.2s` | `7.4%` | `3.4%` | `16.29s` | `1,479.9` | `46.1` |
| **`32769+`** | `17` | **`551.3s`** | **`30.0%`** | **`13.8%`** | `28.72s` | `1,546.5` | `48.1` |

---

## 3. Prioritized `v2.2.0` Implementation Tracks

### P0 — Prefix Cache Durability, Eviction, Host Tier Sizing & Graceful Shutdown Safety

**Current Bugs & Live Eviction Leaks:**
- `core/mem/prefix_file.cpp:428` unconditionally calls `std::remove(path.c_str())` on load — before validation or shutdown completion. Live confirmation: `/models/pcache-nemochonk-v210.bin` was unlinked on startup (loaded only `10` entries / `1.39 MiB` / `0` snapshots) and does not exist on disk while serving.
- `core/mem/prefix_file.cpp:240` (`write_save`) has no guard against overwriting a valid non-empty cache file with `0` entries.
- `/home/ydj/.config/systemd/user/nemochonk-radiance.service:8,60` sets `TimeoutStopSec=60` and `ExecStop=/usr/bin/docker stop -t 45 nemochonk-radiance`. An `8–9 GiB` (or larger) prefix cache flush under load risks `SIGKILL` (`status=137`).
- Live `/metrics` eviction leaks:
  - `radiance:prefix_cache_ckpt_evictions_by_reason_total{reason="retention"} = 122` while `store_full = 0` (`geometric-backoff` in `core/mem/prefix.cpp:103-116` deleted snapshots unnecessarily!), causing `3` `no_snapshot` hit cuts = **`226,176` wasted prefill tokens (~`150s`)**; misses snapped back to exact `16,384` multiples (`65536`, `98304`, `114688`, `131072`).
  - `radiance:kv_dropped_tokens_total{from="host",why="pressure"} = 100,048` (`prefix-cache-mib: 8192` is too small with `484 GiB` free host RAM).

**Changes:**
1. Remove the unconditional `std::remove(path.c_str())` on load in `core/mem/prefix_file.cpp:428`.
2. Add atomic `.bak` rotation on save + empty-save guard (`snap` with `0` entries must never clobber a non-empty file) + `.bak` fallback on corrupt primary load.
3. Raise systemd shutdown budget in `nemochonk-radiance.service`: `docker stop -t 120` and `TimeoutStopSec=150`.
4. Planned `radiance.yaml` upgrades (`0 B` VRAM): `prefix-cache-mib: 32768` (`~3.78M` tokens), `checkpoint-policy: keep-all` (`core/config.cpp:1167-1170`, `core/mem/prefix.cpp:165`), `checkpoint-slots: 128` (`~8 GiB` pinned RAM). Note `checkpoint-interval` couples to `prefill-span` via `core/sched/geometry.cpp:37-40` (`prefill_shared_tok`); A/B `8192` vs `16384`.
5. Clean up `14.2 GiB` stale cache files: `pcache-nemochonk-v100.bin` (`9.0 GiB`) + `pcache-nemochonk-v200.bin` (`5.2 GiB`).
6. **Ling32 lesson (`d139a59d`):** Update `tests/mem_test.cpp` in the **same commit** to assert retained primary file and `.bak` fallback behavior.

**Verification:** Unit tests in `mem_test`, forced clean restart confirming warm `8.4K` TTFT stays `~0.3s` (no cache wipe), and live `/metrics` showing `0` `retention` evictions and `0` host `pressure` drops.

---

### P1 — Free VRAM Reclamation (`+1.25+ GiB/card` at `32K`) & KV Demotion Churn

**Live Confirmation:** `already held = 1.89 GiB`, `activation arena fixed = 396.64 MiB`, settled unused VRAM (`card 0: 735.14 MiB`, `card 1: 948.55 MiB` vs `538.52 MiB` target = `+196.6 / +410.0 MiB` unclaimed).

**Targets (without sacrificing `262K` context or `32K/16K` batch):**
1. **`m.final_hidden` (`~352 MiB/card`):** `arch/mistrallarge5/mistrallarge5.cpp:808` allocates `[32768, 5632]` BF16 with `RAD_BUF_PERSIST`. Verified used only within a single step (`mistrallarge5.cpp:1411,1417,1577,1581` and `arch/mistrallarge5/rad_block_ml5_mtp.h:542`). Dropping `RAD_BUF_PERSIST` makes it shrinkable for decode loans.
2. **Final `whole=1` AR pool `cArRmsNorm` (`-898.7 MiB/card`):** `libr4d/r4d_rows.cpp:5977` currently binds `r4d_rad_ar_ln_init` instead of windowed `r4d_rad_ar_ln_win_init` (compare neighbors at lines `5971`, `5983`, `5989`). Switching to windowed init shrinks `already held 1.89 GiB → ~1.01 GiB`.
3. **Rank-1 Pixtral staging audit (`core/sched/batch.cpp:595-605`):** `enc_pix_dev_[1]` / `enc_coord_dev_[1]` / `enc_cu_dev_[1]` (`18.64 MiB`) allocated on Rank 1 despite PR `#1643` lead-rank Pixtral execution (`mm_dev_` `352 MiB/rank` still needed on both ranks for trunk embedding injection).
4. **Remaining `32K` activation audit:** Inspect `rad_block_gdp.h` and `rad_block_sdsa.h` for any unchunked `32K` persistent/arena buffers.
5. **Idle KV demotion churn (`vram_to_host`):** Live `/metrics` shows `radiance:kv_dropped_tokens_total{from="vram_to_host",why="reserve"} = 22,143,152` — every finished turn immediately demotes `120K–168K` KV tokens to host RAM (`~1.3 GiB`) and re-copies them back on the next turn seconds later (`1.69–4.67s` TTFT on tiny `unc=110..295` turns). Investigate a short idle demote holdoff (e.g., `5–15s` when no new request needs slots) so rapid single-session Hermes tool turns keep hot KV in VRAM.

**Verification:** Startup VRAM ledger diff (`already held`, `experts`, `slots/card`), `CPU_TAIL_CHECK=1`, `10B-warm` + `8`-turn agentic A/B, and live `vram_to_host` / tiny-turn TTFT telemetry.

---

### P2 — Heterogeneous `257..4096` Warm Hermes Tail Prefill Split (#1 Prefill ROI)

**Live Production Proof:** `257..4096` is **`111/189` (`58.7%`) of all turns** and **`677.3s` (`36.9%` of TTFT, `16.9%` of total session wall!)**, crawling at `132.7–433.2 tok/s`.

**Evidence from `nemochonk-expert-profile.json` (`12,960` entries / `93` layers, `top_k=10` across `36` trunk routed layers):**
Scaled to `T=2048` (`20,480` slots/layer):
- Coldest `256` experts (`~49.8 GiB/rank` PCIe traffic) average only **`1.44` rows (prefill)** / **`2.60` rows (decode)**.
- **`51.2%`** of cold experts receive **`<= 8` rows**.
- **`60.8%`** of cold experts receive **`<= 16` rows**.

**Ling32 Validation:** `scratch/v35/w1/phase_a.log` already validated `chk_pm8` (`PREFILL_MAX_EXPERT_ROWS=8` at `T=1769`): `rel_l2 = 3.218e-04 / 3.272e-04`, `64.7 / 65.1 GB/s`, `0` timeouts.

Currently, warm Hermes turns (`257..4096` uncached) fall above `kCtMaxRows=256` (`core/runtime/cputail.h:55`) and run un-staged PCIe zero-copy. Splitting low-row-count experts to DDR4 `CPU-TAIL` in parallel with GPU zero-copy for heavy experts directly attacks warm agentic TTFT.

**Changes:**
1. Raise `kCtMaxRows` (`256 → 2048`) and add `kCtMaxPostSlots=16384` + `prefill_max_exp_rows` split threshold in `core/runtime/cputail.{h,hip,cpp}` and `core/runtime/cputail_state.h`.
2. **Investigate `unc=6947..8649` anomalies:** Live logs show `15.44–16.22s` TTFT (`~430–530 tok/s`, double the `~8s` staging floor) — inspect whether 2-chunk splits or interleaved vision passes cause the doubling.
3. **NemoChonk-specific pitfalls (MUST verify before coding):**
   - `kCtMaxEmbd=5632` vs Ling32 `4096` (`+37.5%` wider hidden dim).
   - `kCtMaxSlots` currently `2560` (`256 * 10`); naive `2048 * 10 = 20,480` explodes `x.plane` (`[kCtMaxSlots][5632]` BF16 = `220 MiB` pinned/rank) and `gbuf` (`[kCtMaxSlots][2][7168]` f32 = `1.09 GiB`/rank!). Keep `x.plane` / `gbuf` sized to **`kCtMaxPostSlots`** (or dynamically compacted CPU-side slot list), NOT raw `T * top_k`.
   - `ct_post_k` / `ct_merge_k` LDS footprint must stay **`<= 64 KiB`** on `gfx1201`.

**Verification:** `CPU_TAIL_CHECK=1` at `T=1024/2048`, `257..4096` / `6.9K–8.6K` prefill sweep, `8`-turn agentic warm TTFT delta, and peak RSS/pinned-RAM check.

---

### P3 — NUMA Topology, Rank-0 Lag, Rank-1 Leak Fix, MXFP4 Phase C Packing & `aql.cpp` `mmap_lock` Convoy Fix

**Live Sysfs Proof:** **BOTH R9700 cards physically attach to NUMA 0** (`0000:1a:00.0 numa_node=0`, `0000:3d:00.0 numa_node=0`). Dual-NUMA `CPU-TAIL` splits `12` DDR4 channels across both sockets (`60.5 + 62.0 = 122.5 GB/s` decode), while **Rank 0 lags by `+18.2 us/L`** (`742.8` vs `724.6 us/L` over `1.52M` layers) due to Node-0 contention (OS + Hermes + Docker + Rank 0's `8` extents + Rank 1's NUMA-0 leaked pinned mailboxes/scratch).

1. **Rank-1 NUMA-0 allocation leak (`core/runtime/cputail.cpp:2113-2156`):**
   - `x->box`, `x->done`, `x->plane`, `x->maps`, `x->hst` (`rad_dev_alloc(..., RAD_MEM_HOST_PINNED)`) and `CtAlignedBuf` scratch (`a_q`, `a_bias`, `a_sc`, `gbuf`, `mx_a_even`, `mx_a_odd`, `mx_a16_even`, `mx_a16_odd`, `mx_a16_sc`) allocate on calling-thread NUMA 0 for Rank 1, causing cross-socket UPI traffic and Node-0 contention on every layer.
   - Fix: set `rad_dev_set_pinned_numa_override(rank_node)` around Rank-1 pinned allocations and first-touch `CtAlignedBuf` buffers from Node 1.
2. **Thread headroom & CPU governor A/B:** A/B `RADIANCE_CPU_TAIL_THREADS=22` vs `23` (headroom for Node-0 OS/Hermes/AQL threads) and CPU governor `performance` vs `powersave`.
3. **MXFP4 Phase C strided writes (`core/runtime/cputail.cpp:1767-1824`):**
   - Phase C writes `x.plane[row + 0..3]` directly to pinned RAM with `11.26 KiB` (`5632 * 2 B`) stride per row `r`.
   - Fix: stage into L1-resident `alignas(64) uint16_t pack[kNrTile][kDnChunk]` then issue contiguous `memcpy` into `x.plane`.
   - Also audit `rcnt >= 9` weight re-unpacking inside `dot_mx_i16_nw_avx512bw` (`cputail.cpp:616`).
4. **`prefault()` `mmap_lock` convoy fix (Ling32 lesson `c118766b`, validated by `pc_c3` 360s timeout):**
   - `core/device/aql.cpp:5768-5792` mirrors the pre-fix Ling32 pattern: spawns up to `44` threads without a start barrier and invokes unchunked `MADV_POPULATE_WRITE`.
   - `pthread_create` acquires `down_write(&mm->mmap_lock)` and convoys behind `MADV_POPULATE_WRITE`'s read lock during THP direct compaction.
   - Fix (port `c118766b`): cap `max_t = min(16, max(4, hw / online_numa_nodes() / 2))`, add `std::atomic<bool> go{false}` launch barrier before workers call `madvise`, and chunk `MADV_POPULATE_WRITE` at `64 MiB`.

**Verification:** `numastat -p` showing Rank-1 scratch/mailboxes on Node 1, Rank-0 vs Rank-1 `cputail` us/layer delta closed, container startup time (`mmap_lock` convoy eliminated), `CPU_TAIL_CHECK=1`.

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

### P5 — Speculative Decoding Weak Spots (Live Telemetry)

1. **`K=4` ceiling proof:** Live conditional acceptance at **`position=2` is `77.43%` (`14,598 / 18,853`)** — higher than `pos=0` (`73.48%`) and `pos=1` (`73.36%`)! `68.6%` of `36,864` adaptive steps hit the `K=3` ceiling (`55.10 ms`, `2.086` accepted → `56.01 tok/s`) vs `depth=2` (`31.4%`, `48.40 ms`, `0.595` accepted → `32.95 tok/s`). Re-evaluate `K=4` (`stop=0.80..0.85`) after P1 VRAM recovery.
2. **Unreachable `depth=1` (`core/sched/draft_depth.h:8-10`):** With `min=1, lag=1`, round `2` evaluates `conf(2 - 1 - 1) = conf(0) = 1.0 >= stop`, making `depth=1` mathematically unreachable (`0.000` share across `36,864` steps). Test `draft-depth-lag: 0` or document effective floor `2`.
3. **`--draft-hybrid` `unahead` stall (`core/sched/scheduler.cpp:4139-4160`):** `radiance:draft_hybrid_unahead_total = 6,577` (`16.5%` of all `39,766` decode steps!) disabled async step-ahead (`engine_steps_ahead_total = 29,570/39,766`, `909` blocked host waits). A/B `--draft-hybrid off` vs `on`.
4. **Dead suffix env vars:** `RADIANCE_SUFFIX_GATE_V2=1` and `RADIANCE_SAM_PROGRESSION=1` are no-ops (`suffix_steps_total = 0`) while `draft-suffix: "off"`. A/B `draft-suffix: on` (with `SUFFIX_GATE_V2=1` + `SAM_PROGRESSION=1`) vs `off`, or remove dead env flags.
5. **Post-vision short tool-call decode cliff (`25.2–29.7 tok/s`):** All `6` slowest solo turns (`25.2–29.7 tok/s`, vs `59.1 tok/s` median on other `r=0` turns) had `unc=110..295`, `g=52..61`, `r=0`, right after `vision_analyze` turns. Profile whether `vram_to_host` KV restore + `mover` refill lag or GBNF `[TOOL_CALLS]` / `draft_hybrid` causes the `~2×` slowdown on short post-vision tool turns.

**Verification:** `K=4` / `lag=0` / `--draft-hybrid off` / `draft-suffix on` A/B matrix + targeted trace of post-vision `unc=110..295, r=0` tool turns.

---

### P6 — Vision Pipeline Weak Spots

1. **Generalize `vision_cache_` beyond DS41 (`core/engine_mm.cpp:111-112`, `core/vision_cache.h:35-44`):** Currently hardcoded to `patch_dim == 592 && merge == 9` (`ds41vision`), excluding Pixtral (`enc_merge = 4`, `arch/mistrallarge5/rad_block_vision.h:337-345`). Generalize embedding cache to Pixtral AND cache CPU image decoding by raw content hash so historical conversation images aren't re-decoded via `libav`/`swscaler` (`4–5×` `~30 ms` = `130–200 ms` wasted per turn even on `99.8%` prefix hits!).
2. **Fix `[swscaler]` stderr spam (`core/mm/media.cpp:301-311`):** Map deprecated `AV_PIX_FMT_YUVJ420P/422P/444P/440P → YUV420P/422P/444P/440P` before `sws_getCachedContext` (preserving `src_full = 1` in `sws_setColorspaceDetails`).

**Verification:** Multi-turn vision benchmark showing `0` repeated `swscaler` decodes on cached image turns and clean stderr.

---

### P7 — Host Kernel, Engine Config & Hermes Agent Parameter Validation

1. **Host/kernel mismatches caught by live telemetry:**
   - `amdgpu.cwsr_enable = 1` on kernel `7.0.0-56-generic` (`/proc/cmdline` lacks `amdgpu.cwsr_enable=0`, contradicting current docs/hints). Validate `cwsr_enable=0` vs `1` on kernel `7.0` and align docs.
   - `od-runtime-suspend` on both cards (`0000:{1a,3d}:00.0/power/control = auto` with `-70 mV` UV): add udev rule setting `power/control = on` so idle resume never silently drops `-70 mV`.
   - `2.82 GiB` swap in use (`vm.swappiness = 10`, flagged by Radiance `I FINDINGS`): tune `vm.swappiness=1` or disable swap during serving.
   - CPU governor `powersave` (`intel_pstate`, `epp=performance`): benchmark `performance` governor for `CPU-TAIL` burst latency.
2. **Engine config & logging fixes:**
   - `core/gen_config.cpp:75`: `min_p %.2f` prints `0.00` for `min-p: 0.005` (cosmetic bug; fix to `%.3f` and update `gen_config_test.cpp`).
   - `radiance.yaml` `reasoning-effort-map`: maps `auto: high`, `medium: high`; review whether `auto` should map to `low`.
3. **Hermes Agent config drift & compaction feedback loop (`30%` of TTFT = `551.3s` wasted!):**
   - `/home/ydj/.hermes/config.yaml:483,504,507` drifted from `/home/ydj/.hermes/profiles/heavy-nemochonk.yaml`: live `config.yaml` still sets `delegation.reasoning_effort: high`, `heavy.reasoning_effort: high`, and stale `Radiance v1.1.0` stats in `heavy.description`. Sync to `low` + `v2.1.0`.
   - Live `audit.db` + `state.db` proof: **`10` compactions fired in `2.5h`** (`~every 12 min` at `compression.threshold: 0.72`), wiping KV cache past token `31,232` (`7×` `31K–46K` misses + `4×` cold `63K` misses = **`551.3s` / `30.0%` of TTFT**). Compactions evict earlier skill/file loads, causing **`skill_view("crackpipe")` `30×`**, `systematic-debugging` `12×`, `test-driven-development` `9×`, and `99.7 KB` `read_file` `3×` (`file_read_max_chars: 100000`, `session_search` `132–151 KB`), which immediately re-fills context and triggers the next compaction. Validate raising `compression.threshold: 0.72 → 0.85`, trimming `file_read_max_chars`/`session_search` caps, and preserving loaded skills across compaction.

**Verification:** Confirm `config.yaml` synced with `heavy-nemochonk.yaml`, `min_p 0.005` logged verbatim, `power/control=on` + swap `0` + `cwsr_enable` aligned, and compaction frequency dropped in follow-up Hermes session.

---

## 4. Lessons Logged from Ling32 `v3.5.0` (Update After Window 1/2 Finish)

| Commit / Log | Lesson | Applied to NemoChonk Plan |
|---|---|---|
| `83b0ef93` | Local-class member templates fail on HIP/clang; hoist `KdaLocalPool`-style helpers to file scope | Noted for any `r4d_selftest` additions |
| `d139a59d` | Retaining pcache + `.bak` fallback breaks old `mem_test` expectations; `match_partial_char` must match oracle | P0 includes `tests/mem_test.cpp`; P4 adds GBNF parity guard |
| `afb600c2` | Unconditional `readfirstlane(bm/bn)` + overbroad `kBiasAcc` spills VGPRs on `RB=0` prefill GEMMs | Added to P4 with ELF spill diff gate |
| `c118766b` | `pthread_create` convoys behind `MADV_POPULATE_WRITE` on `mm->mmap_lock` during THP compaction; gate threads + chunk `64 MiB` | Added to P3 (`core/device/aql.cpp:5768-5792`) |
| `w1/phase_a.log` (`chk_pm8`) | `PREFILL_MAX_EXPERT_ROWS=8` at `T=1769` verified clean: `rel_l2 = 3.218e-04 / 3.272e-04`, `64.7 / 65.1 GB/s`, `0` timeouts | Validates P2 tail-prefill split |
| `w1/phase_a.log` (`pc_c3`) | `pc_c3` hit `360s` startup timeout (`pc_c3_fail.log`) before `c118766b` | Direct proof `c118766b` is critical in P3 |
| `w1/master_r2.log` | Currently paused by `gpu_window_guard.sh` because Hermes is active | Wait for Ling32 Window 1/2 completion before coding |
| *Pending* | Ling32 Window 1 & 2 GPU benchmark outcomes (measured throughput, VRAM reclaim, tail-prefill split gain/loss, `K` sweep, `ThinkFreezeParams`) | **Gate: re-audit before executing P0–P7** |

---

## 5. Execution Gate

Before creating a `v2.2.0` feature branch or stopping `:8000`:
1. Confirm Ling32 `v3.5.0` GPU Window 1 & 2 results and retrospective are complete.
2. Drop any item that regressed or failed to pay off on Ling32 (unless NemoChonk's `mistrallarge5` / `MXFP4` geometry clearly differs).
3. Fold any newly discovered Ling32 bugfixes into Sections 3–4.
4. Execute P0 → P1 → P2 → P3 → P4 → P5 → P6 → P7 with standard single-GPU-window discipline, full `CTest` / `cargo test` / `r4d_selftest` / `CPU_TAIL_CHECK=1` / `audit_cpu_isa.py` gates, and stop Hermes/engine only when idle.
