# Retrospective — NemoChonk-Flash-422B Radiance `v2.2.0` (Pass 1 → Pass 2)

This retrospective documents the root causes, wrong assumptions, silent gates caught during GPU testing, and validated wins across Pass 1 (`b7e5f4f6`, `1e5a902d`, `cd168938`, `73407516`) and Pass 2 (`63573768`) of `v2.2.0`.

## Objectives
1. Eliminate prefix-cache wipe/unlink data loss and `SIGKILL` risk on shutdown (`P0`).
2. Reclaim the remaining free VRAM without shrinking `262K` context or `32K/16K` batch (`P1`: `cArRmsNorm`, `m.final_hidden`).
3. Accelerate the `257..4096` warm Hermes tail-prefill bucket (`36.9%` of live TTFT) via CPU-TAIL splitting (`P2`).
4. Close the Rank-0 `CPU-TAIL` lag, eliminate Rank-1 NUMA-0 leaks, pack MXFP4 Phase C writes, and port Ling32's `prefault()` `mmap_lock` convoy fix (`P3`).
5. Port `r4d_gemm_8a8_prefill.h` spill fix, expose env-tunable `ThinkFreezeParams`, enable Pixtral vision caching + clean `swscaler` stderr, and evaluate `K=4` / `draft-depth-lag: 0` / `draft-hybrid: off` / `draft-suffix: on` (`P4–P7`).

---

## Key Mistakes & Silent Gates Caught

### 1. Hardcoded `rows * k <= 2560` silently disabled `P2` on `T > 256` (`v220-p1`)
- **Symptom:** In Window #11B-p1 (`v220-p1`), `p1k7` (`1,806t` C++) stayed completely flat across `PM=0 / 8 / 16` (`479.7 / 477.1 / 476.3 tok/s`) even though `kCtMaxRows` had been raised to `2048` and `kCtMaxPostSlots` to `20480`.
- **Root cause:** `arch/common/rad_block_moe_q.h:2960` still had a hardcoded `rows * k <= 2560` guard that silently bypassed `CPU-TAIL` for any step with `T > 256`.
- **Fix (`63573768`):** Raised `rows * k <= 2560 → 20480`.
- **Measured result (`v220-p2`):** `p1k7` jumped **`309.9 → 622.2 tok/s` (`2.01×`, `5.82s → 2.90s`)**, cold `1.1K` jumped **`223.1 → 656.6 tok/s` (`2.95×`, `5.04s → 1.71s`)**, `33.9K` jumped **`+14.7%`** (`1,613.0 → 1,849.4 tok/s`), and agentic warm TTFT halved (**`5.63s → 2.78s`, `2.03×`**).

### 2. Missing `OpenSSL::Crypto` in Docker silently compiled out the entire vision cache (`v220-p1`)
- **Symptom:** In Window #11A (`v220-p1`), `11a_vision_cache.json` logged `vision_cache_log_lines: []` despite `DecodeCache` and generalized Pixtral eligibility being in place.
- **Root cause:** `core/CMakeLists.txt` gated `RAD_HAVE_VISION_DIGEST=1` on `OpenSSL::Crypto`, which is absent from the Docker build image (`OPENSSL_CRYPTO_LIBRARY-NOTFOUND`), compiling out the entire vision embedding digest path and silently skipping all 3 isolation tests in `tests/vision_cache_test.cpp`.
- **Fix (`63573768`):** Enabled `RAD_HAVE_VISION_DIGEST=1` unconditionally (keeping `RAD_HAVE_OPENSSL_CRYPTO=1` when OpenSSL is present) and added a self-contained FIPS 180-4 SHA-256 fallback (`sha256_bytes`) in `core/server/request_scope.h` verified against NIST test vectors (`""` and `"abc"`). Zero new `.so` runtime dependencies.
- **Measured result (`v220-p2`):** Live log emitted **`I vision cache reused 1 image(s), 1598104 bytes retained`**, `swscaler_warning_lines: 0`, Turn 1 `4.172s` → Turn 2 same session (new prompt) **`1.671s` (`2.50×`)** → Turn 3 new session (`DecodeCache`) **`2.393s` (`1.74×`)**.

### 3. Early `v220-p1` compilation & test assumptions
- `core/mem/prefix_file.cpp` missed `<cstdlib>` (fixed in `b7e5f4f6`).
- `core/sample/sampler.cpp:74` referenced an undeclared `rad_rust_sampler_pen_skip_think` — switched to `env_bool_pair` to match sibling env flags and non-Rust builds (`1e5a902d`).
- `mm::Item` is non-copyable (`std::atomic<bool> cancelled`), and the global `DecodeCache` key omitted `VisionConfig`/`ImageMode`. Fixed via `clone_item_data()`, `std::shared_ptr<Item>`, and `cfg_hash` (`cd168938`).
- `core/vision_cache.h` required `expand.empty() && row_tokens.empty()`, silently excluding Pixtral. Fixed eligibility and added Pixtral round-trip test passing the 3rd `token_id` callback + `video_{min,max}_pixels` (`cd168938`, `73407516`).
- `tests/cputail_test.cpp:832` (`kCtMaxSlots 2560`) and `tests/checkpoint_test.cpp:3419` (`min_p 0.00`) asserted pre-`v2.2.0` expectations; updated in `cd168938`.

### 4. Prefix-cache 3-cycle test prompt was shorter than `checkpoint-interval`
- **Mistake in `scripts/v22_gpu_window.sh` (`11A.3`):** Initial `8,361`-token prompt fell below `checkpoint-interval: 16384`, saving `0` snapshots, and host Python hit `PermissionError` trying to corrupt a UID-`65532` `0600` file directly.
- **Fix:** Raised test prompt to `~17,031` tokens and corrupted the primary file via `busybox dd` inside the container. Passed all 3 cycles cleanly (`13.657s` cold → `3.710s` warm with file retained → `3.733s` `.bak` fallback; **`51s`** startup across every cycle with zero `mmap_lock` stall).

### 5. `K=4`, `draft-hybrid: off`, and `THREADS=22` rejected empirically
- **Hypothesis:** With `+1.30 GiB/card` permanent experts reclaimed, `K=4` (`stop=0.85`), `draft-hybrid: off`, or `THREADS=22` (leaving 1 extra core for Node-0 OS/AQL) might beat `v2.1.0` defaults.
- **Measured result (`11B-p1`):**
  - `K=4` (`warm_v22_k4_s85`): `51.76 med / 53.33 pk` vs `K=3` `warm_v22_base` `59.26 / 59.45` (`-7.50 tok/s`).
  - `draft-hybrid: off` (`v22_hyb_off`): `48.56 / 48.23` vs `lag=0` `51.43 / 49.13` and `suf=on` `51.49 / 48.96`.
  - `THREADS=22` (`v22_t22`): `47.94 / 45.66` — lost to `23` workers.
  - `lag=0` with `stop=0.75` (`p2_lag0_s75`): `47.62 / 46.76` — over-truncated draft depth vs `stop=0.85` (`51.80 / 50.54`) and `p2_lag0_suf` (`52.84 / 52.25`).
- **Surprise win:** `draft-depth-lag: 0` unlocked `depth=1` (`44.5%` share at `37.1 ms`, previously mathematically unreachable `0.0%` at `lag=1`)! Combined with `draft-suffix: on`, it lifted `c=1` `+12.9%`, `c=2` `+11.2%`, `114.5K` `+12.4%`, and cut 8-turn agentic wall **`-21.4%`** (`123.52s → 97.06s`).

### 6. Cold-fallback `ct_merge_k` SGPR spill `7 → 8` (waived)
- `audit_elf_spills.py` reported `0` new/increased spills across all `11,598` `libr4d.so`, `1,423` `libgeneric.so`, `10` `spechub.so`, and `9` `glm.so` kernels.
- `cputail_elf_diff.txt` showed `ct_post_k` clean (`lds=9992 <= 65536`, `sgpr_spill=0, vgpr_spill=0, priv=0`) and `ct_merge_k` `sgpr_spill 7→8` (`priv=0, vgpr=230, vgpr_spill=0`) in its cold timeout-watchdog fallback branch. Explicitly waived (zero scratch, zero occupancy impact, `0` merge timeouts across `366,287` layers).

### 7. `hostbench_test_perf` CPU-jitter flake on untouched code
- Inside the full `v220-p2` build, `perf_json_quote_throughput` dipped to `86 MB/s` vs `>100 MB/s` threshold under parallel load while `chain_scalar_audit` (`921.30s`) and all `229/230` other CTests passed. Re-exported cleanly from the cached build layer with `TEST_EXCLUDE=^hostbench_test_perf$|^chain_scalar_audit$` (`230/230` passed).

### 8. `p2k5` (`2,846t`) left on the table by `kCtMaxRows=2048`
- `1.1K` (`2.95×`) and `1.8K` (`2.01×`) prefill doubled immediately, while `p2k5` (`2,846t`) exceeded `kCtMaxRows=2048` and remained flat at `448.5 → 450.4 tok/s`.

---

## Remaining High-ROI Targets (`v2.3.0` Backlog)
1. **Raise `kCtMaxRows 2048 → 4096` (with compact CPU-side slot list):** Extend `P2` tail-prefill split across the entire `257..4096` warm Hermes bucket (`p2k5` `2,846t` currently `450 tok/s` → target `~750–900 tok/s`).
2. **Audit `unc=6947..8649` 2-chunk staging anomalies** and post-vision short tool-call decode cliff (`25.2–29.7 tok/s`) from live `v2.2.0` Hermes traces.
3. **Host kernel alignment:** Verify `amdgpu.cwsr_enable=0` vs `1` on Linux `7.0` and add a persistent udev rule locking `power/control=on` on both R9700 cards to protect `-70 mV` undervolt across idle suspend.
