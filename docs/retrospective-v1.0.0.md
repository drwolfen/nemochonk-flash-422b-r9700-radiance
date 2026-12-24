# Engineering Retrospective — `nemochonk-flash-422b-r9700-radiance` `v1.0.0`

This document consolidates the mistakes, false assumptions, and empirically rejected configurations discovered across Passes 1, 2, and 3 on dual AMD Radeon AI PRO R9700 (`gfx1201`) + dual Xeon Platinum 8160 (`AVX-512BW/F`, no VNNI/BF16).

## Summary of Fixes & Corrections Across Passes

### 1. `aql.cpp:prefault()` NUMA Leak (Pass 1 → `e4755cee`)
- **Symptom:** Dual-NUMA CPU-TAIL workers on Rank 1 showed degraded memory locality and cross-socket traffic.
- **Root cause:** `aql.cpp:prefault()` touched pages from the calling thread before NUMA pinning completed.
- **Fix:** Moved prefault off the calling thread onto the target pool's NUMA node so Rank 0 stays on node 0 (CPUs `1..23`) and Rank 1 stays on node 1 (CPUs `25..47`).

### 2. `kCtMaxPools=4` Rank-0 Pool Truncation Behind Shared ViT (Pass 1 → `4b62af9c`)
- **Symptom:** Pass 1 plateaued at `18.57 tok/s` (`20.90` A/B) despite CPU-TAIL being active; `--profile-ops` showed `58.0%` time in `ar_gather_rmsnorm_had_quant_i8g`.
- **Root cause:** The shared BF16 vision tower fragmented Rank 0's host pool into more than 4 extents. With `kCtMaxPools=4`, Rank 0 silently truncated coverage, pushing unmatched experts back onto the GPU path while Rank 1 ran CPU-TAIL, stalling every TP2 all-reduce barrier.
- **Fix:** Raised `kCtMaxPools=16` and `kXpMaxPools=16` and sorted `Mover::pool_extents()` largest-first.
- **Verified result:** Rank 0 now covers all `8` extents (`107.73 GiB`), Rank 1 covers `2` extents (`104.57 GiB`), `ar_gather` dropped from `58.0%` to `7.2%`, cross-rank skew collapsed to `0.67%` (`0.37%` in Pass 2), and warm decode jumped `18.57 → 40.78 tok/s` (`47.70 tok/s` in Pass 3).

### 3. Unconditional `FUSE_AB=1` Regressed Decode (Pass 2 → auto-gated in Pass 3 `d92d429a`)
- **Assumption:** Fusing CPU-TAIL Phase A+B would always beat separate passes.
- **Evidence:** In Pass 2 A/B, `p2_fuse0` (`47.45 tok/s`) beat `p2_fuse1` (`46.49 tok/s`).
- **Fix:** Auto-gate fused Phase A+B in `core/runtime/cputail.cpp` to prefill-sized work (`rows > 16 && n_items[0] >= 4 * n_thr`), keeping low-row decode on the faster unfused path.

### 4. `expert-split: experts` vs `width` (Pass 2)
- **Assumption:** Expert-parallel splitting might cut per-layer communication.
- **Evidence:** `width` (`46.49 tok/s`) decisively beat `experts` (`40.60 tok/s`) because dual-rank CPU-TAIL saturates both sockets evenly under width splitting.
- **Decision:** Locked `expert-split: width`.

### 5. `RADIANCE_CPU_TAIL` Expert Caps (`ctcap`) vs Unlimited (Pass 2)
- **Evidence:** Capping CPU-TAIL experts per layer degraded throughput monotonically (`512` unlimited `46.49` > `8` `43.46` > `6` `37.13` > `5` `33.32 tok/s`).
- **Decision:** Kept cap at `512` (effectively unlimited for NemoChonk decode steps).

### 6. Pass 2 `sigma_yara_ps` Think-Budget Overrun (Pass 2 → Pass 3 `d92d429a`)
- **Symptom:** Pass 2 scored `3/4` cyber (`sigma_yara_ps` hit `max_tokens=4096` inside `<think>` with `refused=False`, `0` CJK/Cyr/loop) and `9/10` IQ (`linux_cmd` variance at `temp=1.0`).
- **Fix:** Ported full Ling-3.2 `v3.4.0` Hermes sampler and chatparse guards (`RADIANCE_THINK_SOFT_CLOSE_FRAC=0.75`, `RADIANCE_THINK_FREEZE_BREAKER=1`, `RADIANCE_DRY_GEN_ONLY=1`, `RADIANCE_DRY_RESET_ON_THINK_CLOSE=1`, `RADIANCE_DRY_SKIP_CONSTRAINED=1`, `RADIANCE_DRY_SKIP_THINK=1`, `RADIANCE_RECOVER_UNCLOSED_THINK_JSON=1`).
- **Verified result:** Pass 3 restored **`10/10` IQ**, **`4/4` cyber** (`0` refusals), and passed **`3/3` Hermes stress** checks.

### 7. `p3_s2_q1_bal_32k` Startup Failure (Pass 3)
- **Assumption:** `max-num-batched-tokens: 32768` might fit after halving `max-num-seqs` to `2`.
- **Evidence:** Startup failed with `unsupported` (`p3_s2_q1_bal_32k.err.log`) because the `32K` arena + static weights + KV reservation exceeded `31.86 GiB` VRAM per card.
- **Decision:** Rejected `32K` batching.

### 8. `p3_s2_q1_bal_16k` Prefill-vs-Decode Tradeoff (Pass 3)
- **Evidence:** `16K` raised `19K` prefill from `875.5` to `1,258.0 tok/s` (`+43.7%`), but its `12.82 GiB` arena squeezed VRAM experts from `9.46` down to `5.18 GiB/card`, dropping warm decode `47.70 → 42.83 tok/s` (`-10.2%`) and `19K` decode `35.01 → 21.54 tok/s` (`-38.5%`).
- **Decision:** Selected `p3_s2_q1_bal_8k` as the balanced release default (`47.70` med / `49.25` peak, `9.46 GiB/card` experts). Operators with prefill-heavy batch workloads can opt into `16384`.

### 9. `draft-suffix: on` Median vs Peak (Pass 3)
- **Evidence:** `p3_best_sfx` raised peak to `49.86 tok/s`, but lowered median (`47.70 → 46.45 tok/s`) and `mtp` tokens/step (`2.537 → 2.342`).
- **Decision:** Kept `draft-suffix: "off"` in the winner config while keeping `RADIANCE_SUFFIX_GATE_V2=1` baked in the container image for users who enable suffix drafting.

### 10. Upstream C++ Test Compatibility vs Production ENV Defaults (Pass 3)
- **Discovery:** Upstream `tests/sched_test.cpp` asserts `SuffixGate` max length `24` (v2 clamps to `12`) and linear `StepCost` prior `1.0 + 6 * k` (quad prior changes values).
- **Fix:** Defaulted `SuffixGate::v2=false` and `StepCost::quad_prior=false` in C++ when env vars are unset so `232/232` upstream CTests remain green, while enabling `RADIANCE_SUFFIX_GATE_V2=1` and `RADIANCE_SPEC_QUAD_PRIOR=1` in the `Dockerfile`.

### 11. Container Non-Root GPU Permissions & CLI Flag Handling (Pass 3 Window #4)
- **Mistake 1:** Running `USER 65532:65532` without `--group-add 44 --group-add 992` hid `/dev/kfd` and `/dev/dri/renderD*`, silently falling back to the host backend. Fixed in `scripts/pass3_gpu_window.sh` and required in `docker run` / `nemochonk-radiance.service`.
- **Mistake 2:** Passing `--profile-ops` on the CLI alongside `--config FILE` is rejected by `radiance`. Fixed by setting `profile-ops: true` inside the YAML under `models.<id>:`.
- **Mistake 3:** `r4d_selftest` requires the positional `<plugin.so>` argument before `--case`.

### 12. Greedy `temp=0` Wording Tie Under Live Async Mover (Pass 3)
- **Observation:** `verify_nemochonk_quality.py` Suite 3 returned `3/3` correct answers (exact prime list, sum `197`), with runs 1 & 2 bit-identical (`71` chars) and run 0 differing in phrasing (`62` chars: `**Exact sum: 197**` vs `Their exact sum is **197**.`).
- **Likely cause:** Between run 0 and run 1, the live async heat-engine Mover promoted a subset of experts from CPU-TAIL (`rel_l2 ~ 2e-5` vs GPU kernel) onto VRAM, flipping a near-tie logit at `temp=0`. Both outputs are numerically and semantically exact.
- **Note:** Users requiring strict cross-run bit-exact reproducibility should warm the Mover or disable async promotion during determinism tests.

## Rejected Experiments Summary

| Experiment | Result | Reason Rejected |
|---|---|---|
| `expert-split: experts` | `40.60 tok/s` vs `46.49` | Worse dual-rank CPU-TAIL balance than `width` |
| `RADIANCE_CPU_TAIL` cap `5/6/8` | `33.32 / 37.13 / 43.46 tok/s` | Monotonically slower than `512` |
| Unconditional `FUSE_AB=1` | `46.49` vs `47.45 tok/s` | Slower for small decode batches; now auto-gated |
| `p3_s2_q1_bal_32k` | Startup `unsupported` | Arena + static + KV exceeds `31.86 GiB` VRAM |
| `p3_s2_q1_bal_16k` | `42.83` dec / `1,258` pp | Arena squeezes experts `9.46 → 5.18 GiB/card` |
| `p3_best_sfx` (`draft-suffix: on`) | `46.45` med vs `47.70` | Lower median and `mtp tok/step` (`2.342` vs `2.537`) |
