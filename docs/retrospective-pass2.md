# Pass 2 Retrospective — Dual-Rank CPU-TAIL Parity & `3.47×–4.91×` Speedup

Commit: `4b62af9cdd78` (`nemochonk-flash-422b-r9700-radiance:v1.0.0-p2`)  
Artifacts: `docs/pass2/` (`bench_p2.json`, `agentic_p2.json`, `quality_p2.json`, `profile_ops_p2.txt`, `p2_*.json`)

## 1. Root Cause Fixed & Changes Landed

Pass 1 `--profile-ops` exposed that `kCtMaxPools = 4` truncated Rank 0's host pool extents behind its shared `3.16 GiB` vision tower `ClassPools`, so Rank 0 ran **0** CPU-TAIL layers while Rank 1 ran **372,531** and spent `58.0%` (`13,309 ms`) stalled in `ar_gather_rmsnorm_had_quant_i8g`.

Pass 2 fixes:
- Raised `kCtMaxPools = 16` (`core/runtime/cputail.h`) and `kXpMaxPools = 16` (`core/runtime/xprefetch.h`).
- Sorted `Mover::pool_extents()` largest-first (`core/place/mover.h`).
- Added pool extent summary logging in `Ctx::ct_open`.
- Implemented 4-row weight-blocked `dot_mx_4w_avx512f`, zero-skip `mx_quant_blk32`, and fused Phase A+B in `core/runtime/cputail.cpp`.
- Expanded `tests/cputail_test.cpp` (`nr=1..5`).

Build gate: `231/231` CTests PASS (`cputail_test` `3.90s`), `audit_cpu_isa.py` `0` violations.

## 2. Verified Pass 2 Results

### Dual-Rank CPU-TAIL Parity (Phase A & Winner)
- Rank 0: `8` extents (`107.73 GiB`, largest `103.20 GiB`), CPUs `1..23 (node 0)`, `1,840` check layers, `1,594.4 us/layer`, `28,425` rows, `rel_l2 = 1.929e-05`, `0` timeouts.
- Rank 1: `2` extents (`104.57 GiB`, largest `103.20 GiB`), CPUs `25..47 (node 1)`, `1,840` check layers, `1,647.3 us/layer`, `28,426` rows, `rel_l2 = 2.386e-05`, `0` timeouts.
- Balanced `--profile-ops` (`docs/pass2/profile_ops_p2.txt`): Rank 0 `12,665.4 ms` vs Rank 1 `12,618.7 ms` (**`0.37%` skew**); `ar_gather_rmsnorm_had_quant_i8g` dropped `58.0% -> 2.3–3.7%` (with `~7.5s` waiting directly on `ct_merge` CPU-TAIL).

### Isolated A/B (`warm_decode` vs `11.75 tok/s` stock baseline)
| Config | Median tok/s | Peak tok/s | Speedup vs stock | Note |
|---|---:|---:|---:|---|
| `p2_width_base` | `46.49` | `48.60` | `3.96×` | Baseline Pass 2 (`fuse_ab=1`, `width`) |
| `p2_experts` | `40.60` | `44.99` | `3.46×` | `width` wins `+5.89 tok/s` |
| `p2_fuse0` | **`47.45`** | `47.82` | `4.04×` | Unfused beats fused at decode `+0.96 tok/s` |
| `p2_staging_on` | **`47.78`** | `48.74` | **`4.07×`** | `prefill-staging: on` wins `+1.29 tok/s` |
| `p2_noovl` | `44.75` | `49.17` | `3.81×` | `shortcut-overlap: auto` wins `+1.74 tok/s` once balanced |
| `p2_xprof` | `46.16` | `46.24` | `3.93×` | Slight regression vs default ranking |
| `p2_ctcap8` / `6` / `5` | `43.46` / `37.13` / `33.32` | `44.69` / `40.10` / `39.12` | `3.70×`–`2.84×` | Unlimited `512` wins monotonically |
| `p2_ct0` | `18.16` | `18.75` | `1.55×` | Dual-NUMA AVX-512F MXFP4 CPU-TAIL alone is **`2.61×`** |

### Full Winner Suite (`docs/pass2/bench_p2.json`, `agentic_p2.json`, `quality_p2.json`)
- Warm decode (`c=1`): **`40.78` med / `46.05` peak (`3.47×`, TTFT `0.610s`)**; `c=2` agg: **`44.55 tok/s` (`3.47×`, `27.44 / 25.89` each)**.
- `114.5K` warm decode: **`32.35 tok/s` (`3.96×`, TTFT `0.199s`)**.
- Agentic 8-turn (`50.9K -> 65K`): **`42.73` warm med (`3.70×`), `53.00` peak (`3.96×`), wall `144.48s` (`-51.6%`, `2.07×`)**.
- Context cold prefill / cold decode / warm TTFT:
  - `1.1K`: `228.7 tok/s` / `52.99 tok/s` / `4.86s`
  - `8.4K`: `708.0 tok/s` / `45.67 tok/s` / `1.23s`
  - `19.6K`: `925.5 tok/s` / **`57.68 tok/s` (`4.91×`)** / `0.11s`
  - `33.9K`: `915.4 tok/s` / `52.15 tok/s` / `3.68s`
  - `67.7K`: `963.2 tok/s` / `41.38 tok/s` / `0.26s`
  - `130.1K`: `976.2 tok/s` / `43.33 tok/s` / `0.21s`
- Vision PNG/SVG: `5.65s / 6.98s` PASS; Tools: `2.66s / 2.27s` PASS.
- Quality: `9/10` IQ (`linux_cmd` gave `--plain` vs `--no-pager` at `temp=1.0`, `3,140` reasoning tokens), `3/4` cyber (`sigma_yara_ps` hit `max_tokens=4096` thinking, `refused=False`, `0` CJK/Cyrillic/loop), `3/3` greedy bit-identical.

## 3. Mistakes, Wrong Assumptions & Pass 3 Fixes

1. **Unconditional `fuse_ab` regressed decode (`-0.96 tok/s`).**
   - *Assumption:* Fusing Phase A+B saves memory traffic at all batch sizes.
   - *Reality:* At decode (`rows <= 16`), unfused Phase B barrier + bulk quantizer (`p2_fuse0`: `47.45`) outperformed fused per-block quant (`p2_fuse1`: `46.49`) because decode is dominated by Phase A item load balance and fewer registers per thread.
   - *Pass 3 fix:* Auto heuristic `rows > 16 && n_items[0] >= 4 * n_thr` (unfused for decode, fused for medium prefill).
2. **Oversized KV reservation & unconditional MTP expert pinning starved permanent trunk expert VRAM.**
   - *Assumption:* `max-num-seqs: 4` @ `262144` and `draft-expert-placement: auto` left enough VRAM for hot experts.
   - *Reality:* KV reserved `9.08 GiB/card` (`48%` of elastic) and `draft-expert-placement: auto` pinned all MTP experts ahead of trunk experts inside the `4.67 GiB` permanent expert budget.
   - *Pass 3 fix:* Port `--draft-expert-placement balanced` (`RADIANCE_DRAFT_RESIDENCY_MULT=3.0`) and A/B `max-num-seqs: 2` + `memory.queue-reserve: 1` to shift `~4.5–6.5 GiB/card` into permanent trunk expert slots and cut the `7.5s` `ct_merge` wait.
3. **`prefill-span: 4` was inert at `max-num-batched-tokens: 8192`.**
   - *Reality:* Log warned `--prefill-span 4 does nothing: --max-num-batched-tokens 8192 holds one checkpoint interval of 8192 tokens, and a span of 4 needs 32768`.
   - *Pass 3 fix:* Port multi-level prefill stager (`60%` guard, `RADIANCE_PREFILL_STAGE_MIN_ROWS=4097`) + `n_tok > 8192` tape guard and A/B `16384` / `32768` + `prefill-span-min: 8192`.
4. **Thinking overrun on `sigma_yara_ps` & missing Ling-3.2 `v3.4.0` Hermes guards.**
   - *Reality:* `quality_p2.json` hit `9/10` IQ and `3/4` cyber due to `sigma_yara_ps` exhausting `max_tokens=4096` inside `<think>` (zero refusals).
   - *Pass 3 fix:* Port full pure-C++ Hermes sampler & chatparse guards (`DRY_GEN_ONLY`, `DRY_RESET_ON_THINK_CLOSE`, `DRY_SKIP_CONSTRAINED`, `DRY_SKIP_THINK`, `THINK_FREEZE_BREAKER`, `THINK_SOFT_CLOSE_FRAC`, `RECOVER_UNCLOSED_THINK_JSON`).
5. **Thermal peak check:** `temps_peak` reached `[94.0, 103.0]°C` (above `98°C` soft threshold on GPU 1 during sustained `130K` prefill); keep monitoring sysfs thermals in Window #4 and let cards cool between heavy runs.
