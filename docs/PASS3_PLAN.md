# Pass 3 Implementation Plan — Full Ling-3.2 (`v3.4.0`) Parity + Data-Driven Closure

Status: **Queued — starts immediately after Pass 2 GPU Window #3 benchmarks & balanced `--profile-ops`.**
Reference commits: `/mnt/fast-storage/ling32-radiance` (`v3.4.0` @ `b27cce4a`).
Note: `nemochonk-radiance` (`v2.13.0`) is pure C++ (no `crates/`), so all ports target `core/`, `arch/`, `libr4d/`, and `tests/` directly.

---

## Workstream 3A — Hermes Sampler & Chat-Parse Guards (Pure C++)
Source commits: `7905225f`, `de7c6ce5`, `11611449`.
Target files: `core/sample/sampler.{h,cpp}`, `core/sample/accept.h`, `core/text/chatparse.{h,cpp}`, `Dockerfile`, unit tests in `tests/`.

- `RADIANCE_DRY_SKIP_CONSTRAINED=1` — skip DRY + presence/frequency penalties inside GBNF-constrained tool spans (prevents path/argument elision).
- `RADIANCE_DRY_SKIP_THINK=1` — skip DRY inside `<think>` blocks (prevents reasoning corruption / miscounting).
- `RADIANCE_DRY_GEN_ONLY=1` — apply DRY only to generated tokens, not prompt tokens.
- `RADIANCE_DRY_RESET_ON_THINK_CLOSE=1` — reset DRY window on `</think>`.
- `RADIANCE_THINK_SOFT_CLOSE_FRAC` (default `0.75`) — close `<think>` at next newline past fraction of `thinking_token_budget`.
- `RADIANCE_THINK_FREEZE_BREAKER=1` (`FREEZE_DISTINCT=56`) — detect stuck thinking loops and trigger `force_close`.
- `RADIANCE_RECOVER_UNCLOSED_THINK_JSON=1` — promote standalone balanced `{...}` JSON object from `reasoning` to `content` when `</think>` is omitted and `content`/`tool_calls` are empty.
- Bake validated flags into `Dockerfile` `runtime` `ENV`.
- Add behavioral unit tests for every guard.

## Workstream 3B — Scheduler, Draft-Window & Suffix Parity (Pure C++)
Source commits: `414e2386`, `9146052f`, `11611449`.
Target files: `core/sched/{draft,suffix,step_cost,scheduler}.{h,cpp}`, `tests/`.

- `window_for_ctx()` 4-bucket context-length EMA draft cap + `adapt_retire_ctx` (upstream PR `#1617`), wired into `Scheduler::draft_cap()`.
- `RADIANCE_SAM_PROGRESSION=1` — `DigitVocabTable` + stride-1 arithmetic progression predictor in suffix matcher.
- `RADIANCE_SUFFIX_GATE_V2=1` — adaptive match tightening, exponential cooldown (`2, 4, 8, 16`), `proven_verbatim_relock`, `sfx_burst_max=12`.
- `RADIANCE_SPEC_RECOVERY_V2=1` — fast downward step-cost recovery, neighbor rescaling (`|k2 - k| <= 4`), stale wide-`q` `+35.0 ms` ceiling, exclude `< K_CLIP_AFTER` upward clipping.
- `RADIANCE_SPEC_QUAD_PRIOR=1` — `1.0 + 0.08*q + 0.006*q*q` cost prior.
- Bake validated flags into `Dockerfile` `runtime` `ENV` + unit tests.

## Workstream 3C — 32K Prefill, Stager & VRAM Residency
Source commits: `5f7ce947`, `f0f86f0d`, `414e2386`.
Target files: `core/place/{stager,planner}.{h,cpp}`, `core/runtime/ctx.cpp`, `core/config.cpp`, `core/rad_core.h`, `tests/place_test.cpp`, Pass 3 YAMLs.

- `core/place/stager.cpp`: raise ahead-staging guard `ring_ / 2` (`50%`) -> `60%` (`need > ring_ * 3 / 5`), add `RADIANCE_PREFILL_STAGE_MIN_ROWS=4097` gating per-level staging rings.
- `core/runtime/ctx.cpp`: add `if (b->n_tok > 8192) return 0;` tape-recorder guard so 32K `draft_pass == -1` catch-up passes never enter the tape recorder.
- `core/place/planner.cpp` + `core/config.cpp`: add `--draft-expert-placement balanced` (alongside `auto`/`host`) + `RADIANCE_DRAFT_RESIDENCY_MULT=3.0` default.
- Pass 3 isolated YAML A/B:
  - `max-num-batched-tokens: 32768`, `prefill-span: 4`, `prefill-span-min: 8192`
  - `memory.queue-reserve: 1`
  - `max-num-seqs: 2` vs `4`
  - `prefix-cache-save: /models/pcache-nemochonk.bin`

## Workstream 3D — Host Runtime & `gfx1201` Kernel Micro-Opts
Source commits: `9146052f`, `0e94a178`, `11611449`, `7cf6e526`.
Target files: `core/runtime/{issue,cputail,cputail_state}.*`, `core/server/adapters.h`, `core/engine_load.cpp`, `libr4d/r4d_fused_quant.hip`, `libr4d/`.

- `core/runtime/issue.cpp`: `t.pend` back-dedup to avoid redundant weight-table patch entries.
- `core/server/adapters.h`: multi-threaded `TokenizerBridge::prewarm_token_caches()` for `O(1)` lock-free SSE detokenization lookup.
- `core/engine_load.cpp`: raise `RelayoutPool` worker cap to `32` (faster cold startup).
- `core/runtime/cputail.{cpp,h,hip}`: `64 B`-aligned `CtAlignedBuf`, A/B `kDnChunk=128` vs `64`, audit `ct_merge_k` spills in final `bin/radiance` (`0` spills target).
- `libr4d/r4d_fused_quant.hip`: add `NARROW_TOK` fast dispatch (`M <= 64 && !ch && !wide && nkb >= 2 && M * nkb <= 1024`).
- `gemm_nt_f32_bf16_wmma`: evaluate/port only if Pass 2 balanced `--profile-ops` shows prefill `gemm_nt_f32` router is material.
- Skip `gemm_iq8r_multi_m16` unless NemoChonk `mistrallarge5` has a multi-output group=256 projection site that benefits.

## Workstream 3E — Pass 2 `--profile-ops` Closure & Full Release Gates
- Re-evaluate after inspecting Pass 2 balanced Rank 0 vs Rank 1 `--profile-ops`:
  - `ffn_latent_in`, `ffn_up_shexp`, `ffn_up` (`group=256` -> `group=128` in-place via `rad-convert --in-place --replace`, OR extend `gemm_nt_q_quant_fp8` & `gemm_nt_q_relu2_had_i8g` to `group=256` to eliminate `78` launches/step!).
  - `mtp.eh_proj.weight` (`BF16` -> `IQ8R` in-place) to enable MTP `ar_rmsnorm_had_quant_i8g`.
  - `couple_verify_wide` spill check (`sgpr_spill=123/126` in `spechub.so`) if hot in Pass 2 profile.
  - Optional Tier-1 `IQ3R-S` (`~176 GiB` via `EXPCALIB`) ONLY if still below `>= 23.50 tok/s` (`2.00×`) warm decode median after 3A–3E.
- **Full Release Gates (before merging to `main` & tagging `v1.0.0`):**
  - Full Docker `test` stage: **`232/232` CTests PASS** (`TEST_JOBS=8`, `TEST_CPU_BUDGET_SCALE=3`, **NO `TEST_EXCLUDE`**, incl. `chain_scalar_audit` -> `0 BAD`!).
  - Unstripped `audit_cpu_isa.py --mode portable /build`: `0` violations.
  - `audit_elf_spills.py --diff docs/baseline-elf-spills.json`: `0` regressions on TP2/NemoChonk kernels.
  - GPU Window #4: `r4d_selftest` on modified kernels, live `RADIANCE_CPU_TAIL_CHECK=1` (`rel_l2 < 5e-4`, `0` timeouts, BOTH ranks active), full `bench_nemochonk.py`, `bench_nemochonk_agentic.py`, `verify_nemochonk_quality.py` (`10/10` IQ, `4/4` cyber, `3/3` greedy bit-identical, tools), Hermes 3× sampler stress test.
  - Target gate: **`>= 23.50 tok/s` (`>= 2.00×` vs `11.75 tok/s` stock baseline)** sustained warm decode median.
