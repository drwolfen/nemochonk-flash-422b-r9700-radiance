# nemochonk-flash-422b-r9700-radiance

[![Release](https://img.shields.io/badge/release-v1.0.0-brightgreen.svg)](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/releases/tag/v1.0.0)
[![Model](https://img.shields.io/badge/HuggingFace-NemoChonk--Flash--422B--Derisked-yellow.svg)](https://huggingface.co/Blackfrost-Research/NemoChonk-Flash-422B-A24B-Derisked)
[![Docker](https://img.shields.io/badge/ghcr.io-nemochonk--flash--422b--r9700--radiance:v1.0.0-blue.svg)](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/pkgs/container/nemochonk-flash-422b-r9700-radiance)
[![License](https://img.shields.io/badge/license-Apache--2.0-orange.svg)](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/blob/v1.0.0/LICENSE)

> [!IMPORTANT]
> **Release `v1.0.0` — `4.06×` Warm Decode Speedup (`11.75 → 47.70 tok/s` med / `49.25` peak), `4.00×` @ `114.5K` Context (`32.67 tok/s`), `45.62 tok/s` `c=2`, `-52.6%` Hermes 8-Turn Wall Time (`141.73s`):**
> - **Balanced Dual-Rank `AVX-512BW` CPU-TAIL (`kCtMaxPools=16`):** Fixed Rank-0 pool truncation behind the shared BF16 vision tower, collapsing `ar_gather` stalls from `58.0% → 7.2%` and reaching **`0.67%` cross-rank skew** (`1,062.0` vs `1,061.9 us/layer`, `0` timeouts, `rel_l2=1.91e-5`/`2.10e-5`).
> - **2.03× Larger VRAM Expert Pool + Balanced MTP Placement:** `max-num-seqs: 2`, `queue-reserve: 1`, and `--draft-expert-placement balanced` expand VRAM experts from `4.67 → 9.46 GiB/card` while preserving `2 × 262K` `fp8` KV (`mtp=2.537 tok/step`).
> - **Full Ling-3.2 `v3.4.0` Parity:** Includes Hermes DRY/soft-close/freeze-breaker/unclosed-`<think>` JSON recovery, context-bucketed EMA draft sizing, multi-level prefill stager guards, auto-gated fused Phase A+B, and `NARROW_TOK` fused quant dispatch.
> - **Verified Quality & Safety:** **`10/10` IQ**, **`4/4` Derisked security smoke** (`0` refusals, `0` CJK/Cyr/loop), **`3/3` Hermes stress**, PNG/SVG vision, multi-turn tools, **`232/232` CTests**, **`0` portable ISA violations**, **`0` TP2 spill regressions**, **`3/3` `r4d_selftest`**.

Production Radiance fork serving **[Blackfrost-Research/NemoChonk-Flash-422B-A24B-Derisked](https://huggingface.co/Blackfrost-Research/NemoChonk-Flash-422B-A24B-Derisked)** (informed by [mistralai/NemoChonk-Flash-422B-A24B-Preview](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview)) in `RAD2` format (`IQ8R` trunk/head + native OCP-`MXFP4` experts + `BF16` vision, `226.72 GiB`) on **Dual AMD Radeon AI PRO R9700 (`gfx1201`, `2 × 31.86 GiB` VRAM, `235 W` / `-70 mV`, TP=2)** + **Dual Intel Xeon Platinum 8160 (`48C/96T`, `754.5 GiB` DDR4, Dual-NUMA THP, AVX-512BW/F, no VNNI/BF16)**.

Forked from [StillDeadcode/radiance](https://codeberg.org/StillDeadcode/radiance) (`v2.13.0`) and brought to full parity with [`drwolfen/ling-3.2-flash-r9700-radiance` `v3.4.0`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance).

---

### Links

- [Benchmarks (`v1.0.0`)](docs/benchmarks-v1.0.0.md)
- [Engineering Retrospective (`v1.0.0`)](docs/retrospective-v1.0.0.md)
- [Changelog](CHANGELOG.md)
- [Stock Baseline Report](docs/benchmarks-baseline.md) · [Pass 1 Retro](docs/retrospective-pass1.md) · [Pass 2 Retro](docs/retrospective-pass2.md)

---

## Performance Progression

### Decode Throughput (`Stock v2.13.0` → `v1.0.0`)

![Decode Throughput Progression](docs/charts/decode_progression.svg)

### Hermes Agentic 8-Turn Workload (`50K → 64K` Context, 23 Tools)

![Hermes Agentic Progression](docs/charts/agentic_progression.svg)

### Pass 3 A/B Matrix & VRAM Expert Allocation

![Pass 3 A/B Matrix](docs/charts/pass3_ab_vram_tradeoff.svg)

### Dual-Rank GPU Profile Balance (`Pass 1` vs `v1.0.0`)

![GPU Profile Skew](docs/charts/gpu_profile_skew.svg)

### Master Table

| Metric | Stock (`v2.13.0`) | Pass 1 | Pass 2 | **Pass 3 (`v1.0.0`)** | vs Stock |
|---|---:|---:|---:|---:|---:|
| `c=1` warm median (`tok/s`) | 11.75 | 18.57 | 40.78 | **47.70** | **4.06×** |
| `c=1` peak (`tok/s`) | 14.30 | 18.98 | 46.05 | **49.25** | **3.44×** |
| `c=2` aggregate (`tok/s`) | 12.84 | 17.30 | 44.55 | **45.62** | **3.55×** |
| `114.5K` warm (`tok/s`) | 8.16 | 12.10 | 32.35 | **32.67** | **4.00×** |
| Agentic 8-turn wall (`s`) | 298.72 | 207.36 | 144.48 | **141.73** | **-52.6% (2.11×)** |
| Agentic warm median (`tok/s`) | 11.55 | 19.00 | 42.73 | **41.36** | **3.58×** |
| Vision PNG / SVG (`s`) | 8.27 / 9.56 | 10.02 / 9.35 | 5.65 / 6.98 | **6.21 / 6.29** | -24.9% / -34.2% |
| IQ / Cyber (refused) / Stress | 10/10 · 1/4 (0) | 10/10 · 4/4 (0) | 9/10 · 3/4 (0) | **10/10 · 4/4 (0) · 3/3** | All green |

---

## Optimization Catalog (`v1.0.0`)

- **Pass 1 (`0fd80f8d..e4755cee`):** Dual-NUMA hugepage pool (`RADIANCE_DUAL_NUMA_POOL=1`, `RADIANCE_PLE_NUMA_THP=1`), KFD preflight, DMA headroom pacing, upstream PRs `#1643/#1644/#1645/#1673/#1680/#1681/#1684/#1685/#1687`, chained `gemm_nt_f32_bf16_m16`, Skylake-SP AVX-512BW/F MXFP4 `CPU-TAIL`, `aql.cpp:prefault()` NUMA locality fix, `relu2` zero-skip, `shortcut-overlap: auto`.
- **Pass 2 (`4b62af9c`):** `kCtMaxPools=16` / `kXpMaxPools=16` + largest-first `Mover::pool_extents()` (eliminates Rank-0 truncation behind shared ViT), 4-row weight-blocked `dot_mx_4w_avx512f`, zero-skip `mx_quant_blk32`, fused Phase A+B kernels.
- **Pass 3 (`d92d429a`):** Full Ling-3.2 `v3.4.0` parity:
  - Hermes sampler & chatparse guards (`DRY_GEN_ONLY`, `DRY_RESET_ON_THINK_CLOSE`, `DRY_SKIP_CONSTRAINED`, `DRY_SKIP_THINK`, `THINK_FREEZE_BREAKER`, `THINK_SOFT_CLOSE_FRAC=0.75`, `RECOVER_UNCLOSED_THINK_JSON`).
  - Scheduler, context-bucketed EMA draft window (`window_for_ctx`), `SPEC_RECOVERY_V2`, `ADAPTIVE_COST_RESCALE`, `SPEC_QUAD_PRIOR`, `SUFFIX_GATE_V2`, `SAM_PROGRESSION`.
  - Multi-level prefill stager (`60%` ahead guard, `arena_ring_off_`), `--draft-expert-placement balanced`, `RADIANCE_DRAFT_RESIDENCY_MULT=3.0`.
  - Auto-gated `fuse_ab`, `64 B`-aligned `CtAlignedBuf<T>`, zero-spill in-place `ct_fallback_job_mxfp4`, `t.pend` dedup, `RelayoutPool` cap `32`, multi-threaded `prewarm_token_caches()`, `NARROW_TOK` fused quant fast path.

---

## Quickstart

### 1. Model Conversion (`RAD2`)
Place raw weights from `Blackfrost-Research/NemoChonk-Flash-422B-A24B-Derisked` locally and convert with `rad-convert` (produces `nemochonk-flash-derisked-iq8r-mxfp4.rad`, `226.72 GiB`, plus `nemochonk-draft-vocab.txt` and `nemochonk-expert-profile.json`).

### 2. Recommended `radiance.yaml` (`p3_s2_q1_bal_8k`)
```yaml
server:
  host: 0.0.0.0
  port: 8000
  max-body-mib: 512
cards: [0, 1]
memory:
  gpu-headroom-mib: 128
  queue-reserve: 1
models:
  nemochonk-flash-422b-derisked:
    aliases: [nemochonk-flash-422b, mistral-5-flash]
    model: /models/nemochonk-flash-derisked-iq8r-mxfp4.rad
    tp: 2
    tp-wire: exact
    temp: 1.0
    top-p: 1.0
    min-p: 0.005
    reasoning-effort: high
    reasoning-effort-map:
      medium: high
      auto: high
      xhigh: max
    max-model-len: 262144
    max-num-seqs: 2
    max-num-batched-tokens: 8192
    prefill-span: 4
    prefill-span-min: 4096
    prefill-span-first: "on"
    prefill-tail-snapshot: "on"
    prefill-staging: "on"
    kv-cache-dtype: fp8
    placement: expert_tiered
    weights-disk-tier: false
    host-pool-mib: 245760
    embedding-placement: ram
    vision-tower-placement: ram
    prefix-cache-mib: 8192
    checkpoint-slots: 64
    checkpoint-interval: 8192
    prefix-resume: nearest
    num-speculative-tokens: 3
    draft-coupling: "on"
    draft-depth: adaptive
    draft-expert-placement: balanced
    draft-suffix: "off"
    expert-profile: /models/nemochonk-expert-profile.json
    plugin-options:
      mistrallarge5:
        expert-split: width
        draft-vocab: /models/nemochonk-draft-vocab.txt
        draft-vocab-rows: 49152
        shortcut-overlap: "auto"
```

### 3. Run with Docker
> The container runs as non-root UID/GID `65532:65532`. Pass `--group-add 44 --group-add 992` (`video` and `render` host GIDs) so HIP can open `/dev/kfd` and `/dev/dri`.

```bash
docker run -d --name nemochonk-radiance \
  --device=/dev/kfd --device=/dev/dri \
  --group-add 44 --group-add 992 \
  --ipc=host --ulimit memlock=-1 --ulimit stack=67108864 \
  --security-opt seccomp=unconfined \
  --cpuset-cpus=0-95 \
  -e RADIANCE_DRAFT_RESIDENCY_MULT=3.0 \
  -p 8000:8000 \
  -v /path/to/NemoChonk-Flash-422B-Derisked-rad:/models \
  ghcr.io/drwolfen/nemochonk-flash-422b-r9700-radiance:v1.0.0 \
  --config /models/radiance.yaml
```

### 4. Build from Source
```bash
git clone https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance.git
cd nemochonk-flash-422b-r9700-radiance
docker build -t nemochonk-flash-422b-r9700-radiance:v1.0.0 .
```

---

## Credits

- Upstream inference engine: [StillDeadcode/radiance](https://codeberg.org/StillDeadcode/radiance)
- Derisked model weights: [Blackfrost-Research/NemoChonk-Flash-422B-A24B-Derisked](https://huggingface.co/Blackfrost-Research/NemoChonk-Flash-422B-A24B-Derisked)
- Base model architecture & reference parameters: [mistralai/NemoChonk-Flash-422B-A24B-Preview](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview)
- Parity optimizations & Hermes hardening: [`drwolfen/ling-3.2-flash-r9700-radiance`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance) (`v3.4.0`)
