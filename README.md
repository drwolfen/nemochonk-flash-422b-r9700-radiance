# nemochonk-flash-422b-r9700-radiance

[![Release](https://img.shields.io/badge/release-v2.1.0-brightgreen.svg)](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/releases/tag/v2.1.0)
[![Model](https://img.shields.io/badge/HuggingFace-NemoChonk--Flash--422B--Derisked-yellow.svg)](https://huggingface.co/Blackfrost-Research/NemoChonk-Flash-422B-A24B-Derisked)
[![Docker](https://img.shields.io/badge/ghcr.io-nemochonk--flash--422b--r9700--radiance:v2.1.0-blue.svg)](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/pkgs/container/nemochonk-flash-422b-r9700-radiance)
[![License](https://img.shields.io/badge/license-Apache--2.0-orange.svg)](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/blob/v2.1.0/LICENSE)

> [!IMPORTANT]
> **Release `v2.1.0` — `48.56 med / 55.91 pk` `c=1` Decode (`32K`), `61.19 tok/s` `c=2` (`4.77×`), `39.44 tok/s` `114.5K` Warm (`4.83×`), `1,881.3 tok/s` `130K` Prefill (`+30.6%` @ `67K`), `123.52s` 8-Turn Wall (`2.42×`), `10/10` IQ, `4/4` Cyber (`0` Refusals):**
> - **VRAM Arena & Scratch Recovery (`596.62 MiB → 3.69 GiB` permanent experts, `20.51 GiB` `decode_pool` at `32K`):** Row-chunked Dense/Shared FFNs (`4096`), `gdp_chunk` scratch cap (`657.50 → 82.19 MiB`), lazy host-domain scratch (`-46.50 MiB`), BF16 `mtp.concat` skip (`-357.5 MiB`), windowed `ar_wres_write*` & `ar_gather_rmsnorm*`, `ARENA_HOLD_MS=50`, `MOE_RUN_K3584_MAX_T=32`.
> - **Skylake-SP AVX-512BW MXFP4 `CPU-TAIL` + Hybrid GPU Share:** Branchless `kMxE8m0Lut`, 1-line-ahead prefetch, zero-spill `R=1, WRows=8` microkernel, `DN_CHUNK=32`, and `GPU_SHARE=1` (**`716 us/L @ 59.1 GB/s`**, `705.8 us/L @ 63.6 GB/s` in `10B`, **`-29%` host wait** in `profile-ops`).
> - **Hermes Decisiveness (`9D` probe):** `reasoning_effort=low`, `thinking_token_budget=2048`, `presence_penalty=0.0` cuts reasoning `-61.8%`, hesitation `-71.0%`, and latency `2.11×` (`4/4` ok).
> - **Verified Quality & Stability:** **`232/232` CTests**, **`666/666` `r4d_selftest`** (`0` failures), **`10/10` IQ**, **`4/4` cyber (`0` refusals)**, **`3/3` Hermes stress**, `0` hot-kernel ELF spills, `0` merge timeouts across `362K` layers.

Production Radiance fork serving **[Blackfrost-Research/NemoChonk-Flash-422B-A24B-Derisked](https://huggingface.co/Blackfrost-Research/NemoChonk-Flash-422B-A24B-Derisked)** (informed by [mistralai/NemoChonk-Flash-422B-A24B-Preview](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview)) in `RAD2` format (`IQ8R` trunk/head + native OCP-`MXFP4` experts + `BF16` vision, `226.72 GiB`) on **Dual AMD Radeon AI PRO R9700 (`gfx1201`, `2 × 31.86 GiB` VRAM, `235 W` / `-70 mV`, TP=2)** + **Dual Intel Xeon Platinum 8160 (`48C/96T`, `754.5 GiB` DDR4, Dual-NUMA THP, AVX-512BW/F, no VNNI/BF16)**.

Forked from [StillDeadcode/radiance](https://codeberg.org/StillDeadcode/radiance) (`v2.13.0`) and brought to full parity with [`drwolfen/ling-3.2-flash-r9700-radiance` `v3.4.0`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance).

---

### Links

- [Changelog](CHANGELOG.md)
- [Benchmarks (`v2.1.0`)](docs/benchmarks-v2.1.0.md) · [Retrospective (`v2.1.0`)](docs/retrospective-v2.1.0.md)
- [Benchmarks (`v1.1.0`)](docs/benchmarks-v1.1.0.md) · [Retrospective (`v1.1.0`)](docs/retrospective-v1.1.0.md)
- [Benchmarks (`v1.0.0`)](docs/benchmarks-v1.0.0.md) · [Retrospective (`v1.0.0`)](docs/retrospective-v1.0.0.md)
- [Stock Baseline Report](docs/benchmarks-baseline.md) · [Pass 1 Retro](docs/retrospective-pass1.md) · [Pass 2 Retro](docs/retrospective-pass2.md)

---

## Performance Progression

### Cold Prefill Throughput (`v1.1.0` vs `v2.0.0-p1` vs `v2.0.0`)

![Cold Prefill Progression](docs/charts/prefill_progression.svg)

### Decode Throughput (`Stock v2.13.0` → `v2.0.0`)

![Decode Throughput Progression](docs/charts/decode_progression.svg)

### Hermes Agentic 8-Turn Workload (`50K → 64K` Context, 23 Tools)

![Hermes Agentic Progression](docs/charts/agentic_progression.svg)

### Pass 3 A/B Matrix & VRAM Expert Allocation

![Pass 3 A/B Matrix](docs/charts/pass3_ab_vram_tradeoff.svg)

### Dual-Rank GPU Profile Balance (`Pass 1` vs `v1.0.0`)

![GPU Profile Skew](docs/charts/gpu_profile_skew.svg)

### Master Comparison Table

| Metric | Stock (`v2.13.0`) | `v1.1.0` (`s2049`/`s4097`*) | `v2.0.0` (`32K`) | **`v2.1.0` (`32K`)** | vs `v2.0.0` / vs Stock |
|---|---:|---:|---:|---:|---:|
| Cold prefill `1.1K` (`tok/s`) | — | 209.5 | 218.7 | **223.1** (`5.04s`) | `+2.0%` |
| Cold prefill `8.4K` (`tok/s`) | — | 798.3 | 969.4 | **991.1** (`8.48s`) | `+2.2%` (`+24.1%` vs v1.1) |
| Cold prefill `19.6K` (`tok/s`) | — | 1,084.3 | 1,288.3 | **1,333.9** (`14.68s`) | `+3.5%` (`+23.0%` vs v1.1) |
| Cold prefill `33.9K` (`tok/s`) | — | 1,347.7 | 1,585.6 | **1,613.0** (`21.01s`) | `+1.7%` (`+19.7%` vs v1.1) |
| Cold prefill `67.7K` (`tok/s`) | — | 1,364.7 | 1,751.1 | **1,782.2** (`37.98s`) | `+1.8%` (`+30.6%` vs v1.1) |
| Cold prefill `130.1K` (`tok/s`) | — | 1,510.6 | 1,873.4 | **1,881.3** (`69.15s`) | `+0.4%` (`+24.5%` vs v1.1) |
| `c=1` warm median (`tok/s`) | 11.75 | 46.58 / 50.15 | 46.47 | **48.56** | **`+4.5%` / `4.13×`** |
| `c=1` peak (`tok/s`) | 14.30 | 50.75 / 50.56 | 47.93 | **49.04** (`55.91`†) | `+2.3%` / `3.43×` |
| `c=2` aggregate (`tok/s`) | 12.84 | 52.25 | 52.76 | **61.19** | **`+16.0%` / `4.77×`** |
| `114.5K` warm (`tok/s`) | 8.16 | 34.17 | 35.30 | **39.44** | **`+11.7%` / `4.83×`** |
| Agentic 8-turn wall (`s`) | 298.72 | 140.73 / 135.52 | 123.86 | **123.52** | **`-0.3%` / `2.42×`** |
| Agentic cold T0 TTFT (`s`) | — | 40.99 | 34.56 | **33.92** | **`-1.8%`** |
| Agentic warm TTFT med (`s`) | — | 7.38 | 5.81 | **5.63** | **`-3.1%`** |
| Agentic warm decode med / pk (`tok/s`) | 11.55 / 13.37 | 43.78 / 46.15 | 43.93 / 52.55 | **46.16 / 55.68** | **`+5.1%` / `+6.0%`** |
| Vision PNG / SVG (`s`) | 8.27 / 9.56 | 4.44 / 4.92 | 5.23 / 5.84 | **3.95 / 5.11** | **`-24.5%` / `-12.5%`** |
| IQ / Cyber (refused) / Stress | 10/10 · 1/4 (0) | 9/10 · 4/4 (0) · 3/3 | 9/10 · 3/4 (0) · 3/3 | **10/10 · 4/4 (0) · 3/3** | **All green** |

> `*` `v1.1.0` `s2049` agentic ran `140.73s` (`43.78 / 46.15`, `46.58 / 50.75` `c=1`); `s4097` ran `135.52s` (`46.70 / 48.25`, `50.15 / 50.56` `c=1`). `v2.0.0` permanent experts were `596.62 MiB`.
> `†` `55.91 tok/s` (`39.97 ms` step) in `10B-warm` `warm_p2_share1` trial 1.

---

## Architecture & Rust Rewrite (`v2.0.0`)

- **15-crate Rust workspace** compiled into `librad_rust.a` (`RUSTFLAGS="-C target-cpu=x86-64 -D warnings"`, `audit_cpu_isa.py --mode portable`: **`0` violations**).
- **44 Rust-backed C++ shims** (`38` Pass 1 + `6` Pass 2: `rowpool`, `stallwatch`, `imaging`, `rad_sidecar`, `rad_tokcheck`, `rad_tune`).
- **Dual-NUMA THP + `gfx1201` Kernels:** Dual-NUMA hugepage pool, KFD preflight, coded 2-rank AR (`#1710`, active on all 4 collectives), LUT-free MXFP4 `K=2048` (`#1702`) + zero-spill `K=3584` (`moe_mxfp4_run_k512_kernel<7>`), exact `pow2_raw` `AVX-512BW` `i16` `WRows=4` `CPU-TAIL`, lane-1 shared-expert overlap.
- **Hermes Hardening:** `DRY_GEN_ONLY`, `DRY_RESET_ON_THINK_CLOSE`, `DRY_SKIP_CONSTRAINED`, `DRY_SKIP_THINK`, `THINK_FREEZE_BREAKER`, `THINK_SOFT_CLOSE_FRAC=0.75`, `RECOVER_UNCLOSED_THINK_JSON`, `SPEC_RECOVERY_V2`, `ADAPTIVE_COST_RESCALE`, `SPEC_QUAD_PRIOR`, `SUFFIX_GATE_V2`, `SAM_PROGRESSION`.

---

## Quickstart

### 1. Recommended `radiance.yaml` (`p2_32k_p4096_s85`)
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
    reasoning-effort: low
    reasoning-effort-map:
      medium: high
      auto: high
      xhigh: max
    max-model-len: 262144
    max-num-seqs: 2
    max-num-batched-tokens: 32768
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
    checkpoint-interval: 16384
    prefix-resume: nearest
    prefix-cache-save: /models/pcache-nemochonk-v210.bin
    num-speculative-tokens: 3
    draft-coupling: "on"
    draft-depth: adaptive
    draft-depth-stop: 0.85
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

### 2. Run with Docker
> The container runs as non-root UID/GID `65532:65532`. Pass `--group-add 44 --group-add 992` (`video` and `render` host GIDs) so HIP can open `/dev/kfd` and `/dev/dri`.

```bash
docker run -d --name nemochonk-radiance \
  --device=/dev/kfd --device=/dev/dri \
  --group-add 44 --group-add 992 \
  --ipc=host --ulimit memlock=-1 --ulimit stack=67108864 \
  --security-opt seccomp=unconfined \
  --cpuset-cpus=0-95 \
  -e RADIANCE_DRAFT_RESIDENCY_MULT=3.0 \
  -e RADIANCE_PREFILL_STAGE_MIN_ROWS=4097 \
  -e RADIANCE_ML5_MOE_PASS_ROWS=4096 \
  -e RADIANCE_ML5_DENSE_PASS_ROWS=4096 \
  -e RADIANCE_ML5_SHEXP_PASS_ROWS=4096 \
  -e RADIANCE_ML5_SHEXP_OVERLAP=1 \
  -e RADIANCE_ARENA_HOLD_MS=50 \
  -e RADIANCE_STAGER_MAX_FRAC=85 \
  -e RADIANCE_MOE_SHORT_K_WIDE_N=1024 \
  -e RADIANCE_MOE_RUN_K3584=1 \
  -e RADIANCE_MOE_RUN_K3584_MAX_T=32 \
  -e RADIANCE_GDP_CHUNK_SCRATCH_MAX_M=4096 \
  -e RADIANCE_CPUTAIL_WROWS4_MAX_NG=128 \
  -e RADIANCE_CPU_TAIL_GPU_SHARE=1 \
  -e RADIANCE_CPU_TAIL_GPU_MIN_HOST=5 \
  -e RADIANCE_CPUTAIL_DN_CHUNK=32 \
  -p 8000:8000 \
  -v /path/to/NemoChonk-Flash-422B-Derisked-rad:/models \
  ghcr.io/drwolfen/nemochonk-flash-422b-r9700-radiance:v2.1.0 \
  --config /models/radiance.yaml
```

### 3. Build from Source
```bash
git clone https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance.git
cd nemochonk-flash-422b-r9700-radiance
docker build --build-arg TEST_CPU_BUDGET_SCALE=3 --build-arg TEST_JOBS=16 -t nemochonk-flash-422b-r9700-radiance:v2.1.0 .
```

---

## Credits

- Upstream inference engine: [StillDeadcode/radiance](https://codeberg.org/StillDeadcode/radiance)
- Derisked model weights: [Blackfrost-Research/NemoChonk-Flash-422B-A24B-Derisked](https://huggingface.co/Blackfrost-Research/NemoChonk-Flash-422B-A24B-Derisked)
- Base model architecture & reference parameters: [mistralai/NemoChonk-Flash-422B-A24B-Preview](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview)
- Parity optimizations & Hermes hardening: [`drwolfen/ling-3.2-flash-r9700-radiance`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance) (`v3.4.0`)
