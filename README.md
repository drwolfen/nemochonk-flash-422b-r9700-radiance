# nemochonk-flash-422b-r9700-radiance

[![Release](https://img.shields.io/badge/release-v2.0.0-brightgreen.svg)](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/releases/tag/v2.0.0)
[![Model](https://img.shields.io/badge/HuggingFace-NemoChonk--Flash--422B--Derisked-yellow.svg)](https://huggingface.co/Blackfrost-Research/NemoChonk-Flash-422B-A24B-Derisked)
[![Docker](https://img.shields.io/badge/ghcr.io-nemochonk--flash--422b--r9700--radiance:v2.0.0-blue.svg)](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/pkgs/container/nemochonk-flash-422b-r9700-radiance)
[![License](https://img.shields.io/badge/license-Apache--2.0-orange.svg)](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/blob/v2.0.0/LICENSE)

> [!IMPORTANT]
> **Release `v2.0.0` — `+17.7% to +28.3%` Cold Prefill (`1,873.4 tok/s` @ `130K`), `-21.2%` Warm Agentic TTFT (`5.81s`), `123.86s` 8-Turn Wall Time (`2.41×` vs Stock), `52.76 tok/s` `c=2` (`4.11×`), `35.30 tok/s` `114.5K` Warm (`4.33×`):**
> - **Zero-Spill `moe_mxfp4_run_k512_kernel<7>` (`K=3584, N<=1536`):** LUT-free MXFP4 decode run kernel (`NR=1,2`, `CT=4/2`, `ScratchSize=0`, `SGPRs Spill=0`, `VGPRs Spill=0`, `Occupancy=8`), beating off on `dec`, `p2k5`, and `p33k`.
> - **`WRows=4` Skylake-SP `CPU-TAIL` (`RADIANCE_CPUTAIL_WROWS4_MAX_NG=128`):** Fixes silent `WRows=2` fallback on `ng_e=48` / `ng_f=112`; `964.7 / 949.3 us/layer`, `rel_l2 2.297e-04 / 2.332e-04`, `0` merge timeouts.
> - **`32K/16K` Spanned Prefill + `MOE_PASS_ROWS=4096` + `STAGER_MAX_FRAC=85`:** Drives `130K` cold prefill `86.11s → 69.44s` (`+24.0%`), `67K` `1,364.7 → 1,751.1 tok/s` (`+28.3%`), and warm Hermes TTFT `7.38s → 5.81s` (`-21.2%`).
> - **15-Crate Rust Workspace (`44` Rust-Backed Files):** `librad_rust.a` passes `cargo test --offline --workspace --release` (`-D warnings`) and `audit_cpu_isa.py --mode portable` (`0` violations).
> - **Upstream Radiance PRs:** `#1710` coded 2-rank AR (active on all 4 collectives), `#1702` LUT-free MXFP4 `K=2048`, `#1703`, `#1705`, `#1716`, `#1730`, `#1731`.
> - **Verified Quality & Stability:** **`235/235` CTests** (incl. `chain_scalar_audit`), **`666/666` `r4d_selftest`** (`0` failures), **`3/3` Hermes stress**, **`2/2` tools**, `9/10` IQ, `3/4` cyber (`0` refusals).

Production Radiance fork serving **[Blackfrost-Research/NemoChonk-Flash-422B-A24B-Derisked](https://huggingface.co/Blackfrost-Research/NemoChonk-Flash-422B-A24B-Derisked)** (informed by [mistralai/NemoChonk-Flash-422B-A24B-Preview](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview)) in `RAD2` format (`IQ8R` trunk/head + native OCP-`MXFP4` experts + `BF16` vision, `226.72 GiB`) on **Dual AMD Radeon AI PRO R9700 (`gfx1201`, `2 × 31.86 GiB` VRAM, `235 W` / `-70 mV`, TP=2)** + **Dual Intel Xeon Platinum 8160 (`48C/96T`, `754.5 GiB` DDR4, Dual-NUMA THP, AVX-512BW/F, no VNNI/BF16)**.

Forked from [StillDeadcode/radiance](https://codeberg.org/StillDeadcode/radiance) (`v2.13.0`) and brought to full parity with [`drwolfen/ling-3.2-flash-r9700-radiance` `v3.4.0`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance).

---

### Links

- [Changelog](CHANGELOG.md)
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

| Metric | Stock (`v2.13.0`) | `v1.1.0` (Pass 4) | `v2.0.0-p1` (`16K`) | **`v2.0.0` (`32K`)** | vs `v1.1.0` / vs Stock |
|---|---:|---:|---:|---:|---:|
| Cold prefill `1.1K` (`tok/s`) | — | 209.5 | 223.8 | **218.7** (`5.14s`) | `+4.4%` |
| Cold prefill `8.4K` (`tok/s`) | — | 798.3 | 795.2 | **969.4** (`8.67s`) | **`+21.4%`** |
| Cold prefill `19.6K` (`tok/s`) | — | 1,084.3 | 1,049.2 | **1,288.3** (`15.20s`) | **`+18.8%`** |
| Cold prefill `33.9K` (`tok/s`) | — | 1,347.7 | 1,343.4 | **1,585.6** (`21.37s`) | **`+17.7%`** |
| Cold prefill `67.7K` (`tok/s`) | — | 1,364.7 | 1,440.1 | **1,751.1** (`38.65s`) | **`+28.3%`** |
| Cold prefill `130.1K` (`tok/s`) | — | 1,510.6 | 1,510.4 | **1,873.4** (`69.44s`) | **`+24.0%`** |
| `c=1` warm median (`tok/s`) | 11.75 | 50.15 | 49.21 | **46.47** | `3.95×` vs stock |
| `c=1` peak (`tok/s`) | 14.30 | 50.56 | 51.78 | **47.93** | `3.35×` vs stock |
| `c=2` aggregate (`tok/s`) | 12.84 | 52.25 | 49.11 | **52.76** | **`+1.0%` / `4.11×`** |
| `114.5K` warm (`tok/s`) | 8.16 | 34.17 | 32.71 | **35.30** | **`+3.3%` / `4.33×`** |
| Agentic 8-turn wall (`s`) | 298.72 | 140.73 | — | **123.86** | **`-12.0%` / `2.41×`** |
| Agentic cold T0 TTFT (`s`) | — | 40.99 | — | **34.56** | **`-15.7%`** |
| Agentic warm TTFT med (`s`) | — | 7.38 | 5.65 | **5.81** | **`-21.2%`** |
| Agentic warm decode med / pk (`tok/s`) | 11.55 / 13.37 | 43.78 / 46.15 | 45.75 / 51.38 | **43.93 / 52.55** | **`+13.9%` peak** |
| Vision PNG / SVG (`s`) | 8.27 / 9.56 | 4.44 / 4.92 | — | **5.23 / 5.84** | ok |
| IQ / Cyber (refused) / Stress | 10/10 · 1/4 (0) | 9/10 · 4/4 (0) · 3/3 | 9/10 · 3/4 (0) | 9/10† · 3/4‡ (0) · **3/3** | Green |

> † `linux_cmd` hit the 4096-token reasoning cap. ‡ `sigma_yara_ps` returned empty content at `88.88s` (`0` refusals).
> `16K` alternative (`max-num-batched-tokens: 16384`, `checkpoint-interval: 8192`, `RADIANCE_ML5_MOE_PASS_ROWS=8192`) keeps `6.08 GiB` permanently pinned experts and `<=99°C` peak junction temps.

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
    reasoning-effort: high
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
    prefix-cache-save: /models/pcache-nemochonk-v200.bin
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
  -e RADIANCE_ML5_SHEXP_OVERLAP=1 \
  -e RADIANCE_STAGER_MAX_FRAC=85 \
  -e RADIANCE_MOE_SHORT_K_WIDE_N=1024 \
  -e RADIANCE_MOE_RUN_K3584=1 \
  -e RADIANCE_CPUTAIL_WROWS4_MAX_NG=128 \
  -p 8000:8000 \
  -v /path/to/NemoChonk-Flash-422B-Derisked-rad:/models \
  ghcr.io/drwolfen/nemochonk-flash-422b-r9700-radiance:v2.0.0 \
  --config /models/radiance.yaml
```

### 3. Build from Source
```bash
git clone https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance.git
cd nemochonk-flash-422b-r9700-radiance
docker build --build-arg TEST_CPU_BUDGET_SCALE=3 --build-arg TEST_JOBS=16 -t nemochonk-flash-422b-r9700-radiance:v2.0.0 .
```

---

## Credits

- Upstream inference engine: [StillDeadcode/radiance](https://codeberg.org/StillDeadcode/radiance)
- Derisked model weights: [Blackfrost-Research/NemoChonk-Flash-422B-A24B-Derisked](https://huggingface.co/Blackfrost-Research/NemoChonk-Flash-422B-A24B-Derisked)
- Base model architecture & reference parameters: [mistralai/NemoChonk-Flash-422B-A24B-Preview](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview)
- Parity optimizations & Hermes hardening: [`drwolfen/ling-3.2-flash-r9700-radiance`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance) (`v3.4.0`)
