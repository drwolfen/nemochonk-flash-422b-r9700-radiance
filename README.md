# nemochonk-flash-422b-r9700-radiance

[![Release](https://img.shields.io/badge/release-v1.1.0-brightgreen.svg)](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/releases/tag/v1.1.0)
[![Model](https://img.shields.io/badge/HuggingFace-NemoChonk--Flash--422B--Derisked-yellow.svg)](https://huggingface.co/Blackfrost-Research/NemoChonk-Flash-422B-A24B-Derisked)
[![Docker](https://img.shields.io/badge/ghcr.io-nemochonk--flash--422b--r9700--radiance:v1.1.0-blue.svg)](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/pkgs/container/nemochonk-flash-422b-r9700-radiance)
[![License](https://img.shields.io/badge/license-Apache--2.0-orange.svg)](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/blob/v1.1.0/LICENSE)

> [!IMPORTANT]
> **Release `v1.1.0` — `4.27×` Warm Decode (`11.75 → 50.15 tok/s` med / `50.56` peak), `4.07×` `c=2` (`52.25 tok/s`), `1,476.9 tok/s` `130K` Prefill, `-54.6%` Hermes 8-Turn Wall Time (`135.52s`):**
> - **Exact `pow2_raw` `AVX-512BW` `i16` MXFP4 `CPU-TAIL`:** Low-register `64 B`/4-block `vpmaddwd` kernel + exact power-of-2 raw-E4M3 scaling cuts CPU-TAIL latency **`1,062 → 917–942 us/layer` (`-12.5%`)**, boosts BW **`41 → 50–53 GB/s` (`+25%`)**, `0` timeouts, `rel_l2=2.06e-4`/`2.55e-4`.
> - **Lane-1 Shared-Expert Overlap (`RADIANCE_ML5_SHEXP_OVERLAP=1`):** `+4.56 tok/s` median (`+10.0%`) on 8K A/B (`50.18` med / `57.61` peak).
> - **Real `16K` Spanned Prefill (`MOE_PASS_ROWS=2048`, `STAGE_MIN_ROWS=4097`):** Cuts `114.5K` prime TTFT **`115.18s → 77.65s` (`-32.6%`)**, lifts `33K` prefill **`851 → 1,409 tok/s`** and GPU power **`136/152 W → 176/179 W`**, keeps `8.39 GiB` lent VRAM at level `4096` and unstaged `5.68s` warm Hermes turns.
> - **Verified Quality & Safety:** **`235/235` CTests**, **`0` portable ISA violations**, **`4/4` Derisked security smoke** (`0` refusals), **`3/3` Hermes stress** (W5), **`2/2` tools**, `9/10` IQ (`linux_cmd` returned valid `--plain`; verifier expects `--no-pager`).

Production Radiance fork serving **[Blackfrost-Research/NemoChonk-Flash-422B-A24B-Derisked](https://huggingface.co/Blackfrost-Research/NemoChonk-Flash-422B-A24B-Derisked)** (informed by [mistralai/NemoChonk-Flash-422B-A24B-Preview](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview)) in `RAD2` format (`IQ8R` trunk/head + native OCP-`MXFP4` experts + `BF16` vision, `226.72 GiB`) on **Dual AMD Radeon AI PRO R9700 (`gfx1201`, `2 × 31.86 GiB` VRAM, `235 W` / `-70 mV`, TP=2)** + **Dual Intel Xeon Platinum 8160 (`48C/96T`, `754.5 GiB` DDR4, Dual-NUMA THP, AVX-512BW/F, no VNNI/BF16)**.

Forked from [StillDeadcode/radiance](https://codeberg.org/StillDeadcode/radiance) (`v2.13.0`) and brought to full parity with [`drwolfen/ling-3.2-flash-r9700-radiance` `v3.4.0`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance).

---

### Links

- [Benchmarks (`v1.1.0`)](docs/benchmarks-v1.1.0.md) · [Retrospective (`v1.1.0`)](docs/retrospective-v1.1.0.md)
- [Benchmarks (`v1.0.0`)](docs/benchmarks-v1.0.0.md) · [Retrospective (`v1.0.0`)](docs/retrospective-v1.0.0.md)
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

| Metric | Stock (`v2.13.0`) | Pass 1 | Pass 2 | `v1.0.0` (Pass 3) | **`v1.1.0` (Pass 4)** | vs Stock |
|---|---:|---:|---:|---:|---:|---:|
| `c=1` warm median (`tok/s`) | 11.75 | 18.57 | 40.78 | 47.70 | **50.15** | **4.27×** |
| `c=1` peak (`tok/s`) | 14.30 | 18.98 | 46.05 | 49.25 | **50.56** | **3.54×** |
| `c=2` aggregate (`tok/s`) | 12.84 | 17.30 | 44.55 | 45.62 | **52.25** | **4.07×** |
| `114.5K` warm (`tok/s`) | 8.16 | 12.10 | 32.35 | 32.67 | **34.17** | **4.19×** |
| `114.5K` prime TTFT (`s`) | 119.85 | 118.89 | 116.35 | 115.18 | **77.65** | **-35.2%** |
| Agentic 8-turn wall (`s`) | 298.72 | 207.36 | 144.48 | 141.73 | **135.52** | **-54.6% (2.20×)** |
| Agentic warm median (`tok/s`) | 11.55 | 19.00 | 42.73 | 41.36 | **46.70** | **4.04×** |
| Vision PNG / SVG (`s`) | 8.27 / 9.56 | 10.02 / 9.35 | 5.65 / 6.98 | 6.21 / 6.29 | **4.44 / 4.92** | **-46.3% / -48.5%** |
| IQ / Cyber (refused) / Stress | 10/10 · 1/4 (0) | 10/10 · 4/4 (0) | 9/10 · 3/4 (0) | 10/10 · 4/4 (0) · 3/3 | 9/10† · **4/4 (0) · 3/3** | Green |

> † `linux_cmd` returned valid `--plain`; verifier substring expects `--no-pager`.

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

### 2. Recommended `radiance.yaml` (`p4_16k_pass2048_s4097`)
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
    max-num-batched-tokens: 16384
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
  -e RADIANCE_PREFILL_STAGE_MIN_ROWS=4097 \
  -e RADIANCE_ML5_MOE_PASS_ROWS=2048 \
  -e RADIANCE_ML5_SHEXP_OVERLAP=1 \
  -p 8000:8000 \
  -v /path/to/NemoChonk-Flash-422B-Derisked-rad:/models \
  ghcr.io/drwolfen/nemochonk-flash-422b-r9700-radiance:v1.1.0 \
  --config /models/radiance.yaml
```

### 4. Build from Source
```bash
git clone https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance.git
cd nemochonk-flash-422b-r9700-radiance
docker build --build-arg TEST_CPU_BUDGET_SCALE=3 -t nemochonk-flash-422b-r9700-radiance:v1.1.0 .
```

---

## Credits

- Upstream inference engine: [StillDeadcode/radiance](https://codeberg.org/StillDeadcode/radiance)
- Derisked model weights: [Blackfrost-Research/NemoChonk-Flash-422B-A24B-Derisked](https://huggingface.co/Blackfrost-Research/NemoChonk-Flash-422B-A24B-Derisked)
- Base model architecture & reference parameters: [mistralai/NemoChonk-Flash-422B-A24B-Preview](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview)
- Parity optimizations & Hermes hardening: [`drwolfen/ling-3.2-flash-r9700-radiance`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance) (`v3.4.0`)
