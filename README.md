# nemochonk-flash-422b-r9700-radiance

[![Release](https://img.shields.io/badge/release-v2.5.0-brightgreen.svg)](CHANGELOG.md#v250---2026-12-29)
[![Verified GPU](https://img.shields.io/badge/verified%20GPU-v2.5.0-brightgreen.svg)](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/releases/tag/v2.5.0)
[![HuggingFace RAD2](https://img.shields.io/badge/HuggingFace-IQ8R%2BMXFP4%20RAD2-yellow.svg)](https://huggingface.co/Muoniolalusta/NemoChonk-Flash-422B-A24B-Derisked-Radiance-IQ8R-MXFP4)
[![Source Model](https://img.shields.io/badge/Base-Blackfrost%20Derisked-orange.svg)](https://huggingface.co/Blackfrost-Research/NemoChonk-Flash-422B-A24B-Derisked)
[![Docker](https://img.shields.io/badge/ghcr.io-nemochonk--flash--422b--r9700--radiance:v2.5.0-blue.svg)](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/pkgs/container/nemochonk-flash-422b-r9700-radiance)
[![License](https://img.shields.io/badge/engine%20license-Apache--2.0-lightgrey.svg)](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/blob/v2.4.0/LICENSE)

> [!IMPORTANT]
> **`v2.5.0` (Branch `feat/v2.5.0-ling33-backports`, [`b423831e`](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/commit/b423831e) — Track-4 GPU Verified):**
> - **Ling-3.3 / Cross-Engine Backports (`P2.5-1`):** Adds proportional thinking cap `RADIANCE_THINK_MAX_FRAC=0.75` (`effective_thinking_budget` C++/Rust parity, baked into `Dockerfile`), `think_frozen` draft-window walk, `!staging_` guard on `Ctx::ct_on()` / `ct_post()`, `GbnfProgram::kMaxMasks=4096` + `allow_trigger` lazy grammar trigger deferral inside `<think>`, and generalized `(e.modalities & RAD_MM_IMAGE) != 0` / `seg_at[0] >= 0` `VisionCache` (`QwenVL` round-trip tested).
> - **Offline Test Suite (`b423831e`):** **`8/8` CTests** (incl. `runtime_test`, `engine_base_refill_test`, `gbnf_test`, `sample_test`, `vision_cache_test`) and **`243/243` Rust tests** passed.
> - **Build Context Optimization ([`5bf080c7`](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/commit/5bf080c7)):** `.dockerignore` excludes docs, charts, logs, and chart scripts from the Docker build context.
> - **Track-4 Live Dual-R9700 GPU Verified (`v2.5.0`):** Boot `72.2 s` (`30.72 GiB`/card, `38,505` pcache entries / `616,080` tok loaded in `18.8 s`, `786,512` KV tok), `c=1` median **`65.95 tok/s`** (`66.25 pk`), **`c=2` agg `84.58 tok/s` (`+5.8%` vs `v2.4.0` `79.97`, `96.77 tok/s` sum stream)**, `21.1K` cold prefill **`1,937.5 tok/s` (`0.211 s` warm, `21,056` cached)**, Vision `1.70 / 0.86 s` (`I vision cache reused 2 image(s), 4474304 bytes retained`, **`0` `swscaler`**), `THINK_MAX_FRAC=0.75` (`386/512` tok, `656` non-empty content chars), and `KFD=0`. (Always-on `[THINK]` consumed the `max_tokens=32` 1-shot needle budget in `bench_track4.py`; full `v2.4.0` baselines remain in the table below.)

> [!NOTE]
> **Verified GPU Baseline `v2.4.0` — `66.10 med / 66.76 pk` (`68.65 / 69.13` probe) `c=1` Decode (`5.63×`), `79.97 tok/s` `c=2` (`6.23×`), `56.27 tok/s` `114.5K` Warm (`6.90×`, `+23.2%`), `1,808.8` `4.0K` (`3.09×`) / `2,044.5` `6.0K` (`2.46×`) / `2,046.5` `33.9K` (`+9.1%`) / `2,131.7` `67.7K` (`+10.7%`) / `2,148.8` `130.1K` (`+12.0%`) Prefill, `78.76s` 8-Turn Agentic Wall (`3.79×`, `57.82 med / 64.51 pk` Warm Decode), `549.2/550.5 us/L` `CPU-TAIL` (`1.3 us` skew, `0` timeouts), `88.22 ms/step` `profile-ops` (`-11.2%`, wait `-35.6%`), `6.91 GiB/card` Permanent Experts (`+2.05 GiB`), `10/10` IQ, `4/4` Cyber (`high` & `low`, `0` Refusals):**
> - **`8192`-Row `CPU-TAIL` & Dynamic Makespan Balancer (`P2.4-1`):** Raised `kCtMaxRows`/`kCtMaxSlots` `4096→8192` and `kCtMaxPostSlots` `40960→81920` (chunked `ct_post_k` `29,460 B` LDS, `0` spills; `d_maps` VRAM bitmap), with `ct_balance_pick_k` (`CT_BAL_MIN_ROWS=16`, `v_row_p64=0.07f`). Crushed `4.0K`/`6.0K` (`3.09×`/`2.46×`), cut `3.2K` `ar_wres` **`9.25×–9.61×`**, and lifted `33.9K–130.1K` **`+9.1%..+12.0%`** to **`2,148.8 tok/s`**.
> - **Early Routed MoE Prep & Narrow-Only Shared-Expert Overlap (`P2.4-2`):** `RADIANCE_ML5_EARLY_ROUTED_PREP=1` wakes `CPU-TAIL` on Lane 0 before `gdp`/`sdsa` (beating `ERP=2` by `+4.91 tok/s` under `GPU_MAX_HW_QUEUES=1`), paired with `SHEXP_OVERLAP=2` (`T <= 64`): `profile-ops` wait **`53.47 → 34.45 ms/step` (`-35.6%`)**, `c=1` **`+13.9%`**, `c=2` **`+20.2%`**.
> - **`+2.05 GiB/card` Free VRAM Reclamation (`P2.4-3`):** `Sdsa::kScoreMaxBytes 256→64 MiB`, `MM_PLANE_MAX_ROWS=4096`, `ARENA_MIN_LEVEL=256`, `GDP_PASS_ROWS=4096` zero-sync chunking, `PASS_ROWS=8192`, `STAGE_MIN_ROWS=8193` cut `already held` **`1.07 GiB → 552.94 MiB`** and `arena` **`7.84 → 6.74 GiB`**, raising permanent experts **`4.86 → 6.91 GiB/card`** (`22.64 GiB` decode cap, `+5.53 GiB` at `4097..8192`).
> - **Fused Wave32 Sigmoid Router, `AR_WRES_REG_MAX_N=8192` & Pass 2 Guardrails (`P2.4-4`–`P2.4-6`):** Single-launch `router_sigmoid_gemm_topk_scatter` (`-34.6%` router GPU time), bit-exact register-resident `n=5632` `ar_wres_i8g`, `HEAT_DRAFT_MULT=1.0` (`114.5K +23.2%`), live `DigitVocabTable` (`92.1–102.7 tok/s` suffix decode), and Rust `rad-mem`/`rad-place` parity.
> - **Full Verification:** **`232/232` CTests**, **`0` `audit_cpu_isa.py` violations**, **`0` new/increased ELF spills**, **`CPU_TAIL_CHECK=1` (`8K`, `107,164` rows/rank, `0` timeouts)**, **`10/10` IQ**, **`4/4` cyber (`high` & `low`, `0` refusals)**, **`2/2` tools**, **`3/3` Hermes stress**, **`bit_identical=true`** (isolated Step-1 probe).

Production Radiance fork serving **[Blackfrost-Research/NemoChonk-Flash-422B-A24B-Derisked](https://huggingface.co/Blackfrost-Research/NemoChonk-Flash-422B-A24B-Derisked)** (derived from [mistralai/NemoChonk-Flash-422B-A24B-Preview](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview), `MistralLarge5ForConditionalGeneration`: `422.1B` total / `24.1B` active, `512` routed experts across `37` MoE layers, `3`-token MTP, `BF16` Pixtral vision, `262K` serving ctx) in `RAD2` format (`IQ8R` trunk/head + untouched native OCP-`MXFP4` experts + `BF16` vision, **`226.72 GiB`**) on **Dual AMD Radeon AI PRO R9700 (`gfx1201`, RDNA 4, `2 × 31.86 GiB` VRAM, `235 W` / `-70 mV`, TP=2)** + **Dual Intel Xeon Platinum 8160 (`48C/96T`, `754.5 GiB` DDR4, Dual-NUMA `2 MiB` THP, AVX-512BW/F, no VNNI/BF16)**.

Forked from [StillDeadcode/radiance](https://codeberg.org/StillDeadcode/radiance) (`v2.13.0`), brought to full parity with [`drwolfen/ling-3.2-flash-r9700-radiance`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance) (`v3.4.0`), and informed by [`drwolfen/deepseek-v4.1-flash-r9700-affinity`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity).

---

### Model Weights, Releases, Tags & Documentation Links

- **Pre-Converted `RAD2` Model Weights (Hugging Face):** [**`Muoniolalusta/NemoChonk-Flash-422B-A24B-Derisked-Radiance-IQ8R-MXFP4`**](https://huggingface.co/Muoniolalusta/NemoChonk-Flash-422B-A24B-Derisked-Radiance-IQ8R-MXFP4) (`nemochonk-flash-derisked-iq8r-mxfp4.rad`, **`226.72 GiB` / `243,440,496,640 B`** across `6` split parts + `SHA256SUMS` + `SHA256SUMS.parts` + `radiance.yaml` + `nemochonk-draft-vocab.txt` + `nemochonk-expert-profile.json` + `LICENSE.md`, built via [`data/recipes/nemochonk-flash-tier0-iq8r-mxfp4.recipe`](data/recipes/nemochonk-flash-tier0-iq8r-mxfp4.recipe))
- **Upstream Source Checkpoints:** [`Blackfrost-Research/NemoChonk-Flash-422B-A24B-Derisked`](https://huggingface.co/Blackfrost-Research/NemoChonk-Flash-422B-A24B-Derisked) (`8ab2dd94`) · [`mistralai/NemoChonk-Flash-422B-A24B-Preview`](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview) (`5941d164`)
- **Container Registry (GHCR):** [`ghcr.io/drwolfen/nemochonk-flash-422b-r9700-radiance`](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/pkgs/container/nemochonk-flash-422b-r9700-radiance) — tags: `:v2.5.0` (`:latest`) · `:v2.4.0` (`sha256:2d33bfd0b43cf4675619f48c090bf25ea407da5f19e490cc2669c3aee0dee8c0`) · `:v2.3.0` · `:v2.2.0` · `:v2.1.0` · `:v2.0.0` · `:v1.1.0` · `:v1.0.0`
- **Releases & Git Tags:** [**`v2.5.0`**](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/releases/tag/v2.5.0) (Latest Verified GPU, [`b423831e`](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/commit/b423831e), [`CHANGELOG`](CHANGELOG.md#v250---2026-12-29)) · [**`v2.4.0`**](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/releases/tag/v2.4.0) ([`compare`](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/compare/v2.3.0...v2.4.0)) · [**`v2.3.0`**](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/releases/tag/v2.3.0) ([`compare`](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/compare/v2.2.0...v2.3.0)) · [**`v2.2.0`**](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/releases/tag/v2.2.0) ([`compare`](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/compare/v2.1.0...v2.2.0)) · [**`v2.1.0`**](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/releases/tag/v2.1.0) ([`compare`](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/compare/v2.0.0...v2.1.0)) · [**`v2.0.0`**](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/releases/tag/v2.0.0) ([`compare`](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/compare/v1.1.0...v2.0.0)) · [**`v1.1.0`**](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/releases/tag/v1.1.0) ([`compare`](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/compare/v1.0.0...v1.1.0)) · [**`v1.0.0`**](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/releases/tag/v1.0.0)
- **Reports & Docs:** [**`CHANGELOG.md`**](CHANGELOG.md) · [**`v2.4.0` Benchmarks**](docs/benchmarks-v2.4.0.md) · [**`v2.4.0` Retrospective**](docs/retrospective-v2.4.0.md) · [**`v2.3.0` Benchmarks**](docs/benchmarks-v2.3.0.md) · [**`v2.3.0` Retrospective**](docs/retrospective-v2.3.0.md) · [**`v2.2.0` Benchmarks**](docs/benchmarks-v2.2.0.md) · [**`v2.2.0` Retrospective**](docs/retrospective-v2.2.0.md) · [**`v2.2.0` Plan**](docs/PLAN-v2.2.0.md) · [**`v2.1.0` Benchmarks**](docs/benchmarks-v2.1.0.md) · [**`v2.1.0` Retrospective**](docs/retrospective-v2.1.0.md) · [**`v1.1.0` Benchmarks**](docs/benchmarks-v1.1.0.md) · [**`v1.1.0` Retrospective**](docs/retrospective-v1.1.0.md) · [**`v1.0.0` Benchmarks**](docs/benchmarks-v1.0.0.md) · [**`v1.0.0` Retrospective**](docs/retrospective-v1.0.0.md) · [**Stock Baseline**](docs/benchmarks-baseline.md) · [**Pass 1 Retro**](docs/retrospective-pass1.md) · [**Pass 2 Retro**](docs/retrospective-pass2.md)

#### Engine Version to Model File Compatibility

| Engine Version / Image | Container File (`RAD2`) | SHA-256 (Full Reassembled `.rad`) | Required Companion Files |
|---|---|---|---|
| **`v2.5.0`** *(Track-4 Verified)* · `v2.4.0` · `v2.3.0` · `v2.2.0` · `v2.1.0` · `v2.0.0` · `v1.1.0` · `v1.0.0` | `nemochonk-flash-derisked-iq8r-mxfp4.rad` (`226.72 GiB`) | `6cb2712c48e62a09e87eb10b808938d8e67eaa9d56312ab8c04abcbc334385f4` | `nemochonk-draft-vocab.txt`, `nemochonk-expert-profile.json`, `radiance.yaml` |

#### Anatomy of the Pre-Converted Model Bundle

| Component | Filename & Exact Size | Role |
|---|---|---|
| **Main `RAD2` Container** | `nemochonk-flash-derisked-iq8r-mxfp4.rad` (`243,440,496,640 B` / `226.72 GiB`; `part-00..04` `42,949,672,960 B` + `part-05` `28,692,131,840 B`, SHA-256 `6cb2712c48e62a09e87eb10b808938d8e67eaa9d56312ab8c04abcbc334385f4`) | `39,175` weights (`276` `IQ8R` trunk/head + `38,899` native untouched incl. OCP-`MXFP4` experts, `3`-token MTP, `BF16` Pixtral vision) + embedded `mistrallarge5.jinja` (`8,625 B`) chat template |
| **Draft Head Vocab** | `nemochonk-draft-vocab.txt` (`1,720,082 B`) | `49,152`-row narrowed vocabulary for the MTP speculative draft head |
| **Expert Profile** | `nemochonk-expert-profile.json` (`174,477 B`) | Captured live Zipfian expert-popularity profile (`12,960` decode-hot entries over `93` layers + `1` draft-head layer) |
| **Conversion Recipe** | `nemochonk-flash-tier0-iq8r-mxfp4.recipe` (`2,430 B`) | Exact `rad-convert` precision rules (`w8a8_fwht128`) |
| **Production Config** | `radiance.yaml` | Reference Dual-R9700 `v2.4.0` serving config (`32K/16K`, `384K` (`393216`) ctx recommended [`256K` benchmark baseline], `fp8` KV, `64 GiB` `keep-all` pcache, `256` ckpt slots, `lag=0`, `draft-suffix: on`) |
| **License & Checksums** | `LICENSE.md` (`3,011 B`), `SHA256SUMS.parts` (`684 B`), `SHA256SUMS` (`557 B`) | Verbatim Mistral 5 Ecosystem Open-Weight License & integrity verification |

#### Quantization Summary (`rad-convert` Measured Frobenius Error)

| Tensor Group | Count | Format | Mean Rel. Frobenius Norm | Notes |
|---|---:|---|---:|---|
| `gdp_in`, `attn_qkv`, `attn_output`, `attn_idx_wq_b`, `ffn_{up,down}`, `ffn_latent_in`, `ffn_{up,down}_shexp` | `198` | `i8*u8[1x256]*bf16[1x*]/fwht128` | `6.871e-03 – 6.895e-03` | Rotated 8-bit `IQ8R` (`group=256`) |
| `gdp_out` (`40`), `ffn_latent_out` (`37`) | `77` | `i8*bf16[1x128]/fwht128` | `6.336e-03 – 6.348e-03` | TP4-safe `group=128` (`K/4` divides `128`) |
| `output.weight` (`lm_head`) | `1` | `i8*bf16[1x128]` | `7.427e-03` | Symmetric 8-bit head |
| Routed MoE Experts (`512 × 37`), MTP, Pixtral ViT, Norms | `38,899` | Native untouched (OCP-`MXFP4` / `BF16` / `F32`) | `0.000e+00` | Byte-identical to Blackfrost Derisked |

> `rad-convert` matched `276` quantized weights total (`40+40+13+13+13+4+4+37+37+37+37+1 = 276`) out of `39,175` total weights written in `915 s`.

---

## Table of Contents

1. [Measured Performance Progression (`Stock v2.13.0` → `v2.4.0`)](#measured-performance-progression-stock-v2130--v240)
   - [Master Release Progression Table](#master-release-progression-table)
2. [Complete Patch Catalog (`v1.0.0` → `v2.5.0`)](#complete-patch-catalog-v100---v250)
   - [`v2.5.0` — Ling-3.3 Backports & Generalized Multimodal VisionCache](#v250--ling-33-backports--generalized-multimodal-visioncache)
   - [`v2.4.0` — 8K Balancer, Early Prep & VRAM Reclaim](#v240--8k-balancer-early-prep--vram-reclaim)
   - [`v2.3.0` — In-Step GDP Checkpoints & Wide-R AVX-512](#v230--in-step-gdp-checkpoints--wide-r-avx-512)
   - [`v2.2.0` — Tail-Prefill Split, VRAM & Pixtral Cache](#v220--tail-prefill-split-vram--pixtral-cache)
   - [`v2.1.0` — 32K Decode Recovery & Hermes Decisiveness](#v210--32k-decode-recovery--hermes-decisiveness)
   - [`v2.0.0` — Rust Workspace, K=3584 MXFP4 & 32K Prefill](#v200--rust-workspace-k3584-mxfp4--32k-prefill)
   - [`v1.1.0` — AVX-512BW MXFP4 & 16K Spanned Prefill](#v110--avx-512bw-mxfp4--16k-spanned-prefill)
   - [`v1.0.0` — Dual-NUMA CPU-TAIL & Ling-3.2 Parity](#v100--dual-numa-cpu-tail--ling-32-parity)
   - [Complete Upstream Radiance PR Port Table (`20` Ported + `1` Skipped)](#complete-upstream-radiance-pr-port-table-20-ported--1-skipped)
   - [Empirically Rejected Experiments](#empirically-rejected-experiments)
3. [Hardware Requirements, Memory Topology & Cache-Hierarchy Map](#hardware-requirements-memory-topology--cache-hierarchy-map)
4. [Step-by-Step Quickstart](#step-by-step-quickstart)
5. [Credits](#credits)

---

## Measured Performance Progression (`Stock v2.13.0` → `v2.4.0`)

> **Reading direction:** Throughput (**`tok/s`**), permanent experts, and `decode_pool` are **higher is better (`↑`)**. Wall time (**`s`**), TTFT (**`s`**), `CPU-TAIL` latency (**`us/L`**), step time (**`ms/step`**), scratch (**`MiB`**), and reasoning chatter are **lower is better (`↓`)**.

### 1. Decode Throughput Progression (`Stock v2.13.0` → `v2.4.0` — Higher Is Better `↑`)

![Decode Throughput Progression](docs/charts/decode_progression.svg)

### 2. Cold Prefill Throughput (`v1.1.0` → `v2.4.0` — Higher Is Better `↑`)

![Cold Prefill Progression](docs/charts/prefill_progression.svg)

### 3. Hermes Agentic 8-Turn Workload (`49K–67K` Context, 23 Tools)

![Hermes Agentic Progression](docs/charts/agentic_progression.svg)

### 4. VRAM Recovery (`32K`) & AVX-512BW MXFP4 `CPU-TAIL` Latency

![VRAM Recovery & CPU-TAIL Progression](docs/charts/vram_recovery_progression.svg)

### 5. Dual-Rank GPU Profile Balance & Per-Step Wall Time (`Pass 1` → `v2.4.0`)

![GPU Profile Skew & Step Time](docs/charts/gpu_profile_skew.svg)

### 6. `v2.4.0` Pass 1 → Pass 2 A/B & Probe Sweep

![v2.4.0 13B & Pass 2 A/B Matrix](docs/charts/v24_ab_matrix.svg)

### 7. `v2.2.0` Pass 2 (`11B-p2`) High-Entropy A/B Sweep

![v2.2.0 11B-p2 A/B Matrix](docs/charts/v22_ab_matrix.svg)

### 8. `v2.1.0` Pass 2 (`10B`) `32K` A/B Sweep

![v2.1.0 10B A/B Matrix](docs/charts/v21_ab_matrix.svg)

### 9. `9D` Hermes Parameter Decisiveness Probe

![9D Hermes Decisiveness Probe](docs/charts/hermes_decisiveness_9d.svg)

### Master Release Progression Table

| Metric | Stock (`v2.13.0`) | `v1.0.0` (`8K`) | `v1.1.0` (`s2049`/`s4097`\*) | `v2.0.0` (`32K`) | `v2.1.0` (`32K`) | `v2.2.0` (`32K`) | `v2.3.0` (`32K`) | **`v2.4.0` (`32K/8K`)** | vs `v2.3.0` / vs Stock |
|---|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Git Tag / Report** | base | [`v1.0.0`](docs/benchmarks-v1.0.0.md) | [`v1.1.0`](docs/benchmarks-v1.1.0.md) | [`v2.0.0`](CHANGELOG.md#200---2026-12-25) | [`v2.1.0`](docs/benchmarks-v2.1.0.md) | [`v2.2.0`](docs/benchmarks-v2.2.0.md) | [`v2.3.0`](docs/benchmarks-v2.3.0.md) | [**`v2.4.0`**](docs/benchmarks-v2.4.0.md) | [`compare`](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/compare/v2.3.0...v2.4.0) |
| Cold prefill `1.1K` (`tok/s` `↑`) | — | — | 209.5 | 218.7 | 223.1 | **656.6** (`1.71s`) | 552.2 (`2.04s`) | **561.4** (`2.00s`) | `+1.7%` (`2.52×` vs `v2.1`) |
| Cold prefill `1.8K–6.0K` (`tok/s` `↑`) | — | — | — | — | — | 592 / 426 | 1,128 / 1,786 / 830§ | **1,275 / 1,809 / 2,045** | **`+13.0%` / `3.09×` / `2.46×`** |
| Cold prefill `8.4K` (`tok/s` `↑`) | — | — | 798.3 | 969.4 | 991.1 | 1,005.9 (`8.36s`) | 1,001.5 (`8.39s`) | **1,019.4** (`8.25s`) | `+1.8%` |
| Cold prefill `19.6K` (`tok/s` `↑`) | — | 875.5 | 1,084.3 | 1,288.3 | 1,333.9 | 1,349.7 (`14.51s`) | 1,829.2 (`10.71s`) | **1,874.3** (`10.45s`) | `+2.5%` (warm **`0.08s`**) |
| Cold prefill `33.9K` (`tok/s` `↑`) | — | — | 1,347.7 | 1,585.6 | 1,613.0 | 1,849.4 (`18.32s`) | 1,876.0 (`18.06s`) | **2,046.5** (`16.56s`) | **`+9.1%`** (warm `0.15s`) |
| Cold prefill `67.7K` (`tok/s` `↑`) | — | — | 1,364.7 | 1,751.1 | 1,782.2 | 1,789.4 (`37.82s`) | 1,925.3 (`35.16s`) | **2,131.7** (`31.75s`) | **`+10.7%`** (warm **`0.12s`**) |
| Cold prefill `130.1K` (`tok/s` `↑`) | — | — | 1,510.6 | 1,873.4 | 1,881.3 | 1,883.5 (`69.07s`) | 1,917.8 (`67.83s`) | **2,148.8** (`60.54s`) | **`+12.0%`** (`0.17s` warm) |
| `c=1` warm median (`tok/s` `↑`) | 11.75 | 47.70 | 46.58 / 50.15 | 46.47 | 48.56 | 54.81 | 58.03 | **66.10** (`68.65`†) | **`+13.9%` / `5.63×`** |
| `c=1` peak (`tok/s` `↑`) | 14.30 | 49.25 | 50.75 / 50.56 | 47.93 | 49.04 (`55.91`†) | 56.40 (`57.58`†) | 62.20 | **66.76** (`69.13`†) | **`+7.3%` / `4.67×`** |
| `c=2` aggregate (`tok/s` `↑`) | 12.84 | 45.62 | 52.25 | 52.76 | 61.19 | 68.05 | 66.51 | **79.97** (`74.20`†) | **`+20.2%` / `6.23×`** |
| `114.5K` warm (`tok/s` `↑`) | 8.16 | 32.67 | 34.17 | 35.30 | 39.44 | 44.34 | 45.68 | **56.27** (`0.73s` warm) | **`+23.2%` / `6.90×`** |
| Agentic 8-turn wall (`s` `↓`) | 298.72 | 141.73 | 140.73 / 135.52 | 123.86 | 123.52 | 97.06 | 81.30 | **78.76** (`+116` tok) | **`-3.1%` / `3.79×`** |
| Agentic cold T0 TTFT (`s` `↓`) | — | 52.77 | 40.99 / 38.57 | 34.56 | 33.92 | 30.44 | 27.33 | **24.88** | **`-9.0%`** |
| Agentic warm TTFT med (`s` `↓`) | — | 5.53 | 7.38 / 5.68 | 5.81 | 5.63 | 2.78 | **2.50** (`96.6%` hit) | **2.56** (`96.6%` hit) | parity |
| Agentic warm dec med / pk (`tok/s` `↑`) | 11.55 / 13.37 | 41.36 / 47.51 | 43.78/46.15 · 46.70/48.25 | 43.93 / 52.55 | 46.16 / 55.68 | 50.34 / 57.75 | 52.41 / 58.11 | **57.82 / 64.51** | **`+10.3%` / `+11.0%`** |
| Vision PNG / SVG (`s` `↓`) | 8.27 / 9.56 | 6.21 / 6.29 | 4.44 / 4.92 | 5.23 / 5.84 | 3.95 / 5.11 | **3.03** / 3.71 | 3.36 / 3.69 | 3.65 / **3.26** | SVG `-11.7%`, pass |
| Vision multi-turn cache (JPEG) | — | — | — | — | — | **4.17s → 1.67s (`2.50×`)** | active | active | `0` swscaler warnings |
| Tools T1 / T2 (`s` `↓`) | 7.39 / 4.42 | 2.65 / 2.29 | 2.20 / 1.52 | 1.98 / 1.51 | 2.39 / 2.38 | 1.77 / 1.26 | 1.91 / 1.31 | **1.67 / 1.11** | **`-12.6%` / `-15.3%`** |
| `CPU-TAIL` (`us/L` `↓` / `GB/s` `↑`) | — | 1,062 / 41 | 917–942 / 50–53 | 948–1,001 | 716–729 / 58.2–59.1‡ | 628.9 / 638.2 (`57.6`) | 572.4 / 567.6 (`63.3`) | **549.2 / 550.5 (`62.9`)** | **`-4.1%` lat; `1.3 us` skew** |
| Perm experts / `decode_cap` (`GiB` `↑`) | — | 9.46 / — | 7.19 / 16.91 | 0.58 / 15.54 | 3.69 / 20.51 | 4.98 / 21.73 | 4.86 / 21.61 | **6.91 / 22.64** | **`+2.05 GiB` perm** |
| `profile-ops` step (`ms/step` `↓`) | — | — | 117.92 | 123.65 | 111.97 (`352` steps) | 100.45 (`358` steps) | 99.28 (`351` steps) | **88.22 (`366` steps)** | **`-11.2%`** (wait **`-35.6%`**) |
| IQ / Cyber (refused) / Stress / Det | 10/10 · 1/4 (0) | 10/10 · 4/4 (0) · 3/3 | 9/10 · 4/4 (0) · 3/3 | 9/10 · 3/4 (0) · 3/3 | 10/10 · 4/4 (0) · 3/3 | 10/10 · 4/4 (0) · 3/3 · `true` | 10/10 · 4/4 (0) · 3/3 · `true` | **10/10 · 4/4 (0) · 3/3 · `true`†** | **All green (+`4/4` low)** |

> `*` `v1.1.0` `s2049` agentic ran `140.73s` (`7.38s` warm TTFT, `43.78/46.15`, `46.58/50.75` `c=1`); `s4097` ran `135.52s` (`5.68s`, `46.70/48.25`, `50.15/50.56` `c=1`). `v2.0.0` permanent experts were `596.62 MiB` (`0.58 GiB`), not `8.39 MiB`.
> `†` `v2.1.0` `55.91` in `10B-warm`; `v2.2.0` `57.36/57.58` in `11B-p2` warm probe; `v2.4.0` Step-1 isolated probe (`governor=powersave`) measured **`68.65 med / 69.13 pk` `c=1`**, `74.20` `c=2`, and `bit_identical=True [71, 71, 71]` (Window #14 ran under `governor=performance`; full-suite `Suite 3` `[71, 62, 71]` reflects cross-request `draft-suffix` `M=8` vs `M=4` BF16 batch rounding — all 3 returned exact primes + `197`).
> `‡` `705.8 us/L @ 63.6 GB/s` peak in `10B` `p2_share1`. `§` `b0_v23compat` (`4K` cap) ran `586.0` @ `4.0K` and `830.3` @ `6.0K` in Window #13B.

---

## Complete Patch Catalog (v1.0.0 -> v2.5.0)

### v2.5.0 — Ling-3.3 Backports & Generalized Multimodal VisionCache

> **Links:** [Changelog `v2.5.0`](CHANGELOG.md#v250---2026-12-29) · [Backport Commit `b423831e`](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/commit/b423831e) · [Docker Context `5bf080c7`](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/commit/5bf080c7) · **Status:** Offline `8/8` CTests + `243/243` Rust tests + **Track-4 dual-R9700 GPU verified** (`c=1` `65.95`, `c=2` **`84.58 tok/s` `+5.8%`**, `21.1K` pf `1,937.5`, Vision `1.70/0.86 s` `4.47 MB` reused `0` `swscaler`, `THINK_MAX_FRAC=0.75` `386/512`, `KFD=0`).

| Patch ID | Commit(s) | Files / Symbols | Technical Mechanism & Verified Result |
|---|:---:|---|---|
| **`P2.5-1`** | [`b423831e`](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/commit/b423831e) | `core/sample/{sampler,gbnf,grammar}.{h,cpp}`, `core/sample/sample_rust_ffi.h`, `crates/rad-sample/src/{lib,sampler}.rs`, `core/runtime/{ctx.h,cputail.cpp}`, `core/engine_mm.cpp`, `core/vision_cache.h`, `Dockerfile`, `tests/{gbnf,sample,vision_cache}_test.cpp` | **Ling-3.3 / Cross-Engine Backports:** Proportional `effective_thinking_budget` (`RADIANCE_THINK_MAX_FRAC=0.75`, `AFF_THINK_MAX_FRAC` alias, clamped `[0.0, 0.95]`, `max_tokens >= 128`, baked in `Dockerfile`) + `think_frozen` draft-window walk; `!staging_` guard on `Ctx::ct_on()` / `ct_post()`; `GbnfProgram::kMaxMasks=4096` + `allow_trigger` lazy trigger deferral inside `<think>`; generalized `(e.modalities & RAD_MM_IMAGE) != 0` & `seg_at[0] >= 0` `VisionCache` (`seg0` in key, `QwenVL` round-trip test); full C++/Rust FFI parity. **Verified: `8/8` CTests + `runtime_test` + `engine_base_refill_test`, `243/243` Rust tests; GPU Track-4 `72.2 s` boot (`30.72 GiB`/card), `c=1` `65.95` (`66.25 pk`), `c=2` `84.58` (`96.77` sum), `21.1K` pf `1,937.5` (`0.211 s` warm), Vision `1.70/0.86 s` (`4.47 MB` reused, `0` `swscaler`), `386/512` `THINK_MAX_FRAC=0.75`, `KFD=0`.** |
| **`P2.5-D`** | [`f9f03778`](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/commit/f9f03778), [`7bf0073e`](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/commit/7bf0073e), [`96a05df3`](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/commit/96a05df3), [`5bf080c7`](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/commit/5bf080c7) | `README.md`, `CHANGELOG.md`, `.dockerignore` | **Docs & Build-Context Hygiene (since `v2.4.0`):** Generic tiered reasoning & agent harness config (`f9f03778`), standardized release titles & TOC links (`7bf0073e`), `384K` context / `64 GiB` pcache / `256` checkpoints / summarizer alignment (`96a05df3`), and `.dockerignore` excluding docs, charts, logs, and chart scripts (`5bf080c7`). |

---

### v2.4.0 — 8K Balancer, Early Prep & VRAM Reclaim

> **Links:** [Release `v2.4.0`](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/releases/tag/v2.4.0) · [Compare `v2.3.0...v2.4.0`](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/compare/v2.3.0...v2.4.0) · [Benchmarks](docs/benchmarks-v2.4.0.md) · [Retrospective](docs/retrospective-v2.4.0.md)

| Patch ID | Commit(s) | Files / Symbols | Technical Mechanism & Verified Result |
|---|:---:|---|---|
| **`P2.4-1`** | [`a1aa59bb`](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/commit/a1aa59bb), [`a1b9bafc`](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/commit/a1b9bafc) | `core/runtime/cputail.{h,cpp,hip}`, `arch/common/rad_block_moe_q.h`, `Dockerfile` | **`8192`-Row `CPU-TAIL`, Dynamic Makespan Balancer & `d_maps` VRAM Bitmap:** Raised `kCtMaxRows`/`kCtMaxSlots` `4096→8192`, `kCtMaxPostSlots` `40960→81920`, chunked `ct_post_k` (`kPostSortChunk=4096`, LDS `29,460 B <= 48 KiB`, `0` spills), moved `d_maps` to VRAM (eliminating PCIe atomics), and added `CtBalanceCfg` + `ct_balance_pick_k` with `CT_BAL_MIN_ROWS=16` (decode PCIe guard) & `v_row_p64=0.07f` (staged `p64` scaling). `4.0K 3.09×` (`1,808.8`), `6.0K 2.46×` (`2,044.5`), `3.2K` `ar_wres` **`9.25×–9.61×`**, `33.9K–130.1K +9.1%..+12.0%` (`2,148.8`), `CPU-TAIL` **`549.2/550.5 us/L` (`1.3 us` skew, `0` timeouts)**. |
| **`P2.4-2`** | [`a1aa59bb`](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/commit/a1aa59bb), [`f8367672`](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/commit/f8367672), [`a1b9bafc`](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/commit/a1b9bafc) | `arch/mistrallarge5/mistrallarge5.cpp`, `Dockerfile` | **Early Routed MoE Prep (`ERP=1`) & Narrow-Only Shared-Expert Overlap (`SHEXP=2`):** Wakes `CPU-TAIL` on Lane 0 before `gdp`/`sdsa` (beating `ERP=2` by `+4.91 tok/s` under `GPU_MAX_HW_QUEUES=1`) and gates Lane-1 shared-expert overlap to `T <= 64`. Cut `profile-ops` wait **`53.47 → 34.45 ms/step` (`-35.6%`)** and step time **`99.28 → 88.22 ms/step` (`-11.2%`)**, lifting `c=1` **`+13.9%`** (`66.10` / `68.65` probe), `c=2` **`+20.2%`** (`79.97`), and agentic warm decode **`+10.3%`** (`57.82 / 64.51`). |
| **`P2.4-3`** | [`a1aa59bb`](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/commit/a1aa59bb), [`74587957`](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/commit/74587957), [`f8367672`](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/commit/f8367672) | `arch/mistrallarge5/{mistrallarge5.cpp,rad_block_gdp.h,rad_block_sdsa.h}`, `core/mem/arena.cpp`, `core/runtime/batch_builder.cpp` | **`+2.05 GiB/card` Free VRAM & Arena Reclamation:** Lowered `Sdsa::kScoreMaxBytes 256→64 MiB`, added `MM_PLANE_MAX_ROWS=4096`, `ARENA_MIN_LEVEL=256`, zero-sync single-seq `GDP_PASS_ROWS=4096` (1D `gdp_cu_chunk` `seqs_of` & constant arena buffer count), `{MOE,DENSE,SHEXP}_PASS_ROWS=8192`, `STAGE_MIN_ROWS=8193`. Cut `already held` **`1.07 GiB → 552.94 MiB`** and `arena` **`7.84 → 6.74 GiB`**, raising permanent experts **`4.86 → 6.91 GiB/card`** (`22.64 GiB` decode cap, `+5.53 GiB` at `4097..8192`). |
| **`P2.4-4`** | [`a1aa59bb`](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/commit/a1aa59bb), [`60a1dac8`](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/commit/60a1dac8) | `libr4d/{r4d_router_sigmoid.hip,r4d_ar_wres.h,r4d_moe_mxfp4.hip,r4d_gemm_i8_kpar2.hip}` | **Fused Wave32 Sigmoid Router & `AR_WRES_REG_MAX_N=8192`:** Single-launch `router_sigmoid_gemm_topk_scatter` (`-34.6%` decode router GPU time), bit-exact register-resident `n=5632` `ar_wres_write_read_had_quant_i8g` (`0` spills), plus opt-in `moe_mxfp4_run_k512_relu2_fp8` and `gemm_i8_kpar2` `SB=256`. |
| **`P2.4-5`** | [`a1b9bafc`](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/commit/a1b9bafc) | `Dockerfile`, `core/runtime/cputail.cpp`, `libr4d/{r4d_moe_mxfp4.hip,r4d_gemm_i8.hip}` | **Pass 2 Kernel & Residency Guardrails:** Set `RADIANCE_HEAT_DRAFT_MULT=1.0` (fixed `9.0×` `L92` bloat `228 → 130` max units, lifting `114.5K` warm **`45.68 → 56.27 tok/s`, `+23.2%`**), restored `MOE_RUN_K3584_MAX_T=32`, and set opt-in `MOE_RUN_GU_K1536=0` & `GEMM_I8A8_WIDE_OPT=0`. |
| **`P2.4-6`** | [`a1aa59bb`](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/commit/a1aa59bb) | `core/engine.cpp`, `core/sched/scheduler.cpp`, `crates/rad-mem/src/prefix_file.rs`, `crates/rad-place/src/heat.rs` | **Live `DigitVocabTable` Wiring & Rust/C++ Parity:** Wired `DigitVocabTable::build` into `Scheduler::set_digit_table` (lifting suffix-assisted decode `86.0–88.8 → 92.1–102.7 tok/s`), ported atomic `.bak` + empty-save guard to Rust `rad-mem`, and added env-tunable `HeatConfig` overrides (`Ling32 v3.5.0` parity). |

---

### v2.3.0 — In-Step GDP Checkpoints & Wide-R AVX-512

> **Links:** [Release `v2.3.0`](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/releases/tag/v2.3.0) · [Compare `v2.2.0...v2.3.0`](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/compare/v2.2.0...v2.3.0) · [Benchmarks](docs/benchmarks-v2.3.0.md) · [Retrospective](docs/retrospective-v2.3.0.md)

| Patch ID | Commit(s) | Files / Symbols | Technical Mechanism & Verified Result |
|---|:---:|---|---|
| **`P2.3-1`** | [`ffe39c9c`](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/commit/ffe39c9c), [`39995531`](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/commit/39995531) | `arch/mistrallarge5/{mistrallarge5.cpp,rad_block_gdp.h}`, `tests/mistrallarge5_test.cpp` | **In-Step GDP Checkpointing:** Set `ckpt_snap_ok = 1` + `ck_split` in `GdpQ::step()` (`p=0` uses `ck` rows, `p=1` uses `T` rows with `ckpt_cu[1]=ck`). Eliminated `4,096`-token dead zone & 2-step warm splits: `19.6K` warm **`4.40s → 0.10s` (`44.0×`)**, `67.7K` **`3.69s → 0.13s` (`28.4×`)**, `50,834→50,881` **`28.46s → 0.715s` (`40×`)**, agentic wall **`-16.2%`**. Costs `35.74 MiB/card` `ckpt_stage`. |
| **`P2.3-2`** | [`ffe39c9c`](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/commit/ffe39c9c), [`0ddc933e`](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/commit/0ddc933e) | `core/runtime/cputail.{h,hip}`, `arch/common/rad_block_moe_q.h`, `Dockerfile` | **`4096`-Row `CPU-TAIL` Window (`PM=24`):** Raised `kCtMaxRows`/`kCtMaxSlots` `2048→4096`, `kCtMaxPostSlots` `20480→40960` (`ct_post_k` LDS `21,780 B`, `0` spills). `1.8K +90.6%` (`1,128.4`), `2.8K 3.41×` (`1,451.2`), `3.2K 3.66×` (`1,558.8`), `4.0K 4.19×` (`1,786.1`). |
| **`P2.3-3`** | [`ffe39c9c`](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/commit/ffe39c9c) | `core/runtime/cputail.{cpp,_state.h}`, `tests/cputail_test.cpp` | **Skylake-SP AVX-512BW Wide-R & Vectorized MXFP4:** Vectorized E4M3FN, `tanh`, and `frexp` quant (`65,274/65,280` bit-exact BF16, `0` ZMM inner-loop spills) + `dot_mx_i16_r8_2w_avx512bw` / `r16_1w` (`RADIANCE_CPUTAIL_WIDE_R=1`: **`+121.8` @ `1.8K`, `+56.0` @ `3.2K`, `+3.66` avg decode**). `CPU-TAIL` **`572.4 / 567.6 us/L` (`63.3 GB/s`, `-9.0%`)**, `0` timeouts across `444K` layers. |
| **`P2.3-4`** | [`ffe39c9c`](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/commit/ffe39c9c) | `crates/rad-sample/src/sampler.rs` | **Hesitation Min-Token Floor:** Ported `RADIANCE_THINK_HESITATION_MIN_TOK=384` (`AFF_` alias) from Ling32 `v3.5.0` (`f5ff3015`). Kept `H0` (`hes=0`) default after A/B rejected `H1` (`3/4` cyber, `bit_identical=False`). |

---

### v2.2.0 — Tail-Prefill Split, VRAM & Pixtral Cache

> **Links:** [Release `v2.2.0`](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/releases/tag/v2.2.0) · [Compare `v2.1.0...v2.2.0`](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/compare/v2.1.0...v2.2.0) · [Benchmarks](docs/benchmarks-v2.2.0.md) · [Retrospective](docs/retrospective-v2.2.0.md)

| Patch ID | Commit(s) | Files / Symbols | Technical Mechanism & Verified Result |
|---|:---:|---|---|
| **`P2.2-1`** | [`b7e5f4f6`](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/commit/b7e5f4f6) | `core/mem/prefix_file.cpp`, `tests/mem_test.cpp`, `radiance.yaml`, systemd | **P0 Prefix Cache Durability:** Removed unlink-on-load, added atomic `.bak` rotation, empty-save guard (`0` entries never clobber non-empty file), and `.bak` fallback on corrupt load; `prefix-cache-mib: 32768`, `keep-all`, `128` slots, `docker stop -t 120` / `TimeoutStopSec=150`. Verified 3-cycle (`13.66s → 3.71s`, `.bak` `3.73s`, `51s` startup). *(Ling32 `d139a59d`.)* |
| **`P2.2-2`** | [`b7e5f4f6`](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/commit/b7e5f4f6) | `arch/mistrallarge5/mistrallarge5.cpp`, `kernelcommon/rad_ar_entry.h`, `libr4d/r4d_rows.cpp` | **P1 Free VRAM Reclamation:** Dropped `RAD_BUF_PERSIST` on step-local `m.final_hidden` (`fixed 396.64 → 44.64 MiB`, `-352 MiB/card`) and windowed `cArRmsNorm` via `r4d_rad_ar_ln_win_init` (`already held 1.89 GiB → 1,023.91 MiB`, **`-911 MiB/card`**). Perm experts **`3.69 → 4.98 GiB/card`**, `decode_pool` **`20.51 → 21.73 GiB`**. |
| **`P2.2-3`** | [`b7e5f4f6`](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/commit/b7e5f4f6), [`63573768`](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/commit/63573768) | `core/runtime/cputail.{h,hip,cpp,_state.h}`, `arch/common/rad_block_moe_q.h` | **P2 Heterogeneous `257..2048` Tail-Prefill Split:** Raised `kCtMaxRows 256→2048`, `kCtMaxPostSlots 2560→20480`, and hardcoded `rad_block_moe_q.h:2960` slot cap `2560→20480` (`prefill_max_exp_rows=16`). `1.8K` C++ **`2.01×`** (`309.9→622.2`), `1.1K` **`2.95×`** (`223.1→656.6`), `33.9K` **`+14.7%`**. |
| **`P2.2-4`** | [`b7e5f4f6`](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/commit/b7e5f4f6) | `core/device/aql.cpp`, `core/runtime/cputail.cpp` | **P3 Rank-1 NUMA Leak, Phase C Pack & `prefault()` Convoy Fix:** `t_pinned_numa_override` (`alloc_numa`/`mbind`) for Rank-1 mailboxes/scratch, L1-resident `pack[kNrTile][kDnChunk]` contiguous writes, and Ling32 `c118766b` `prefault()` launch barrier + `64 MiB` `MADV_POPULATE_WRITE` chunking. `CPU-TAIL` **`628.9 / 638.2 us/L`**, Rank 0 beats Rank 1, `51s` startup. |
| **`P2.2-5`** | [`b7e5f4f6`](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/commit/b7e5f4f6), [`1e5a902d`](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/commit/1e5a902d) | `libr4d/r4d_gemm_8a8_prefill.h`, `crates/rad-sample/src/sampler.rs`, `core/sample/{sample_rust_ffi.h,sampler.cpp}` | **P4 `r4d_gemm_8a8_prefill.h` Spill Fix & Env-Tunable `ThinkFreezeParams`:** Ported Ling32 `afb600c2` guarded `readfirstlane` + refined `kBiasAcc`; exposed env-tunable `ThinkFreezeParams`, `PEN_SKIP_THINK` (`env_bool_pair`), and 4-gram hesitation detector. |
| **`P2.2-6`** | Window #11B-p2 | `radiance.yaml` (`p2_lag0_suf`) | **P5 `draft-depth-lag: 0` + `draft-suffix: "on"`:** Unlocked `depth=1` (`44.5%` share @ `37.1 ms / 0.542 acc`) with active suffix drafting (`decode_step_ms_best = 33.36 ms`, `c=1` `+12.9%`, `c=2` `+11.2%`, `114.5K` `+12.4%`, agentic wall **`-21.4%`**). |
| **`P2.2-7`** | [`b7e5f4f6`](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/commit/b7e5f4f6), [`cd168938`](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/commit/cd168938), [`73407516`](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/commit/73407516), [`63573768`](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/commit/63573768) | `core/mm/{media,processor}.cpp`, `core/{vision_cache,vision_tag,CMakeLists.txt}`, `core/server/request_scope.h`, `tests/vision_cache_test.cpp` | **P6 Generalized Pixtral Vision Cache, Built-in SHA-256 & `swscaler` Fix:** Mapped `YUVJ*→YUV*` (`0` warnings), added LRU `DecodeCache` (`clone_item_data()`, `cfg_hash`), fixed Pixtral eligibility, enabled `RAD_HAVE_VISION_DIGEST=1` with FIPS 180-4 SHA-256 fallback (NIST vectors tested). Turn 2 **`4.17s → 1.67s` (`2.50×`)**. |
| **`P2.2-8`** | [`b7e5f4f6`](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/commit/b7e5f4f6), [`cd168938`](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/commit/cd168938) | `core/gen_config.cpp`, `tests/{gen_config,checkpoint,cputail}_test.cpp`, `Dockerfile` | **P7 `min_p %.3f`, Baked `ENV`s & Hermes Sync:** Fixed `min_p 0.00 → 0.005` logging, updated `Dockerfile` defaults (`PREFILL_MAX=2048`, `PREFILL_MAX_EXPERT_ROWS=16`), synced Hermes `config.yaml` (`compression.threshold 0.72 → 0.85`, `delegation`/`heavy` `reasoning_effort: low`). |

---

### v2.1.0 — 32K Decode Recovery & Hermes Decisiveness

> **Links:** [Release `v2.1.0`](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/releases/tag/v2.1.0) · [Compare `v2.0.0...v2.1.0`](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/compare/v2.0.0...v2.1.0) · [Benchmarks](docs/benchmarks-v2.1.0.md) · [Retrospective](docs/retrospective-v2.1.0.md)

| Patch ID | Commit(s) | Files / Symbols | Technical Mechanism & Verified Result |
|---|:---:|---|---|
| **`P2.1-1`** | [`00faaa6e`](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/commit/00faaa6e), [`817b5cc6`](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/commit/817b5cc6) | `arch/mistrallarge5/rad_block_latent_moe.h`, `arch/mistrallarge5/rad_block_ml5_mtp.h`, `arch/mistrallarge5/mistrallarge5.cpp` | **Chunked Dense/Shared FFNs & Dead `mtp.concat` Skip:** Added `RADIANCE_ML5_DENSE_PASS_ROWS=4096` (`-1,545 MiB/card`) and `RADIANCE_ML5_SHEXP_PASS_ROWS=4096` (`-491 MiB/card`), skipped dead `mtp.concat.{q8,s8}` when `eh_proj` is BF16 (`-357.5 MiB/card`), and stored `mtp_shexp_overlap`/`dl_min_t` on `Model` instead of static locals. |
| **`P2.1-2`** | [`00faaa6e`](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/commit/00faaa6e), [`f9e73b47`](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/commit/f9e73b47), [`2f412c6c`](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/commit/2f412c6c) | `libr4d/r4d_rows.cpp`, `libr4d/r4d_ar_entry.hip`, `kernelcommon/rad_ar_entry.h`, `libr4d/r4d_selftest.cpp` | **Windowed AR Entry Points:** Moved `ar_wres_write`, `ar_wres_write_read_had_quant_{i8g,iq8r}`, and `ar_gather_rmsnorm_had_quant_{i8g,iq8r}` to row-windowed launches (`ring` capped to `2200000LL / n`), registered them in `ar_row_decl_ok()`, and updated `r4d_selftest.cpp:36922` (`666/666`, `0` failures). Cut `ar_gather` **`3.265 → 1.775 ms/step` (`-45.6%`)**. |
| **`P2.1-3`** | [`00faaa6e`](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/commit/00faaa6e), [`1ac516a0`](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/commit/1ac516a0) | `core/build/rad_builder.cpp`, `core/runtime/{ctx.h,ctx.cpp,issue.cpp}` | **Lazy Host-Domain Scratch:** Excluded `RAD_DOMAIN_HOST` ops from device `scratch_bytes` (**`-46.50 MiB/card`**) and allocated 4 KiB-aligned lazy host scratch (`Ctx::ensure_host_scratch()`), fixing all `17` CPU-only `engine_e2e_test` failures. |
| **`P2.1-4`** | [`2f412c6c`](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/commit/2f412c6c) | `libr4d/r4d_gdp.hip` | **`gdp_chunk` Scratch Cap:** `RADIANCE_GDP_CHUNK_SCRATCH_MAX_M=4096` shrunk unlent device scratch **`657.50 → 82.19 MiB` (`-575.31 MiB/card`, `-87.5%`)**, lifting `decode_pool` **`15.54 → 20.51 GiB/card`**, with zero-scratch fallback for `T > 4096`. |
| **`P2.1-5`** | [`00faaa6e`](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/commit/00faaa6e) | `core/engine.cpp`, `core/engine_draft.cpp`, `libr4d/r4d_moe_mxfp4.hip` | **Arena Holdoff, `K=3584` `MAX_T` & Draft Timer Fix:** `RADIANCE_ARENA_HOLD_MS=50` when `!sched_.prefill_continues()` (`2000 ms` retained during prefill), `RADIANCE_MOE_RUN_K3584_MAX_T=32` (eliminated `T01` prefill spike), and draft cycle cutoff `30 ms → 250 ms` so `45–70 ms` decode steps report real timing (`K=3`: `52.1 ms / 2.069 acc = 58.9 tok/s`). |
| **`P2.1-6`** | [`00faaa6e`](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/commit/00faaa6e) | `core/runtime/cputail.{h,hip,cpp,state.h}` | **Hybrid CPU+GPU Host-Expert Split:** `RADIANCE_CPU_TAIL_GPU_SHARE=1`, `RADIANCE_CPU_TAIL_GPU_MIN_HOST=5` steers the top-1 highest-row-count host expert back to GPU zero-copy concurrently with `CPU-TAIL`, cutting host wait **`84.34 → 60.00 ms/step` (`-28.9%`)**. |
| **`P2.1-7`** | [`2f412c6c`](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/commit/2f412c6c) | `core/runtime/cputail.{cpp,_state.h}` | **AVX-512BW `R=1, WRows=8` MXFP4 `CPU-TAIL`:** Branchless `1 KiB` `kMxE8m0Lut`, in-loop 1-line-ahead `_mm_prefetch` (eliminates Skylake-SP 10-entry LFB flooding), zero-spill `dot_mx_i16_r1_8w_avx512bw`, `R==1` fused scale, `noinline` `mx_quant_blk32_i16`, and `RADIANCE_CPUTAIL_DN_CHUNK=32` (**`716.3 us/L @ 59.1 GB/s`**, peak **`705.8 us/L @ 63.6 GB/s`**, `0` timeouts across `362,402` layers). |
| **`P2.1-8`** | [`00faaa6e`](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/commit/00faaa6e) | `core/place/{mover,stager}.{h,cpp}`, `libref/*`, `libavx/*`, `libr4d/r4d_gemm_8a8_prefill.h` | **Upstream Radiance PRs `#1751`, `#1752`, `#1758`, `#1761`:** Recycled prefill slots on skipped tail op (`#1751`, Sergey7210), kept per-class `demand_mean_by_class_` (`#1752`, meow), rotated `i8a8h` before quant in `gemm_nt_q_gated` (`#1758`, Erik Andersen), fused unbias+scale FMA in `gemm_8a8_prefill` (`#1761`, Hero). Intentionally skipped `#1757` (would disable `CPU-TAIL` on clamped `relu2`). |
| **`P2.1-9`** | [`fd97f232`](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/commit/fd97f232), [`a330ebf9`](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/commit/a330ebf9) | `Dockerfile`, `docs/v2_1_p1/9d_param_probe.json`, Hermes Patch `0009` | **Baked `v2.1.0` ENVs & Hermes Decisiveness:** Baked all 9 new `ENV` defaults incl. `RADIANCE_THINK_SOFT_CLOSE_FRAC=0.70`. Verified `low_b2048_pp0` (`-61.8%` reasoning, `-71.0%` hesitation, `2.11×` faster, `4/4` ok) + companion Hermes client Patch `0009-nemochonk-prior-turn-reasoning-strip.patch` (strips prior-turn `<think>` while keeping active tool-loop prefix cache intact). |

---

### v2.0.0 — Rust Workspace, K=3584 MXFP4 & 32K Prefill

> **Links:** [Release `v2.0.0`](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/releases/tag/v2.0.0) · [Compare `v1.1.0...v2.0.0`](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/compare/v1.1.0...v2.0.0)

| Patch ID | Commit(s) | Files / Symbols | Technical Mechanism & Verified Result |
|---|:---:|---|---|
| **`P2.0-1`** | [`2584cef5`](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/commit/2584cef5) | `libr4d/r4d_ar_*`, `libr4d/r4d_moe_mxfp4.hip`, `libr4d/r4d_qsa_*`, `libgeneric/*`, `core/sched/draft_depth.h` | **Upstream Radiance PRs `#1702`, `#1703`, `#1705`, `#1710`, `#1716`, `#1730`, `#1731`:** LUT-free MXFP4 `K=2048` (`#1702`, Hero), flattened 2D `gfx12` TTMP7 grids (`#1703`, Brad), `r4dchain` on decode conv/router/norm-join/DSA (`#1705`, Brad), coded 2-rank AR active on all 4 collectives (`#1710`, Erik Andersen), opt-in `g256` `relu2_clamped_had_quant_i8g` (`#1716`, meow), BF16 sigmoid router prefetch (`#1730`, Dennis Hermsmeier), chain-draft GDP anchor trim (`#1731`, Dennis Hermsmeier). |
| **`P2.0-2`** | [`b8248396`](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/commit/b8248396), [`c36280a3`](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/commit/c36280a3), [`90490aee`](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/commit/90490aee) | `core/sched/draft_depth.h`, `libr4d/r4d_gdp.hip`, `libr4d/r4d_moe_mxfp4.hip` | **Compiler & `ext_vector_type` Portability Fixes:** Added `<cstring>` include, `ext_vector_type(4)` nontemporal loads/stores in `r4d_gdp.hip`, and `ext_vector_type(2)` in `mx_ldg8`. |
| **`P2.0-3`** | [`1d83d16e`](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/commit/1d83d16e), [`02903ef7`](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/commit/02903ef7), [`f02b034e`](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/commit/f02b034e), [`e19bffa0`](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/commit/e19bffa0) | `Cargo.toml`, `crates/rad-*` (`15` crates), `core/*_rust_ffi.h`, `core/{format,mem,mm,place,sample,sched,server}/*` | **15-Crate Rust Workspace (`librad_rust.a`, `38` Pass-1 Shims):** `rad-core`, `rad-simd`, `rad-io`, `rad-format`, `rad-text`, `rad-sample`, `rad-sched`, `rad-mem`, `rad-place`, `rad-server`, `rad-mm`, `rad-kld`, `rad-diag`, `rad-tools`, `rad-ffi` compiled with `RUSTFLAGS="-C target-cpu=x86-64 -D warnings"` (`0` portable ISA violations). Added dead-state memoization in `TokRegex::find_iter`. |
| **`P2.0-4`** | [`9e0ac2d2`](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/commit/9e0ac2d2), [`96b281f5`](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/commit/96b281f5), [`a689c285`](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/commit/a689c285), [`86d22dfb`](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/commit/86d22dfb), [`16364012`](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/commit/16364012), [`98b08114`](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/commit/98b08114) | `rowpool`, `stallwatch`, `imaging`, `rad_sidecar`, `rad_tokcheck`, `rad_tune` | **6 Additional Rust Shims (`44` Total) & `v2.13` Reconciliation:** Ported 6 clean W1+W2 shims while restoring `v2.13`-diverged `diag/*`, `heat.{h,cpp}`, `prefix_file.cpp`, and `rad_add_vision.cpp` to preserve NUMA findings, cross-class rebalancing, and `prepare_save`/`write_save`/`finish_save`. |
| **`P2.0-5`** | [`5d3ce175`](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/commit/5d3ce175), [`c03188b3`](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/commit/c03188b3), [`5fe386af`](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/commit/5fe386af) | `libr4d/r4d_moe_mxfp4.hip` | **Zero-Spill `moe_mxfp4_run_k512_kernel<7>` (`K=3584, N<=1536`):** LUT-free MXFP4 decode run kernel (`RADIANCE_MOE_RUN_K3584=1`) with `r4d_chain_wait()`, compile-time `CT=4/2` tiling, and `NR=1,2` specialization: **`ScratchSize=0`, `SGPRs Spill=0`, `VGPRs Spill=0`, `Occupancy=8`**. |
| **`P2.0-6`** | [`5d3ce175`](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/commit/5d3ce175) | `core/runtime/cputail.cpp` | **`WRows=4` Skylake-SP `CPU-TAIL`:** Added `RADIANCE_CPUTAIL_WROWS4_MAX_NG=128`, replacing four `<= 32` guards that silently forced `WRows=2` on `ng_e=48` / `ng_f=112` (`rel_l2 2.297e-04 / 2.332e-04`, `0` timeouts). |
| **`P2.0-7`** | [`5d3ce175`](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/commit/5d3ce175), [`c01cce68`](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/commit/c01cce68), [`54b1c641`](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/commit/54b1c641) | `arch/mistrallarge5/mistrallarge5.cpp`, `core/place/{stager,mover}.{h,cpp}`, `Dockerfile` | **`32K/16K` Prefill, `pass_rows=4096`, `stager_max_frac=85` & Partial Stager:** Defaulted `RADIANCE_ML5_MOE_PASS_ROWS=4096` (`+61.6%` on `p2k5`), `RADIANCE_STAGER_MAX_FRAC=85`, `max-num-batched-tokens: 32768`, `checkpoint-interval: 16384`, `draft-depth-stop: 0.85`, plus opt-in `RADIANCE_PARTIAL_STAGE_MAX_MIB=0`. Lifted `67.7K` prefill **`+28.3%`** and cut agentic TTFT **`-21.2%`**. |
| **`P2.0-8`** | [`5d3ce175`](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/commit/5d3ce175) | `libr4d/r4d_selftest.cpp`, `arch/mistrallarge5/rad_block_ml5_mtp.h` | **Oracle & MTP `iq8r` Fixes:** Fixed `ar_nc_mean_sq()` rounding order in `r4d_selftest` (`666/666`) and fixed `iq8r` `group=256` op names in `rad_block_ml5_mtp.h` (`can_fuse_sdsa_ar`, `op_en_ar_q`, `op_ar_ffn`). |

---

### v1.1.0 — AVX-512BW MXFP4 & 16K Spanned Prefill

> **Links:** [Release `v1.1.0`](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/releases/tag/v1.1.0) · [Compare `v1.0.0...v1.1.0`](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/compare/v1.0.0...v1.1.0) · [Benchmarks](docs/benchmarks-v1.1.0.md) · [Retrospective](docs/retrospective-v1.1.0.md)

| Patch ID | Commit | Files / Symbols | Technical Mechanism & Verified Result |
|---|:---:|---|---|
| **`P1.1-1`** | [`b5bcf331`](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/commit/b5bcf331) | `core/runtime/cputail.{cpp,_state.h}` | **Exact `pow2_raw` AVX-512BW `int16` `vpmaddwd` MXFP4 Kernel:** Low-register 64 B / 4-block 2-half loop (`dot_mx_i16_loreg_avx512bw` / `dot_mx_i16_nw_avx512bw`, outer `_MM_HINT_T0`), exact `frexpf`/`ldexpf(1.0f, 15 - ex)` scaling (bit-exact Stage-1 for spread `<= 11`), short-circuited `mx_relu2c_f32`. Cut `CPU-TAIL` **`1,062 → 917–942 us/L`**, BW **`40.5–42.0 → 49.6–52.9 GB/s` (`+25%`)**. |
| **`P1.1-2`** | [`b5bcf331`](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/commit/b5bcf331) | `arch/mistrallarge5/mistrallarge5.cpp` | **Lane-1 Shared-Expert Overlap:** `RADIANCE_ML5_SHEXP_OVERLAP=1` overlaps `ffn_junc + step_shared` (lane 1) with `step_routed_compute` (lane 0), delivering **`+4.56 tok/s` median / `+6.30` peak** in `8K` A/B. |
| **`P1.1-3`** | [`b5bcf331`](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/commit/b5bcf331) | `arch/mistrallarge5/mistrallarge5.cpp`, `Dockerfile` | **Real `16K` Spanned Prefill (`MOE_PASS_ROWS=2048`):** Activated real 2-interval spanned prefill while retaining `7.19 GiB/card` base experts. `33K` prefill jumped **`851 → 1,408.9 tok/s` (`+65.6%`)**, GPU power **`136/152 W → 176/179 W`**, `114.5K` prime TTFT **`115.18s → 77.65s`**. |
| **`P1.1-4`** | [`61b135ad`](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/commit/61b135ad) | `Dockerfile`, `radiance.yaml` | **`PREFILL_STAGE_MIN_ROWS=4097` Restoration:** Avoided `PrefillStager`'s `7.2s` PCIe Gen3 x16 blind-copy floor on `1K–2.5K` deltas and recovered **`+4.92 GiB` lent VRAM** at level `4096` (`s4097` hit **`50.15 tok/s` `c=1`**, **`52.25` `c=2`**, **`135.52s` wall**). |

---

### v1.0.0 — Dual-NUMA CPU-TAIL & Ling-3.2 Parity

> **Links:** [Release `v1.0.0`](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/releases/tag/v1.0.0) · [Benchmarks](docs/benchmarks-v1.0.0.md) · [Retrospective](docs/retrospective-v1.0.0.md)

| Patch ID | Commit | Files / Symbols | Technical Mechanism & Verified Result |
|---|:---:|---|---|
| **`P1.0-1`** | [`0fd80f8d`](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/commit/0fd80f8d) | `core/device/aql.cpp`, `core/place/mover.cpp`, `core/mem/vram_budget.cpp`, `core/runtime/cputail.cpp` | **Dual-NUMA THP Pool, KFD Preflight, DMA Pacing & Upstream PRs `#1673`/`#1680`/`#1681`:** `RADIANCE_DUAL_NUMA_POOL=1`, `RADIANCE_PLE_NUMA_THP=1`, `RADIANCE_KFD_PREFLIGHT=1`, batched `ct` tables, `MADV_NOHUGEPAGE` after pin (`#1673`, gregnetau), `--prefill-staging off` (`#1680`, baKon), ROCr shared range lock (`#1681`, gregnetau). |
| **`P1.0-2`** | [`f7730602`](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/commit/f7730602) | `core/runtime/cputail.{h,hip,cpp,_state.h}`, `arch/common/rad_block_moe_q.h`, `arch/mistrallarge5/mistrallarge5.cpp` | **Skylake-SP AVX-512BW/F MXFP4 `CPU-TAIL`:** First native OCP-MXFP4 CPU-TAIL implementation for non-VNNI/non-BF16 Xeon Scalable hosts, `inv[]`/`live<=T` fixes, and `shortcut-overlap` option. |
| **`P1.0-3`** | [`d3af72ed`](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/commit/d3af72ed) | `libr4d/r4d_gemm_bf16_nt_m16.hip`, `libr4d/r4d_ernie_dsa.hip`, `libr4d/r4d_ar_wres.h`, `libr4d/r4d_attn_embed_h64_bf16.hip` | **Upstream PRs `#1643`/`#1644`/`#1645`/`#1684`/`#1685`/`#1687` & Chained `gemm_nt_f32_bf16_m16`:** Pixtral lead-rank (`#1643`, Constantin), 1-pass WMMA `h128` (`#1644`, Constantin), `M>=2048` band sweep (`#1645`, Constantin), TP4 `g128` fc2 (`#1684`, meow), score8 DSA decode/prefill (`#1685`, meow), wide-residual unroll (`#1687`, meow), plus chained `m16` BF16 router GEMM. |
| **`P1.0-4`** | [`d914147d`](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/commit/d914147d) | `Dockerfile`, `scripts/audit_cpu_isa.py`, `scripts/audit_elf_spills.py`, `scripts/bench_nemochonk*.py`, `scripts/verify_nemochonk_quality.py` | **ISA/ELF Verification Gates & Benchmark Harness:** Portable-ISA audit (`0` violations), baseline ELF spill tracking, dual-R9700 benchmark/agentic/quality suites, and baseline report. |
| **`P1.0-5`** | [`cda74c1d`](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/commit/cda74c1d) | `core/place/heat.cpp`, `core/runtime/cputail.cpp` | **`n_layer_` Typo & Worker NUMA Pinning:** Fixed `heat.cpp` typo and pinned `CPU-TAIL` workers to the matching Dual-NUMA host pool socket (Rank 0 → Node 0, Rank 1 → Node 1). |
| **`P1.0-6`** | [`9b7e28b1`](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/commit/9b7e28b1) | `core/engine.cpp`, `core/place/stager.h` | **`MOVER_SKIP_STAGED` Guard:** Checked `PrefillStager::has_ring()` before skipping staged mover work. |
| **`P1.0-7`** | [`e4755cee`](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/commit/e4755cee) | `core/device/aql.cpp`, `core/runtime/cputail.cpp` | **`prefault()` NUMA Leak Fix & `relu2` Short-Circuit:** Moved `prefault()` off the calling thread (fixing Rank-1 cross-socket traffic) and skipped `tanh` when `relu2 <= 0`. |
| **`P1.0-8`** | [`4b62af9c`](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/commit/4b62af9c) | `core/engine_bringup.cpp`, `core/place/mover.h`, `core/runtime/cputail.{h,cpp}`, `core/runtime/xprefetch.h` | **Rank-0 Pool Truncation Fix (`kCtMaxPools=16`) & 4-Row Fused A+B:** Raised `kCtMaxPools`/`kXpMaxPools` `4 → 16` and sorted extents largest-first (Rank 0 covers all `8` extents behind shared ViT). Collapsed `ar_gather` stall **`58.0% → 7.2%`**, rank skew **`0.67%`**, decode **`18.57 → 40.78 tok/s`**. |
| **`P1.0-9`** | [`d92d429a`](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/commit/d92d429a) | `core/sample/sampler.cpp`, `core/text/chatparse.cpp`, `core/sched/{draft,scheduler,step_cost,suffix}.*`, `core/place/planner.cpp`, `libr4d/r4d_fused_quant.hip` | **Ling-3.2 `v3.4.0` Parity Ports:** `DRY_GEN_ONLY`, `DRY_RESET_ON_THINK_CLOSE`, `DRY_SKIP_CONSTRAINED`, `DRY_SKIP_THINK`, `THINK_FREEZE_BREAKER`, `THINK_SOFT_CLOSE_FRAC`, `RECOVER_UNCLOSED_THINK_JSON`, `SPEC_RECOVERY_V2`, `SPEC_QUAD_PRIOR`, `ADAPTIVE_COST_RESCALE`, `SUFFIX_GATE_V2`, `SAM_PROGRESSION`, 4-bucket ctx draft depth, `balanced` draft placement, auto-gated `FUSE_AB`. Restored **`10/10` IQ, `4/4` cyber, `3/3` stress**, `47.70 tok/s` `c=1`. |
| **`P1.0-10`** | [`727c0b40`](https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance/commit/727c0b40) | `docs/`, `scripts/gen_charts.py`, `CHANGELOG.md`, `README.md` | **`v1.0.0` Release (`p3_s2_q1_bal_8k`):** `max-num-seqs: 2`, `queue-reserve: 1`, `balanced` MTP (`9.46 GiB/card` experts, **`4.06×`** decode vs stock). |

---

### Complete Upstream Radiance PR Port Table (`20` Ported + `1` Skipped)

Every upstream PR ported from [`StillDeadcode/radiance`](https://codeberg.org/StillDeadcode/radiance), with verified Git commit author attribution:

| PR | Author | Release / Commit | Status | Title / Effect |
|:---:|---|:---:|:---:|---|
| [`#1643`](https://codeberg.org/StillDeadcode/radiance/pulls/1643) | **Constantin** | `v1.0.0` (`d3af72ed`) | Ported | `mistrallarge5: run replicated Pixtral encoder only on stage lead rank` |
| [`#1644`](https://codeberg.org/StillDeadcode/radiance/pulls/1644) | **Constantin** | `v1.0.0` (`d3af72ed`) | Ported | `libr4d: generalize 1-pass WMMA FlashAttention embed_attn to head_dim 128` |
| [`#1645`](https://codeberg.org/StillDeadcode/radiance/pulls/1645) | **Constantin** | `v1.0.0` (`d3af72ed`) | Ported | `libr4d: sweep all M bands per N tile for M>=2048 in gemm_bf16_nt_tiled` |
| [`#1673`](https://codeberg.org/StillDeadcode/radiance/pulls/1673) | **`gregnetau`** | `v1.0.0` (`0fd80f8d`) | Ported | `device: take a pinned host range off khugepaged's list once it is locked` |
| [`#1680`](https://codeberg.org/StillDeadcode/radiance/pulls/1680) | **`baKon`** | `v1.0.0` (`0fd80f8d`) | Ported | `prefill: add --prefill-staging off to read pooled experts in place` |
| [`#1681`](https://codeberg.org/StillDeadcode/radiance/pulls/1681) | **`gregnetau`** | `v1.0.0` (`0fd80f8d`) | Ported | `device: lock ROCr's own shared host ranges, and say when the kernel may move locked pages` |
| [`#1684`](https://codeberg.org/StillDeadcode/radiance/pulls/1684) | **`meow`** | `v1.0.0` (`d3af72ed`) | Ported | `mistrallarge5: shard group-128 fc2 across TP4` |
| [`#1685`](https://codeberg.org/StillDeadcode/radiance/pulls/1685) | **`meow`** | `v1.0.0` (`d3af72ed`) | Ported | `libr4d: score8 4x-reuse DSA decode, NT K-cache loads, double-buffered 8-wave tiled prefill` |
| [`#1687`](https://codeberg.org/StillDeadcode/radiance/pulls/1687) | **`meow`** | `v1.0.0` (`d3af72ed`) | Ported | `libr4d: unroll bounded wide-residual loops to avoid register spills` |
| [`#1702`](https://codeberg.org/StillDeadcode/radiance/pulls/1702) | **Hero** | `v2.0.0` (`2584cef5`) | Ported | `moe_mxfp4: a run form of down at K = 2048 for decode steps` (LUT-free MXFP4) |
| [`#1703`](https://codeberg.org/StillDeadcode/radiance/pulls/1703) | **Brad (`bradAGI`)** | `v2.0.0` (`2584cef5`) | Ported | `libr4d: flatten 2D QSA score and prefill GEMM grids for gfx12 TTMP7` |
| [`#1705`](https://codeberg.org/StillDeadcode/radiance/pulls/1705) | **Brad (`bradAGI`)** | `v2.0.0` (`2584cef5`) | Ported | `libgeneric: enable r4dchain on decode conv, router, norm-join, and DSA ops` |
| [`#1710`](https://codeberg.org/StillDeadcode/radiance/pulls/1710) | **Erik Andersen** | `v2.0.0` (`2584cef5`) | Ported | Coded 2-rank AR across all 4 collectives + `r4d_selftest` fused read-port sum order |
| [`#1716`](https://codeberg.org/StillDeadcode/radiance/pulls/1716) | **`meow`** | `v2.0.0` (`2584cef5`) | Ported | `libr4d,arch: opt-in group=256 relu2_clamped_had_quant_i8g kernel` |
| [`#1730`](https://codeberg.org/StillDeadcode/radiance/pulls/1730) | **Dennis Hermsmeier** | `v2.0.0` (`2584cef5`) | Ported | `moe_q: read bf16 sigmoid routers as bf16 in the expert prefetch` |
| [`#1731`](https://codeberg.org/StillDeadcode/radiance/pulls/1731) | **Dennis Hermsmeier** | `v2.0.0` (`2584cef5`) | Ported | `sched: cut a chain draft to the records a gdp anchor state keeps` |
| [`#1751`](https://codeberg.org/StillDeadcode/radiance/pulls/1751) | **`Sergey7210`** | `v2.1.0` (`00faaa6e`) | Ported | `place: recycle prefill slots when a layer skips its last declared op` |
| [`#1752`](https://codeberg.org/StillDeadcode/radiance/pulls/1752) | **`meow`** | `v2.1.0` (`00faaa6e`) | Ported | `place/mover: track adaptive demand per slab class` (kept `demand_mean_by_class_`) |
| [`#1757`](https://codeberg.org/StillDeadcode/radiance/pulls/1757) | upstream | `v2.1.0` | **Skipped** | Would disable `CPU-TAIL` on clamped `relu2` (severe decode regression on NemoChonk) |
| [`#1758`](https://codeberg.org/StillDeadcode/radiance/pulls/1758) | **Erik Andersen** | `v2.1.0` (`00faaa6e`) | Ported | `libref, libavx: gemm_nt_q_gated at i8a8h rotates before it quantises` |
| [`#1761`](https://codeberg.org/StillDeadcode/radiance/pulls/1761) | **Hero** | `v2.1.0` (`00faaa6e`) | Ported | `gemm_8a8_prefill: unbias and weight scale in one fma` (`IQ8R SB=256`) |

---

### Empirically Rejected Experiments

| Experiment | Version | Measured Outcome | Decision |
|---|:---:|---|---|
| `expert-split: experts` | `v1.0.0` | `40.60` vs `46.49 tok/s` (`width`) | Locked `expert-split: width` |
| `CPU-TAIL` cap `5/6/8` | `v1.0.0` | `33.32 / 37.13 / 43.46` vs `46.49 tok/s` (`512`) | Kept cap `512` (unlimited) |
| Unconditional `FUSE_AB=1` | `v1.0.0` / `v2.1.0` | `46.49` vs `47.45`; `46.33` vs `47.43 tok/s` | Auto-gated to prefill (`rows > 16`) |
| `i8_vpmaddubsw` (`64 B`) / `_MM_HINT_NTA` / `fp32_64b` | `v1.1.0` | `rel_l2 5.5e-3..7.1e-3` / `~2×` slower / `1.5–2.85×` slower | Replaced with exact `pow2_raw` `i16` + `_MM_HINT_T0` |
| `RADIANCE_PREFILL_STAGE_MIN_ROWS=512 / 2049` | `v1.1.0` | `7.2s` PCIe blind-copy floor on `1K–2.5K` deltas, `-4.92 GiB` lent VRAM | Kept `4097` |
| `RADIANCE_MOE_SHORT_K_WIDE_N=1536` | `v2.0.0` | Hurt all 3 metrics (`dec`, `p2k5`, `p33k`) | Reverted to `1024` |
| `RADIANCE_DRAFT_DEPTH_PRIOR=nemochonk` + `K=5` | `v2.0.0` | Underperformed `K=3, stop=0.85` | Kept `K=3, stop=0.85` |
| `RADIANCE_ML5_MTP_SHEXP_OVERLAP=1` | `v2.0.0` | Faulted on MTP | Kept OFF |
| `RADIANCE_PARTIAL_STAGE_MAX_MIB=256` | `v2.0.0` | Regressed `p2k5` (`529.1` vs `590.8`) | Opt-in default `0` |
| `RADIANCE_CPUTAIL_DN_CHUNK=64` | `v2.1.0` | `42.34` vs `47.43 tok/s` (`DN_CHUNK=32`) | Kept `32` |
| `RADIANCE_CPU_TAIL_GPU_SHARE=2` | `v2.1.0` | `35.01` vs `47.43 tok/s` (`GPU_SHARE=1`) | Kept `1` (`MIN_HOST=5`) |
| `K=4, draft-depth-stop=0.80` | `v2.1.0` | `42.78` vs `47.43 tok/s` (`K=3 s85`) | Kept `K=3 s85` (`K=4 s85` queued for `v2.2.0` after `cArRmsNorm`) |
| `presence_penalty=0.1` (`9D` probe) | `v2.1.0` | Worse chattiness (`17.2K` vs `15.3K` chars, `105.9s` vs `95.6s`) | Kept `0.0` |
| `K=4, draft-depth-stop=0.85` (post-reclaim) | `v2.2.0` | `51.76 med / 53.33 pk` warm vs `K=3` `59.26 / 59.45` (`-7.50 tok/s`) | Kept `K=3, stop=0.85` |
| `draft-hybrid: off` | `v2.2.0` | `48.56 / 48.23` vs `lag=0` `51.43 / 49.13` & `suf=on` `51.49 / 48.96` | Kept `draft-hybrid: on` |
| `RADIANCE_CPU_TAIL_THREADS=22` | `v2.2.0` | `47.94 / 45.66` vs `23` workers | Kept `23` |
| `draft-depth-lag: 0, stop=0.75` | `v2.2.0` | `47.62 / 46.76` vs `stop=0.85` `51.80 / 50.54` & `lag0_suf` `52.84 / 52.25` | Kept `lag=0, stop=0.85, suf=on` |
| `RADIANCE_THINK_HESITATION_MAX_NGRAM_REPEAT=3` (`H1`) | `v2.3.0` | `3/4` cyber (`sigma_yara_ps` empty), `bit_identical=False` vs `H0` `4/4, True` | Kept `H0` (`hes=0, sc=0.70, pen_skip=0`) |
| `RADIANCE_CPUTAIL_PF_MODE=1 / 2` | `v2.3.0` | `58.32 / 61.08` vs `PF_MODE=0` `66.96` dec_med | Kept `PF_MODE=0` (`wr+8 T0`) |
| Unconditional `CPU_TAIL_BALANCE=1` (`rows <= 16`) | `v2.4.0` | `-5.3%..-8.7%` decode/`c=2`/`114.5K` (`2–4` PCIe zero-copy experts) | Gated via `RADIANCE_CT_BAL_MIN_ROWS=16` |
| `RADIANCE_HEAT_DRAFT_MULT=3.0` | `v2.4.0` | Compounded `DRAFT_RESIDENCY_MULT=3.0` (`9.0×`), `L92` `123 → 228` units | Set `RADIANCE_HEAT_DRAFT_MULT=1.0` |
| `RADIANCE_MOE_RUN_K3584_MAX_T=80` & `GU_K1536=1` | `v2.4.0` | `+33..38%` slower at `T=40..80` (`48`-block vs 64-WGP `MX_SMALL_AG32`) | Restored `MAX_T=32`, opt-in `GU_K1536=0` |
| `RADIANCE_GEMM_I8A8_WIDE_OPT=1` (`SB=256, KW=2`) | `v2.4.0` | `+9.5%` slower GDP `N=15360`, `+20.6%` SDSA `N=4608`, K-order shift | Opt-in `RADIANCE_GEMM_I8A8_WIDE_OPT=0` |
| `RADIANCE_ML5_EARLY_ROUTED_PREP=2` vs `1` | `v2.4.0` | `63.74` vs `68.65 tok/s` (`-4.91`) under `GPU_MAX_HW_QUEUES=1` | Defaulted `RADIANCE_ML5_EARLY_ROUTED_PREP=1` |
| `RADIANCE_CPU_TAIL_FUSE_AB=1` & `MTP_FP8_KV=1` | `v2.4.0` | `72.63` / `63.78` vs `75.52` in Window #13B | Kept OFF |

---

## Hardware Requirements, Memory Topology & Cache-Hierarchy Map

### Reference Machine Specification

| Component | Specification |
|---|---|
| **GPUs** | **2 × AMD Radeon AI PRO R9700**, `gfx1201` (RDNA 4, Wave32, TP=2), **`31.86 GiB` VRAM & `64 MiB` MALL/card**, `235 W` / `-70 mV` UV |
| **CPU** | **2 × Intel Xeon Platinum 8160** (Skylake-SP), `48C/96T`, `AVX-512F/BW`, **no VNNI/BF16** (`--cpuset-cpus=0-95`) |
| **Host RAM** | **`754.5 GiB` DDR4** (`12` channels, Dual-NUMA `2 MiB` THP, `vm.compact_unevictable_allowed=0`) |
| **PCIe Interconnect** | **2 × PCIe Gen3 ×16 (`8.0 GT/s`)** host/peer uplinks (`~13.2 GB/s/card`) |
| **Host OS & Stack** | **Ubuntu 26.04.1 LTS**, `amdgpu.cwsr_enable=0`, **ROCm `10.1.0-full`**, **Rust `1.99.0`** |
| **Container Image** | `ghcr.io/drwolfen/nemochonk-flash-422b-r9700-radiance:v2.4.0` (`sha256:2d33bfd0b43cf4675619f48c090bf25ea407da5f19e490cc2669c3aee0dee8c0`, non-root `65532:65532`, `--group-add 44 --group-add 992`) |

### Minimum & Recommended Hardware Requirements

- **GPUs & VRAM:** **2 × `32 GiB` `gfx1201` (RDNA 4) GPUs** (TP=2) for `2 × 393,216` (`384K`) context recommended (`2 × 262,144` benchmark baseline, `fp8` KV) and `32K/16K` spanned prefill.
- **Minimum RAM Floor:** **`>= 256 GiB` DDR4/DDR5** minimum (`226.72 GiB` model weights + OS); **`>= 512+ GiB` Dual-NUMA ECC RAM** strongly recommended for `--host-pool-mib 245760` (`240 GiB` pinned expert pool) + `64 GiB` prefix cache + `17.9 GiB` (`256` checkpoint slots) + OS/page-cache headroom (use `32 GiB` / `128` slots on `384 GiB` hosts).
- **Storage:** **`>= 260 GiB` fast NVMe** for serving (`~500 GiB` temporarily during split-part download and reassembly).
- **Host Kernel / ROCm Prerequisites:** `amdgpu.cwsr_enable=0`, `2 MiB` transparent hugepages (`THP`) enabled, `sudo sysctl -w vm.compact_unevictable_allowed=0`, `--ulimit memlock=-1 --ulimit stack=67108864`, `--ipc=host`, and `--group-add` matching host `video`/`render` GIDs (`44`/`992`).

#### Minimum CPU Floor & Runtime Multi-ISA Dispatch

Every release binary compiles baseline C++ and Rust (`librad_rust.a`) with `-DRAD_CPU_ARCH=portable` (`RUSTFLAGS="-C target-cpu=x86-64 -D warnings"`, statically verified by `scripts/audit_cpu_isa.py --mode portable`: **`0` violations**) so the container never traps with `SIGILL`. At runtime, `CPU-TAIL` dispatches to the highest SIMD tier supported by the host CPU:

| Tier | Build / Dispatch | Required Features | Compatible Intel Families | Compatible AMD Families |
|---|---|---|---|---|
| **Portable Floor (`SSE2`)** | Release default (`portable`) | `x86-64` (`SSE2`) | Core 2, Nehalem, Westmere, pre-AVX Xeons | K8 / K10, older Opteron |
| **`AVX2 + FMA + F16C`** | Runtime dispatch | `AVX2, FMA, F16C` | Haswell–Comet Lake (`Xeon E5 v3/v4`), Alder/Raptor/Arrow Lake | Zen 1–3 (`Ryzen 1000–5000`, `EPYC 7001/7002/7003`) |
| **`AVX-512F/BW` (Tested)** | Runtime dispatch | `AVX-512F, AVX-512BW, FMA` | **Skylake-SP** (Xeon Platinum 8160), Cascade Lake, Cooper Lake | Covered below under `VNNI/VBMI` |
| **`AVX-512 VNNI/VBMI`** | Runtime dispatch | `+ VNNI / VBMI` | Ice Lake-SP, Sapphire/Emerald/Granite Rapids | Zen 4 / Zen 5 (`Ryzen 7000–9000`, `EPYC 9004/9005`) |

> **Practical platform note:** Serving a `422B` MoE model (`226.72 GiB` container) with `CPU-TAIL` (`23` workers/rank) favors multi-channel DDR4/DDR5 server platforms with `>= 32–48+` cores, `>= 384 GiB` RAM, and dedicated PCIe x16 slots per R9700.

### Per-Card VRAM & Hardware Cache-Hierarchy Map (`v2.4.0` Live Ledger)

| Tier / Subsystem | Capacity / Bandwidth | `v2.4.0` (`32K/8K`, `ERP=1`, `SHEXP=2`) Measured State |
|---|---|---|
| **RDNA 4 VGPR / Scratch** | `256` VGPRs / Wave32 | **`0` new or increased spills** (`docs/v2_4_p2/elf_spill_diff.txt`); chunked `ct_post_k` LDS **`29,460 B` (`<= 48 KiB`, `0` spill)** |
| **RDNA 4 MALL (L3)** | `64 MiB` / card | Preserved for VRAM-resident MoE experts; `GDP_CHUNK_SCRATCH_MAX_M=4096` zero-scratch fallback handles `T > 4096` |
| **GDDR6 VRAM (Total)** | `31.86 GiB` / card | `already held`: **`552.94 MiB`** (`-543 MiB/card`) · `activation arena`: **`6.74 GiB`** (`-1.10 GiB`; `216.5 MiB` @ `<=256`, `3.18 GiB` @ `<=8192`, `82.19 MiB` scratch) · `hardware queues`: `266.10 MiB` · `elastic`: **`16.43 GiB`** (**`6.91 GiB` perm experts `+2.05 GiB`** + `4.94 GiB` staging `>8192t` + `4.59 GiB` `fp8` KV for `2 × 262,144`) · `2,089` lent slots (`11.38 GiB`), **`22.64 GiB/card` decode cap** |
| **PCIe Gen3 ×16** | `8.0 GT/s` (`~13.2 GB/s`/card) | Bypassed during decode (`CT_BAL_MIN_ROWS=16`); dynamic balancer splits `17..8192` prefill (`4.0K 3.09×`, `6.0K 2.46×`, `3.2K` `ar_wres` `9.3×` faster); `stage_min=8193` + `v_row_p64=0.07f` lifts `33K–130K` **`+9.1%..+12.0%`** |
| **Dual-NUMA DDR4** | `754.5 GiB` (`12` ch) | Rank 0: `8` extents (Node 0, `23` workers) · Rank 1: `2` extents (Node 1, `23` workers) · **`549.2 / 550.5 us/L @ 62.9 / 62.7 GB/s`**, **`1.3 us` skew**, **`0` merge timeouts** (`447K` layers) |
| **Verification Gates** | Automated CI + GPU | **`232/232` CTests**, **`0` `audit_cpu_isa.py` violations**, **`0` new ELF spills**, **`CPU_TAIL_CHECK=1` (`8K`, `107K` rows/rank)**, **`10/10` IQ**, **`4/4` cyber (`high` & `low`, `0` refusals)**, **`2/2` tools**, **`3/3` Hermes stress**, `temps_peak: [94.0, 105.0]°C` |

---

## Step-by-Step Quickstart

### 1. Download, Verify & Reassemble Pre-Converted Weights (Hugging Face)

```bash
hf download Muoniolalusta/NemoChonk-Flash-422B-A24B-Derisked-Radiance-IQ8R-MXFP4 \
  --local-dir /mnt/fast-storage/NemoChonk-Flash-422B-Derisked-rad

cd /mnt/fast-storage/NemoChonk-Flash-422B-Derisked-rad
sha256sum -c SHA256SUMS.parts
cat nemochonk-flash-derisked-iq8r-mxfp4.rad.part-* > nemochonk-flash-derisked-iq8r-mxfp4.rad
sha256sum -c SHA256SUMS
rm -f nemochonk-flash-derisked-iq8r-mxfp4.rad.part-*
```

### 2. Optional: Self-Convert with `rad-convert`

```bash
docker run --rm \
  -v /path/to/Blackfrost-NemoChonk-Derisked:/src:ro \
  -v /mnt/fast-storage/NemoChonk-Flash-422B-Derisked-rad:/out \
  ghcr.io/drwolfen/nemochonk-flash-422b-r9700-radiance:v2.4.0 \
  rad-convert --src /src --out /out/nemochonk-flash-derisked-iq8r-mxfp4.rad \
    --recipe /opt/radiance/share/radiance/recipes/nemochonk-flash-tier0-iq8r-mxfp4.recipe
```

### 3. Recommended `/models/radiance.yaml` (`v2.4.0`)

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
    reasoning-effort-budgets:
      low:
        max-tokens: 2048
      high:
        max-tokens: 8192
      max:
        max-tokens: 16384
    max-model-len: 393216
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
    prefix-cache-mib: 65536
    checkpoint-policy: keep-all
    checkpoint-slots: 256
    checkpoint-interval: 16384
    prefix-resume: nearest
    prefix-cache-save: /models/pcache-nemochonk-v220.bin
    num-speculative-tokens: 3
    draft-coupling: "on"
    draft-depth: adaptive
    draft-depth-stop: 0.85
    draft-depth-lag: 0
    draft-hybrid: "on"
    draft-expert-placement: balanced
    draft-suffix: "on"
    expert-profile: /models/nemochonk-expert-profile.json
    plugin-options:
      mistrallarge5:
        expert-split: width
        draft-vocab: /models/nemochonk-draft-vocab.txt
        draft-vocab-rows: 49152
        shortcut-overlap: "auto"
```

> **Context Sizing (`256K` vs `384K` vs `512K`):** **`384K` (`393216`, `max-num-seqs: 2`)** is the sweet spot for long-running agentic sessions on 2× 32 GiB R9700. With `40` constant-state Gated DeltaProduct layers and `12+1` FP8 SDSA layers (`8.86 KiB/tok/card`), raising context from `256K` to `384K` allocates `6.80 GiB` KV (`786,512` tok) while retaining `4.46 GiB/card` permanent experts (`819` slots), `5.06 GiB` staging, and `22.49 GiB/card` lent decode cap (vs `4.59` / `6.91` / `4.94` / `22.64 GiB` at `256K`). In live agentic runs, `262K–298K` turns sustained `50.6 tok/s` median (`66.5` peak) decode and `1.18–1.44K tok/s` warm prefill, extended compaction runway **`1.91×`** (`195K → 306K` trigger with `max_tokens: 32768` and `compression.threshold: 0.85`), and eliminated `no_snapshot` prefix-cache cuts (`checkpoint-slots: 256`, `prefix-cache-mib: 65536` = `7.57M` tokens). Keep `256K` (`262144`) for maximum cold/tail-prefill permanent experts (`6.91 GiB`) or `384 GiB` RAM hosts. Avoid `>= 512K` at `max-num-seqs: 2` unless longer runway outweighs dropping permanent experts to `2.47 GiB`, and avoid `--kv-streaming` on agentic workloads because it forces `prefix-cache-mib: 0`.

### 4. Run with Docker

> The container runs as non-root UID/GID `65532:65532`. Pass `--group-add 44 --group-add 992` (`video` and `render` host GIDs) so HIP can open `/dev/kfd` and `/dev/dri`. All `v2.4.0` `ENV` flags below are baked into `:v2.4.0`.

```bash
docker pull ghcr.io/drwolfen/nemochonk-flash-422b-r9700-radiance:v2.4.0

docker run -d --name nemochonk-radiance \
  --device=/dev/kfd --device=/dev/dri \
  --group-add 44 --group-add 992 \
  --ipc=host --ulimit memlock=-1 --ulimit stack=67108864 \
  --security-opt seccomp=unconfined \
  --cpuset-cpus=0-95 \
  -p 8000:8000 \
  -v /mnt/fast-storage/NemoChonk-Flash-422B-Derisked-rad:/models \
  ghcr.io/drwolfen/nemochonk-flash-422b-r9700-radiance:v2.4.0 \
  --config /models/radiance.yaml
```

### 5. Built-in Image `ENV` Defaults ([`Dockerfile`](Dockerfile))

| Variable(s) | Default | Role |
|---|---|---|
| `GPU_MAX_ALLOC_PERCENT` / `GPU_MAX_HEAP_SIZE` / `GPU_MAX_HW_QUEUES` | `100` / `100` / `1` | Full-card VRAM allocations & deterministic single-queue AQL dispatch on R9700 |
| `RADIANCE_DUAL_NUMA_POOL` / `RADIANCE_PLE_NUMA_THP` / `RADIANCE_KFD_PREFLIGHT` | `1` / `1` / `1` | Dual-NUMA `2 MiB` THP host pool + KFD topology preflight |
| `RADIANCE_CPU_TAIL` / `THREADS` / `PF` / `BALANCE` / `CT_BAL_MIN_ROWS` | `1` / `23` / `2` / `1` / `16` | Skylake-SP `AVX-512BW` MXFP4 `CPU-TAIL` + dynamic balancer (`rows > 16`, `p64=0.07f`) |
| `RADIANCE_CPU_TAIL_PREFILL_MAX` / `PREFILL_MAX_EXPERT_ROWS` | `8192` / `24` | `8192`-row tail-prefill window with chunked `ct_post_k` (`29,460 B` LDS, `0` spills) |
| `RADIANCE_CPUTAIL_WROWS4_MAX_NG` / `DN_CHUNK` / `WIDE_R` / `PF_MODE` | `128` / `32` / `1` / `0` | `WRows=4`, `w2` chunk `32`, `R8_2W`/`R16_1W` wide-R kernels, `wr+8 T0` prefetch |
| `RADIANCE_CPU_TAIL_GPU_SHARE` / `GPU_MIN_HOST` | `1` / `5` | Decode hybrid split (`rows <= 16`): steer top-1 host expert to GPU zero-copy |
| `RADIANCE_HOST_WAIT_SPIN_US` / `MOVER_DEFER_BUSY` / `MOVER_SKIP_STAGED` | `150` / `1` / `1` | Low-latency `cwsr_enable=0` host wait & DMA/stager pacing |
| `RADIANCE_PREFILL_STAGE_MIN_ROWS` / `STAGER_MAX_FRAC` / `ARENA_HOLD_MS` / `MIN_LEVEL` | `8193` / `85` / `50` / `256` | Skip staging on `<=8K` deltas, cap stager ring, fast arena release & `256`-row level |
| `RADIANCE_ML5_{MOE,DENSE,SHEXP}_PASS_ROWS` / `GDP_PASS_ROWS` / `MM_PLANE_MAX_ROWS` | `8192` / `4096` / `4096` | Row-chunked FFN & zero-sync GDP scratch (`+2.05 GiB/card` perm experts, `-1.10 GiB` arena) |
| `RADIANCE_ML5_EARLY_ROUTED_PREP` / `SHEXP_OVERLAP` | `1` / `2` | Pre-mixer Lane-0 `CPU-TAIL` wake + narrow-only (`T <= 64`) shared-expert overlap |
| `RADIANCE_AR_WRES_REG_MAX_N` / `GDP_CHUNK_SCRATCH_MAX_M` | `8192` / `4096` | Register-resident `n=5632` `ar_wres_i8g` + capped `gdp_chunk` scratch (`82.19 MiB`) |
| `RADIANCE_MOE_SHORT_K_WIDE_N` / `MOE_RUN_K3584` / `MAX_T` / `GU_K1536` / `WIDE_OPT` | `1024` / `1` / `32` / `0` / `0` | Zero-spill `K=3584` MXFP4 run kernel gated to `T <= 32`; opt-in `GU_K1536` & `WIDE_OPT` |
| `RADIANCE_DRAFT_RESIDENCY_MULT` / `HEAT_DRAFT_MULT` | `3.0` / `1.0` | Balanced MTP expert residency without double-multiplying `L92` |
| `RADIANCE_SPEC_RECOVERY_V2` / `ADAPTIVE_COST_RESCALE` / `SPEC_QUAD_PRIOR` | `1` / `1` / `1` | Speculative step-cost calibration & quadratic draft prior |
| `RADIANCE_SUFFIX_GATE_V2` / `SAM_PROGRESSION` | `1` / `1` | Adaptive suffix preemption gate & live `DigitVocabTable` progression (`92–103 tok/s`) |
| `RADIANCE_DRY_{GEN_ONLY,RESET_ON_THINK_CLOSE,SKIP_CONSTRAINED,SKIP_THINK}` | `1` | DRY isolation + Hermes path-elision & `<think>` register-counting guards |
| `RADIANCE_THINK_FREEZE_BREAKER` / `SOFT_CLOSE_FRAC` / `MAX_FRAC` / `RECOVER_UNCLOSED_THINK_JSON` | `1` / `0.70` / `0.75` / `1` | Loop breaker, `<think>` soft-close, proportional `max_tokens` thinking cap (`v2.5.0`) & stranded JSON recovery |

### 6. Recommended Sampling, Tiered Reasoning & Agent/Harness Settings

These settings apply to any OpenAI-compatible agent or harness (Hermes Agent, LangGraph, OpenCode, Codex, CrewAI, or custom tool loops). They pair fast interactive orchestration with deep, budgeted reasoning on delegated work.

#### Core Sampling & Runtime Parameters

| Parameter | Recommended Value | Rationale |
|---|---|---|
| `temperature` | `1.0` | Mistral's native sampling temperature for NemoChonk-Flash-422B. |
| `top_p` | `1.0` | Disables nucleus clipping; lets `min_p` shape the tail cleanly. |
| `top_k` | `0` | Disabled; avoids truncating rare code/symbol tokens. |
| `min_p` | `0.005` | Native probability floor; prunes low-confidence drift without harming precision. |
| `presence_penalty` | `0.0` | Avoids penalizing repeated identifiers, paths, and syntax. In the `9D` probe, `0.0` beat `0.1` on hesitation and latency. |
| `dry_multiplier` | `0.0` | Disabled by default. Loop protection is handled instead by `RADIANCE_THINK_FREEZE_BREAKER=1`, `RADIANCE_THINK_SOFT_CLOSE_FRAC=0.70`, and `RADIANCE_THINK_MAX_FRAC=0.75` (DRY guards stay active if a caller enables DRY). |
| `repeat_last_n` | `128` | Window used if a caller opts into repetition penalties. |
| `context_length` | `393216` | Matches the recommended `384K` FP8 KV serving window (`max-model-len: 393216`; use `262144` for the `256K` high-prefill-residency baseline). |
| `max_tokens` | `32768` | Leaves ample room for final answers and large tool payloads above the `16,384`-token `max` reasoning budget. |
| `supports_vision` / `image_input_mode` | `true` / `native` | Uses the built-in BF16 Pixtral vision tower with SHA-256 image embedding caching. |
| `compression.threshold` | `0.85` | Delays compaction until 85% of usable input (`(393,216 - 32,768) × 0.85 = 306,380` tokens at `384K` — **`1.91×`** more runway than `194,969` at `256K`). |
| `auxiliary.compression.context_length` | `>= 512000` (`1048576` rec.) | Prevents harnesses (e.g., Hermes Agent) from silently auto-lowering the compaction trigger down to a stale `262144` summarizer pin. |
| `display.interim_assistant_messages` | `false` | Suppresses noisy mid-loop commentary between tool rounds. |

> **Why `low` + `thinking_token_budget: 2048` for interactive loops (`9D` Probe):** Switching default interactive turns from unbounded/high reasoning (`high_b4096`) to `reasoning_effort: "low"`, `thinking_token_budget: 2048`, `presence_penalty: 0.0` cut reasoning characters by **`-61.8%`**, hesitation hits by **`-71.0%`**, and wall latency by **`2.11×`**, while improving probe accuracy **`3/4 → 4/4`**.

#### Native Reasoning Ladder & Server-Side Budgets

NemoChonk-Flash uses Mistral's Tekken v15 `[MODEL_SETTINGS]` template, which accepts strictly **`low`**, **`high`** (model default), and **`max`**. There is no thinking-off mode: `none`, `minimal`, and `enable_thinking: false` all render `low`. Radiance maps OpenAI aliases via `reasoning-effort-map` (`medium → high`, `auto → high`, `xhigh → max`) and enforces per-effort caps via `reasoning-effort-budgets` together with `RADIANCE_THINK_MAX_FRAC=0.75` (caps `thinking_budget` to `floor(max_tokens × 0.75)` when `max_tokens >= 128`, reserving room for the visible reply after `</think>` in `v2.5.0`), `RADIANCE_THINK_SOFT_CLOSE_FRAC=0.70` (closes on the next newline once 70% of effective budget is reached), and `RADIANCE_THINK_FREEZE_BREAKER=1`:

| Effective Effort | Server Budget (`max-tokens`) | Soft-Close (`70%`) | Typical Turn Time (`58–66 tok/s`) | Recommended Role |
|---|---:|---:|---:|---|
| **`low`** | `2048` | `1,433` | `2–12 s` | Interactive orchestrator, tool loops, quick edits, retrieval, vision queries. |
| **`high`** | `8192` | `5,734` | `12–65 s` | **Default for delegated heavy tasks:** architecture, root-cause debugging, security/RE review, cross-file verification. |
| **`max`** | `16384` | `11,468` | `45–210 s` | Peak intelligence tier (Artificial Analysis `40.4`): hardest multi-hop traces, formal proofs/algorithms, deep audits. Use selectively. |

#### Tiered Reasoning Architecture (Fast Orchestrator + Dynamic Escalation)

Run the **main interactive orchestrator at `low`**, set the **default heavy subagent route to `high`**, and let the orchestrator dynamically select **`low`**, **`high`**, or **`max`** per task (plus optional lighter/smaller models if your cluster runs them):

- **Critical client wire pitfall:** Do **not** hardcode `reasoning_effort` or `thinking_token_budget` inside static `extra_body` / request-override blocks on the main orchestrator provider. Many OpenAI-compatible SDKs and harnesses merge `extra_body` last, which silently overwrites top-level `reasoning_effort` (breaking runtime switches such as `/reasoning high`) and overrides Radiance's server-side `reasoning-effort-budgets`.
- **Why subagent escalation is prefix-cache friendly:** Tekken v15 emits `[MODEL_SETTINGS]{"reasoning_effort": "<level>"}[/MODEL_SETTINGS]` *after* `[SYSTEM_PROMPT]` + `[AVAILABLE_TOOLS]` and *before* the first `[INST]` user turn. Fresh subagents at `high` or `max` reuse the cached system+tool prefix, whereas changing `reasoning_effort` mid-session invalidates cached KV for every turn after Turn 0.
- **Timeout floor:** Set delegated child/subagent timeouts to **`>= 1200 s`** so multi-turn `high` and `max` workers finish cleanly without premature cancellation.
- **Provider ordering note:** When exposing multiple provider entries that share the same `base_url` and `model` (one clean orchestrator route plus per-tier budget routes), keep the unpinned orchestrator entry **first** so `provider: custom` lookups match it before any budgeted subagent alias.

#### Multi-Turn Reasoning History Policy

Strip prior-turn `reasoning_content` / `reasoning` fields **strictly before the active turn's `user` message** (keeping reasoning intact across tool calls *within* the active turn). This preserves **`~96–100%` KV prefix-cache hit rates** during active tool loops while preventing `3–8×` context bloat on later user turns when subagents or escalated turns run at `high` or `max`.

#### Generic Reference Configuration (Hermes Agent `config.yaml`)

Replace `<radiance-host>` with your Radiance endpoint (and optionally add smaller `micro`/`light` routes for trivial jobs):

```yaml
model:
  provider: custom
  base_url: http://<radiance-host>:8000/v1
  default: nemochonk-flash-422b-derisked
  context_length: 393216
  max_tokens: 32768
  supports_vision: true
  temperature: 1.0
  top_p: 1.0
  top_k: 0
  min_p: 0.005
  presence_penalty: 0.0

providers:
  # 1. Orchestrator route MUST come first.
  #    Do NOT put reasoning_effort or thinking_token_budget in extra_body here:
  #    agent.reasoning_effort and runtime /reasoning switches control top-level
  #    reasoning_effort, and Radiance applies reasoning-effort-budgets server-side.
  local-heavy:
    api_key: not-needed
    base_url: http://<radiance-host>:8000/v1
    context_length: 393216
    model: nemochonk-flash-422b-derisked
    extra_body:
      chat_template_kwargs:
        enable_thinking: true
      temperature: 1.0
      top_p: 1.0
      top_k: 0
      min_p: 0.005
      presence_penalty: 0.0
      repeat_last_n: 128
      dry_multiplier: 0.0

  # 2. Explicit per-tier subagent routes (optional defense-in-depth budgets).
  local-heavy-low:
    api_key: not-needed
    base_url: http://<radiance-host>:8000/v1
    context_length: 393216
    model: nemochonk-flash-422b-derisked
    extra_body:
      chat_template_kwargs:
        enable_thinking: true
      temperature: 1.0
      top_p: 1.0
      top_k: 0
      min_p: 0.005
      presence_penalty: 0.0
      repeat_last_n: 128
      dry_multiplier: 0.0
      thinking_token_budget: 2048

  local-heavy-high:
    api_key: not-needed
    base_url: http://<radiance-host>:8000/v1
    context_length: 393216
    model: nemochonk-flash-422b-derisked
    extra_body:
      chat_template_kwargs:
        enable_thinking: true
      temperature: 1.0
      top_p: 1.0
      top_k: 0
      min_p: 0.005
      presence_penalty: 0.0
      repeat_last_n: 128
      dry_multiplier: 0.0
      thinking_token_budget: 8192

  local-heavy-max:
    api_key: not-needed
    base_url: http://<radiance-host>:8000/v1
    context_length: 393216
    model: nemochonk-flash-422b-derisked
    extra_body:
      chat_template_kwargs:
        enable_thinking: true
      temperature: 1.0
      top_p: 1.0
      top_k: 0
      min_p: 0.005
      presence_penalty: 0.0
      repeat_last_n: 128
      dry_multiplier: 0.0
      thinking_token_budget: 16384

agent:
  reasoning_effort: low
  image_input_mode: native
  max_turns: 500
  local_stream_stale_timeout: 900

compression:
  enabled: true
  threshold: 0.85

auxiliary:
  compression:
    provider: openrouter
    model: <your-1m-capable-summarizer-model>
    context_length: 1048576
    max_tokens: 16384

display:
  interim_assistant_messages: false

delegation:
  model: nemochonk-flash-422b-derisked
  provider: local-heavy
  context_length: 393216
  reasoning_effort: high
  child_timeout_seconds: 1200
  max_concurrent_children: 2
  backend: model_map
  backends:
    model_map:
      default: heavy-high
      # Ordered cheapest -> strongest so routing skills escalate monotonically.
      # Prepend optional smaller/faster routes (e.g., micro/light) before heavy-low.
      options:
        - name: heavy-low
          description: "Fast NemoChonk-Flash-422B (effort low, thinking_token_budget 2048 / soft-close 1433): quick heavy edits, large-context (>60k) summaries, or native PNG/SVG vision on 384k ctx."
          provider: local-heavy-low
          model: nemochonk-flash-422b-derisked
          reasoning_effort: low
        - name: heavy-high
          description: "Default heavy NemoChonk-Flash-422B (effort high, thinking_token_budget 8192 / soft-close 5734): deep reasoning, architecture, root-cause debugging, security/RE review, multimodal analysis, and cross-file verification on 384k ctx."
          provider: local-heavy-high
          model: nemochonk-flash-422b-derisked
          reasoning_effort: high
        - name: heavy-max
          description: "Exhaustive NemoChonk-Flash-422B (effort max / AA 40.4 peak tier, thinking_token_budget 16384 / soft-close 11468): hardest multi-hop root-cause traces, formal proofs/algorithms, and critical deep audits on 384k ctx (slow 1.5-4 min/turn; use selectively)."
          provider: local-heavy-max
          model: nemochonk-flash-422b-derisked
          reasoning_effort: max
```

#### Harness Adaptation Checklist (Any Agent / SDK)

1. **Keep sampling native:** Send `temperature=1.0`, `top_p=1.0`, `top_k=0`, `min_p=0.005`, `presence_penalty=0.0`, `dry_multiplier=0.0`, and `max_tokens=32768`.
2. **Use top-level `reasoning_effort` only:** Send `low`, `high`, or `max` as a top-level request field; never pin `reasoning_effort` inside static `extra_body` overrides.
3. **Let the server manage budgets:** Configure `reasoning-effort-budgets` in `radiance.yaml` (`low: 2048`, `high: 8192`, `max: 16384`) and avoid sending a single flat `thinking_token_budget` on orchestrator calls.
4. **Separate orchestration from deep work:** Run the interactive loop at `low`, default delegated workers to `high`, and expose `low` / `high` / `max` routes ordered cheapest to strongest.
5. **Preserve KV cache across tool loops:** Never toggle `reasoning_effort` mid-session; escalate by spawning a fresh worker. Strip prior-turn reasoning only at new user-turn boundaries.
6. **Budget for long `high`/`max` turns:** Set `max_tokens >= 32768`, stream stale timeout `>= 900 s`, and worker/child timeout `>= 1200 s`. Match `max_concurrent_children` to `max-num-seqs: 2`.
7. **Match summarizer context to the serving window:** When running `max-model-len: 393216`, set `auxiliary.compression.context_length >= 512000` (e.g., `1048576` with a 1M-capable model) so the harness does not silently auto-lower the compaction trigger to a stale `262144` pin, and pair with `checkpoint-slots: 256` and `prefix-cache-mib: 65536` to avoid `no_snapshot` cache cuts.

### 7. Build & Test from Source

```bash
git clone https://github.com/drwolfen/nemochonk-flash-422b-r9700-radiance.git
cd nemochonk-flash-422b-r9700-radiance
bash docker/build.sh -t 'gfx1201' -j 32 -J 8 -B 3
```

See [`docs/benchmarks-v2.4.0.md`](docs/benchmarks-v2.4.0.md), [`docs/retrospective-v2.4.0.md`](docs/retrospective-v2.4.0.md), [`docs/benchmarks-v2.3.0.md`](docs/benchmarks-v2.3.0.md), [`docs/benchmarks-v2.2.0.md`](docs/benchmarks-v2.2.0.md), [`docs/benchmarks-v2.1.0.md`](docs/benchmarks-v2.1.0.md), and [`CHANGELOG.md`](CHANGELOG.md).

---

## Credits

### Upstream Engine & All Ported PR Contributors
- **Yoshi Exeler / StillDeadcode** — Upstream [**`StillDeadcode/radiance`**](https://codeberg.org/StillDeadcode/radiance) (`Apache-2.0`; core C++/Rust/AQL inference engine, `.rad` container format, `mistrallarge5` plugin, `libr4d`/`libgeneric`/`libref`/`libquant`, `CPU-TAIL` framework, and `v2.13.0` base).
- **Constantin** — PRs [`#1643`](https://codeberg.org/StillDeadcode/radiance/pulls/1643) (Pixtral stage lead rank), [`#1644`](https://codeberg.org/StillDeadcode/radiance/pulls/1644) (`h128` 1-pass WMMA FlashAttention), and [`#1645`](https://codeberg.org/StillDeadcode/radiance/pulls/1645) (`M>=2048` `gemm_bf16_nt_tiled` band sweep).
- **`gregnetau`** — PRs [`#1673`](https://codeberg.org/StillDeadcode/radiance/pulls/1673) (`MADV_NOHUGEPAGE` after pin) and [`#1681`](https://codeberg.org/StillDeadcode/radiance/pulls/1681) (ROCr shared host range lock & page-move warning).
- **`baKon`** — PR [`#1680`](https://codeberg.org/StillDeadcode/radiance/pulls/1680) (`--prefill-staging off` in-place pooled expert reads).
- **`meow`** — PRs [`#1684`](https://codeberg.org/StillDeadcode/radiance/pulls/1684) (TP4 `g128` `fc2` shard), [`#1685`](https://codeberg.org/StillDeadcode/radiance/pulls/1685) (`score8` DSA decode/prefill), [`#1687`](https://codeberg.org/StillDeadcode/radiance/pulls/1687) (unrolled wide-residual loops), [`#1716`](https://codeberg.org/StillDeadcode/radiance/pulls/1716) (opt-in `g256` `relu2_clamped_had_quant_i8g`), and [`#1752`](https://codeberg.org/StillDeadcode/radiance/pulls/1752) (per-class adaptive mover demand).
- **Hero** — PRs [`#1702`](https://codeberg.org/StillDeadcode/radiance/pulls/1702) (LUT-free MXFP4 `K=2048` decode run kernel) and [`#1761`](https://codeberg.org/StillDeadcode/radiance/pulls/1761) (`gemm_8a8_prefill` fused unbias+scale FMA).
- **Brad (`bradAGI`)** — PRs [`#1703`](https://codeberg.org/StillDeadcode/radiance/pulls/1703) (flattened 2D `gfx12` TTMP7 grids) and [`#1705`](https://codeberg.org/StillDeadcode/radiance/pulls/1705) (`r4dchain` on decode conv/router/norm-join/DSA).
- **Erik Andersen** — PRs [`#1710`](https://codeberg.org/StillDeadcode/radiance/pulls/1710) (coded 2-rank AR & `r4d_selftest` fused read-port sum order) and [`#1758`](https://codeberg.org/StillDeadcode/radiance/pulls/1758) (`gemm_nt_q_gated` `i8a8h` pre-quant rotation).
- **Dennis Hermsmeier** — PRs [`#1730`](https://codeberg.org/StillDeadcode/radiance/pulls/1730) (BF16 sigmoid router prefetch) and [`#1731`](https://codeberg.org/StillDeadcode/radiance/pulls/1731) (chain draft GDP anchor trim).
- **`Sergey7210`** — PR [`#1751`](https://codeberg.org/StillDeadcode/radiance/pulls/1751) (recycle prefill slots on skipped tail op).

### Sibling Forks, Ecosystem & Research References
- **[`drwolfen/ling-3.2-flash-r9700-radiance`](https://github.com/drwolfen/ling-3.2-flash-r9700-radiance)** (`v3.4.0` + `v3.5.0`) — Full parity source for Hermes DRY/think/JSON guards, 4-bucket ctx draft depth, `balanced` draft placement, `StepCost` V2 / quad prior, `SuffixGate` V2, `SAM_PROGRESSION`, `15`-crate Rust workspace, and `v3.5.0` lessons/fixes (`7c172df0`, `83b0ef93`, `d139a59d` pcache/`.bak` + `mem_test` + GBNF parity caution, `afb600c2` `r4d_gemm_8a8_prefill.h` spill fix, `c118766b` `prefault()` `mmap_lock` convoy fix, `f5ff3015` hesitation `min_tokens=384` safety floor).
- **[`drwolfen/deepseek-v4.1-flash-r9700-affinity`](https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity)** — Dual-NUMA `2 MiB` THP + KFD lock budgeting, `cwsr_enable=0` spin-wait discipline, `SpecRecovery` / `SuffixGate` ideas, and benchmark/README standards.
- **`drwolfen/qwen3.8-flash-next-r9700-radiance` & `drwolfen/qwen4-35b-a3b-r9700-radiance`** — Shared `gfx1201` RDNA 4 toolchain and `audit_cpu_isa.py` portable-host verification gates.
- **Lucebox AI** ([`Luce-Org/lucebox`](https://github.com/Luce-Org/lucebox)) — `amdkfd` sysfs topology preflight (`RADIANCE_KFD_PREFLIGHT`) and `cwsr_enable=0` host-spin drain discipline.
- **`machddev/radiance-r9700-qwen4`** — Walsh-Hadamard 6-bit TP=2 AllReduce (`tp-wire: wht6`) reference on dual R9700.
- **Paiton vLLM Plugin** ([`Eliovp-BV/paiton-vllm-plugin`](https://github.com/Eliovp-BV/paiton-vllm-plugin)) — Inspiration for `O(1)` token-ID render caching.
- **SuffixDecoding** (Oliaro et al., [`arXiv:2411.04975`](https://arxiv.org/abs/2411.04975)) — Suffix Automaton speculative drafting and continuation gating.
- **`ik_llama.cpp` (Iwan Kawrakow)** ([`ikawrakow/ik_llama.cpp`](https://github.com/ikawrakow/ik_llama.cpp), MIT) & **`llama.cpp` / `ggml`** ([`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp), MIT) — Quantization, DRY sampling, and tokenizer references.
- **AMD ROCm / RDNA 4 (`gfx1201`)** — Open-source HIP / LLVM / AQL compiler and runtime stack.

### Models, Weights, Hosting & Engineering
- **Mistral AI & NVIDIA (Nemotron Coalition)** — **[`mistralai/NemoChonk-Flash-422B-A24B-Preview`](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview)** (**Mistral 5 Ecosystem Open-Weight License**; **Attribution notice: 2026 - Mistral**).
- **Blackfrost AI Research** — **[`Blackfrost-Research/NemoChonk-Flash-422B-A24B-Derisked`](https://huggingface.co/Blackfrost-Research/NemoChonk-Flash-422B-A24B-Derisked)** (curvature-weighted DWM checkpoint & native `BF16`/`MXFP4` verification).
- **Muoniolalusta** — Hosting the pre-converted **[`Muoniolalusta/NemoChonk-Flash-422B-A24B-Derisked-Radiance-IQ8R-MXFP4`](https://huggingface.co/Muoniolalusta/NemoChonk-Flash-422B-A24B-Derisked-Radiance-IQ8R-MXFP4)** `RAD2` bundle on Hugging Face.
- Optimization, Rust porting, kernel engineering, benchmarking, and documentation across `v1.0.0–v2.4.0` were executed with Antigravity & Gemini.
