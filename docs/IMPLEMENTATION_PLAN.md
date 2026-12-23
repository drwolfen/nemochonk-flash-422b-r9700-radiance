# Implementation Plan: Blackfrost NemoChonk-Flash-422B-A24B-Derisked on Dual R9700 (`gfx1201`)

## Target Model & Engine
- **Model:** [`Blackfrost-Research/NemoChonk-Flash-422B-A24B-Derisked`](https://huggingface.co/Blackfrost-Research/NemoChonk-Flash-422B-A24B-Derisked) (Curvature-Weighted DWM atop `mistralai/NemoChonk-Flash-422B-A24B-Preview`)
  - Architecture: `MistralLarge5ForConditionalGeneration` (`422.1B` total / `24.1B` active, `dim=5632`, `92` sublayers / `52` fused blocks, `40` GDP linear-attn `n_v_heads=40`, `12` Global-NoPE SDSA `32Q/1KV, topk=2048, fp8_kv_cache=true`, `4` dense FFNs `22528`, `36` Shortcut Latent-MoE `512E top-10 + 1 shared, latent=1536, ff=7168, routed_scale=3.16, logit bias`, `3`-stream wide residual, `1`-layer `3`-token sequential MTP, `30`-layer Pixtral vision, Tekken v15 `262,144` vocab).
  - Edit surface: `80` BF16 trunk weights (`B18–B49`). All `73,728` MXFP4 experts, `2,072` MTP keys, `272` vision keys byte-identical to upstream.
  - Sampling (`LT-01`): `temperature=1.0`, `top_p=1.0`, `min_p=0.005`, top-level `reasoning_effort="high"` (`low|high|max`).
- **Engine:** Fork of `StillDeadcode/radiance` `v2.13.0` (`fdf733d9`) -> `drwolfen/nemochonk-flash-422b-r9700-radiance`.
- **Hardware:** 2× AMD Radeon AI PRO R9700 (`gfx1201`, `31.86 GiB` VRAM, PCIe Gen3 x16, `235 W / -70 mV`, `GPU_MAX_HW_QUEUES=1`), 2× Intel Xeon Platinum 8160 (`48C/96T`, `750 GiB` DDR4, AVX-512F+BW+DQ+VL+CD — no VNNI/BF16).

## Phases
1. **Offline Prep:** GitHub fork, HF download + SHA256 verify + draft vocab, stock `v2.13.0` Docker baseline build, idle-gate & benchmark/quality/audit scripts.
2. **Conversion (CPU-only):** Tekken v15 -> HF tokenizer + `rad-tokcheck`, Tier-0 `IQ8R trunk + int8 head + native MXFP4 experts` (`.rad`, `~224.5 GiB`) + `rad-info`/`rad-chatparse` verification.
3. **Baseline (Gated GPU Window #1):** Stock `v2.13.0` full benchmark (`c=1`, `c=2`, 0%-cached cold/warm prefill + `12/12` NIAH, agentic 8-turn, IQ, vision, tools, `profile-ops: true`), ELF spill baseline. Target: `>= 2.00×` (`>= +100%`) speedup.
4. **Pass 1 Optimization (4 Logical Commits):**
   - Commit 1: Dual-NUMA 2MiB THP host pool, KFD pinning (`#1673`/`#1681`), DMA headroom pacing & batched `kTapeCtLayerTable`, `--prefill-staging on|off` (`#1680`).
   - Commit 2: Skylake-SP AVX-512BW `CPU-TAIL` for `mxfp4a8` + `Shortcut-MoE` early async CPU-TAIL overlap on single-queue `lane0` + unit test.
   - Commit 3: Upstream PRs (`#1684/#1685/#1687/#1643-#1645/#1596`) + `libr4d` TP=2 kernels (chained `gemm_nt_f32_bf16_m16`, `ar_wres_write_2rank`, fused TP=2 MTP embed AR+RMSNorm+quant, fused `gdp_gated_rmsnorm`).
   - Commit 4: Hermes safety guards, 4-bucket `window_for_ctx()`, unstripped `audit_cpu_isa.py` gate in `Dockerfile`, runtime ENVs.
5. **Pass 1 GPU Verification & A/B Matrix (Gated GPU Window #2):** `r4d_selftest`, `RADIANCE_CPU_TAIL_CHECK=1`, quality/cyber gates, Zipfian expert profile capture, isolated A/B sweeps, full benchmark + `profile-ops: true`.
6. **Retrospective & Pass 2+ Iterations:** Fix every Pass 1 mistake/assumption, optimize `profile-ops` hotspots, evaluate Tier-1 `IQ3R-S` (`~176 GiB`) if beneficial with strict KLD/IQ/NIAH/cyber gates. Repeat until `>= 100%` speedup verified.
7. **Release:** SVG charts, `CHANGELOG.md`, `README.md`, `docs/benchmarks-v1.0.0.md`, `docs/retrospective-v1.0.0.md`, GitHub release `v1.0.0`, GHCR image push, final smoke test.
8. **Deployment & Memory Layers:** `radiance.yaml`, `nemochonk-radiance.service`, `heavy-nemochonk.yaml`, `switch-heavy-engine.sh`, update `~/.hermes/memories/MEMORY.md`, `~/.hermes/AGENTS.md`, Obsidian `HermesVault` notes.

## Guardrails
- Never stop/restart `:8000` unless `num_requests_running==0 && num_requests_waiting==0` for >= 15s and Hermes gateway idle >= 30s; always restore previous heavy systemd unit on exit.
- Never open multi-queue `lane1` on RDNA4 multi-rank (`GPU_MAX_HW_QUEUES=1`).
- Never use `bool CHAIN` on chained `libr4d` kernels (use `class CH` `r4dchain`/`R4dUnchained` + `R4D_EMIT`).
- Never run `radeontop` or host `rocm-smi` (use sysfs `temp2_input` / `mem_info_vram_used`).
