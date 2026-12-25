#!/usr/bin/env bash
set -euo pipefail

# Pass 1 (v2.1.0-p1) GPU Window #9:
#   9A.1: targeted + full r4d_selftest (windowed AR, k512 max_t, #1758, #1761)
#   9A.2: CPU_TAIL_CHECK=1 (gpu_share=0 AND gpu_share=1)
#   9B:   10 curated A/B configs + p1_combo + --profile-ops
#   9D:   Hermes parameter quality/decisiveness probe (budget 4096 vs 2048, pp 0 vs 0.1, high vs low)

REPO="/mnt/fast-storage/nemochonk-radiance"
MODELS="/mnt/fast-storage/NemoChonk-Flash-422B-Derisked-rad"
OUT_DIR="${V21_OUT_DIR:-$REPO/docs/v2_1_p1}"
IMG="${V21_IMG:-nemochonk-radiance:v210-p1}"
BUILD_IMG="${V21_BUILD_IMG:-nemochonk-build:v210-p1}"
CNAME="nemochonk-bench-v21"
PORT=8000
BASE="http://127.0.0.1:${PORT}"
MODEL_ID="nemochonk-flash-422b-derisked"

mkdir -p "$OUT_DIR"
chmod 777 "$OUT_DIR"
RENDER_GID="$(stat -c %g /dev/kfd)"
VIDEO_GID="$(getent group video | cut -d: -f3)"
GPU_GROUPS=(--group-add "$RENDER_GID" --group-add "$VIDEO_GID")

cleanup() {
  docker rm -f "$CNAME" >/dev/null 2>&1 || true
}
trap cleanup EXIT

max_temp_c() {
  python3 - <<'PY'
import glob
best = 0
for p in glob.glob('/sys/class/drm/card*/device/hwmon/hwmon*/temp2_input'):
    try:
        v = int(open(p).read().strip()) // 1000
        if v > best: best = v
    except Exception:
        pass
print(best)
PY
}

wait_cool() {
  local target="${1:-85}"
  for _ in $(seq 1 40); do
    local t
    t="$(max_temp_c)"
    if (( t <= target )); then return 0; fi
    echo "[v21] cooling: max_temp=${t}C > ${target}C; sleeping 5s"
    sleep 5
  done
}

abort_if_hot() {
  local t
  t="$(max_temp_c)"
  if (( t >= 108 )); then
    echo "ABORT: thermal limit hit (${t}C >= 108C)" >&2
    exit 99
  fi
}

wait_ready() {
  local max_s=900 elapsed=0
  while (( elapsed < max_s )); do
    if curl -sf "${BASE}/v1/models" >/dev/null 2>&1; then
      echo "[v21] server ready after ${elapsed}s"
      return 0
    fi
    if ! docker ps --format '{{.Names}}' | grep -qx "$CNAME"; then
      echo "ERROR: $CNAME exited during startup:" >&2
      docker logs --tail 80 "$CNAME" >&2 || true
      return 1
    fi
    sleep 3
    elapsed=$((elapsed + 3))
  done
  echo "ERROR: $CNAME timed out after ${max_s}s" >&2
  docker logs --tail 80 "$CNAME" >&2 || true
  return 1
}

write_cfg() {
  local path="$1"
  local max_batch="${2:-32768}"
  local ckpt_int="${3:-16384}"
  local spec_k="${4:-3}"
  local depth_stop="${5:-0.85}"
  local profile_ops="${6:-false}"
  local effort_default="${7:-high}"
  local extra_prof=""
  if [[ "$profile_ops" == "true" ]]; then
    extra_prof=$'\n    profile-ops: true'
  fi
  cat > "$path" <<EOF
server:
  host: 0.0.0.0
  port: ${PORT}
  max-body-mib: 512
cards: [0, 1]
memory:
  gpu-headroom-mib: 128
  queue-reserve: 1
models:
  ${MODEL_ID}:
    aliases: [nemochonk-flash-422b, mistral-5-flash]
    model: /models/nemochonk-flash-derisked-iq8r-mxfp4.rad${extra_prof}
    tp: 2
    tp-wire: exact
    temp: 1.0
    top-p: 1.0
    min-p: 0.005
    reasoning-effort: ${effort_default}
    reasoning-effort-map:
      medium: high
      auto: high
      xhigh: max
    max-model-len: 262144
    max-num-seqs: 2
    max-num-batched-tokens: ${max_batch}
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
    checkpoint-interval: ${ckpt_int}
    prefix-resume: nearest
    num-speculative-tokens: ${spec_k}
    draft-coupling: "on"
    draft-depth: adaptive
    draft-depth-stop: ${depth_stop}
    draft-expert-placement: balanced
    draft-suffix: "off"
    expert-profile: /models/nemochonk-expert-profile.json
    plugin-options:
      mistrallarge5:
        expert-split: width
        draft-vocab: /models/nemochonk-draft-vocab.txt
        draft-vocab-rows: 49152
        shortcut-overlap: "auto"
EOF
  chmod 644 "$path"
}

quick_probe() {
  local label="$1"
  local outp="$OUT_DIR/ab_${label}.json"
  python3 - "$BASE" "$MODEL_ID" "$outp" "$label" <<'PY'
import glob, json, sys, threading, time, urllib.request

base, model, outp, label = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
stop = threading.Event()
samples = []

def read1(p):
    try: return open(p).read().strip()
    except Exception: return ""

def max_temp_c():
    best = 0
    for p in glob.glob("/sys/class/drm/card*/device/hwmon/hwmon*/temp2_input"):
        try:
            v = int(open(p).read().strip()) // 1000
            if v > best: best = v
        except Exception:
            pass
    return best

def check_thermal(stage):
    t = max_temp_c()
    if t >= 108:
        print(f"ABORT: mid-probe thermal limit ({t}C >= 108C) before {stage}", flush=True)
        sys.exit(99)
    if t >= 98:
        for i in range(6):
            print(f"[AB] {label}: thermal pause {t}C >= 98C before {stage} ({i+1}/6)", flush=True)
            time.sleep(15)
            t = max_temp_c()
            if t >= 108:
                sys.exit(99)
            if t <= 90:
                return

def sampler():
    cards = []
    for c in ("card1", "card2"):
        hs = sorted(glob.glob(f"/sys/class/drm/{c}/device/hwmon/hwmon*"))
        if hs:
            cards.append((f"/sys/class/drm/{c}/device", hs[0]))
    while not stop.is_set():
        row = []
        for dev, hwm in cards:
            try:
                pw = int(read1(f"{hwm}/power1_average")) / 1e6
                tc = int(read1(f"{hwm}/temp2_input")) // 1000
                mb = int(read1(f"{dev}/mem_busy_percent") or 0)
                row.append((pw, tc, mb))
            except Exception:
                pass
        if row: samples.append(row)
        time.sleep(0.5)

def run_call(tag, prompt, max_tok, temp=0.2):
    samples.clear()
    stop.clear()
    th = threading.Thread(target=sampler, daemon=True)
    th.start()
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tok,
        "temperature": temp,
        "stream": True,
        "stream_options": {"include_usage": True},
    }).encode()
    req = urllib.request.Request(f"{base}/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    t0 = time.time(); ttft = None; usage = {}; finish = None
    with urllib.request.urlopen(req, timeout=360) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            obj = json.loads(line[6:])
            if obj.get("usage"): usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices:
                if choices[0].get("finish_reason"):
                    finish = choices[0]["finish_reason"]
                if ttft is None:
                    d = choices[0].get("delta") or {}
                    if d.get("content") or d.get("reasoning_content"):
                        ttft = time.time() - t0
    tot = time.time() - t0
    stop.set(); th.join(timeout=2)
    pt = usage.get("prompt_tokens", 0)
    ct = usage.get("completion_tokens", 0)
    gen = max(0.001, tot - (ttft or tot))
    avg_w = [round(sum(s[i][0] for s in samples)/max(1,len(samples)), 1) for i in range(2)] if samples else []
    max_t = [max(s[i][1] for s in samples) for i in range(2)] if samples else []
    avg_mb = [round(sum(s[i][2] for s in samples)/max(1,len(samples)), 1) for i in range(2)] if samples else []
    return {
        "prompt_tokens": pt,
        "completion_tokens": ct,
        "finish_reason": finish,
        "ttft_s": round(ttft or 0, 3),
        "gen_s": round(gen, 3),
        "prefill_tok_s": round(pt / max(0.001, ttft or 1), 1),
        "decode_tok_s": round(ct / gen, 2),
        "avg_gpu_w": avg_w,
        "max_temp_c": max_t,
        "avg_mem_busy_pct": avg_mb,
    }

_ = run_call("WARM", "Say hi.", 16, 0.2)
dec_prompt = f"NONCE-{label}-DEC-{time.time_ns()} Write a crisp technical explanation of PCIe DMA rings and L2 cache bypass on GPUs in about 220 words."
check_thermal("d1")
d1 = run_call("DEC1", dec_prompt, 256, 0.2)
d2 = run_call("DEC2", dec_prompt + " Add one paragraph about speculative decoding.", 256, 0.2)
d3 = run_call("DEC3", dec_prompt + " Contrast dual-lane overlap with sequential execution.", 256, 0.2)
check_thermal("p2k5")
p2k5 = run_call("P2K5", f"NONCE-{label}-2K5-{time.time_ns()} " + ("alpha beta gamma delta epsilon zeta eta theta " * 300) + " Summarize in one short sentence.", 32, 0.2)
check_thermal("p33k")
p33k = run_call("P33K", f"NONCE-{label}-33K-{time.time_ns()} " + ("alpha beta gamma delta epsilon zeta eta theta " * 3800) + " Summarize in one short sentence.", 96, 0.2)
decs = sorted([d1["decode_tok_s"], d2["decode_tok_s"], d3["decode_tok_s"]])
res = {
    "label": label,
    "dec_med_tok_s": decs[1],
    "dec_avg_tok_s": round(sum(decs) / 3.0, 2),
    "d1": d1, "d2": d2, "d3": d3,
    "p_2k5": p2k5, "p_33k": p33k,
}
json.dump(res, open(outp, "w"), indent=2)
print(f"[AB] {label}: dec_med={res['dec_med_tok_s']} avg={res['dec_avg_tok_s']} | p2k5={p2k5['prefill_tok_s']} ({p2k5['ttft_s']}s) | p33k={p33k['prefill_tok_s']} ({p33k['ttft_s']}s) p33k_dec={p33k['decode_tok_s']} | maxT={p33k['max_temp_c']}")
PY
}

run_ab() {
  local label="$1"
  local max_batch="$2"
  local ckpt_int="$3"
  local spec_k="$4"
  local depth_stop="$5"
  local env_str="$6"
  echo "=== [9B] ${label} (batch=${max_batch} ckpt=${ckpt_int} K=${spec_k} stop=${depth_stop} temp=$(max_temp_c)C) ==="
  wait_cool 85
  abort_if_hot
  cleanup
  local cfg="$OUT_DIR/ab_${label}.yaml"
  write_cfg "$cfg" "$max_batch" "$ckpt_int" "$spec_k" "$depth_stop" "false" "high"
  # shellcheck disable=SC2086
  docker run -d --name "$CNAME" --network host \
    --device /dev/kfd --device /dev/dri \
    "${GPU_GROUPS[@]}" \
    --security-opt seccomp=unconfined \
    --ipc=host --ulimit memlock=-1:-1 --ulimit stack=67108864 \
    -v "$MODELS:/models:ro" \
    -v "$cfg:/cfg.yaml:ro" \
    -v "$OUT_DIR:/out" \
    $env_str \
    "$IMG" --config /cfg.yaml >/dev/null
  if ! wait_ready; then
    echo "WARN: ${label} failed to start; saving err log" >&2
    docker logs --tail 100 "$CNAME" > "$OUT_DIR/ab_${label}.err.txt" 2>&1 || true
    cleanup
    return 0
  fi
  docker logs "$CNAME" 2>&1 | grep -i -E "ar instance:|already held|activation arena|VRAM budget|experts |kv cache|prefill staging|arena:|cpu tail|settled|draft|lends |warn|error" > "$OUT_DIR/ab_${label}.startup.txt" || true
  quick_probe "$label" || {
    local prc=$?
    docker logs --tail 120 "$CNAME" > "$OUT_DIR/ab_${label}.err.txt" 2>&1 || true
    if (( prc == 99 )); then
      docker stop -t 10 "$CNAME" >/dev/null 2>&1 || true
      cleanup
      exit 99
    fi
    echo "WARN: probe failed for ${label} (rc=${prc})" >&2
  }
  docker stop -t 10 "$CNAME" >/dev/null 2>&1 || true
  docker logs "$CNAME" 2>&1 | grep -i -E "coded form|cpu tail:|mover:|draft depth adaptive|timeout|warn|error" >> "$OUT_DIR/ab_${label}.startup.txt" || true
  cleanup
}

if [[ "${V21_SKIP_SELFTEST:-0}" != "1" ]]; then
  SELFTEST_MOUNTS=()
  SELFTEST_LIB="/build/radiance_home/kernels/libr4d.so"
  if [[ -n "${V21_LIBR4D_SO:-}" ]]; then
    SELFTEST_MOUNTS=(-v "${V21_LIBR4D_SO}:/tmp/libr4d.so:ro")
    SELFTEST_LIB="/tmp/libr4d.so"
  fi
  echo "=== [9A.1a] Targeted r4d_selftest (windowed AR + k512 + #1758/#1761) ==="
  abort_if_hot
  docker run --rm --device /dev/kfd --device /dev/dri "${GPU_GROUPS[@]}" \
    --security-opt seccomp=unconfined --ipc=host --ulimit memlock=-1:-1 \
    "${SELFTEST_MOUNTS[@]}" \
    "$BUILD_IMG" /build/bin/r4d_selftest "$SELFTEST_LIB" \
    --case ar_wres_write --case ar_wres_write_read_had_quant_i8g \
    --case ar_wres_write_read_had_quant_iq8r --case ar_wres_write_read_had_quant_iq8r_host \
    --case moe_gemm_mxfp4a8 --case gemm_nt_q_gated > "$OUT_DIR/9a_r4d_selftest_targeted.txt" 2>&1 \
    || { tail -n 60 "$OUT_DIR/9a_r4d_selftest_targeted.txt" >&2; echo "ABORT: targeted r4d_selftest failed" >&2; exit 2; }
  tail -n 20 "$OUT_DIR/9a_r4d_selftest_targeted.txt"

  echo "=== [9A.1b] Full r4d_selftest ==="
  abort_if_hot
  docker run --rm --device /dev/kfd --device /dev/dri "${GPU_GROUPS[@]}" \
    --security-opt seccomp=unconfined --ipc=host --ulimit memlock=-1:-1 \
    "${SELFTEST_MOUNTS[@]}" \
    "$BUILD_IMG" /build/bin/r4d_selftest "$SELFTEST_LIB" \
    > "$OUT_DIR/9a_r4d_selftest.txt" 2>&1 \
    || { tail -n 60 "$OUT_DIR/9a_r4d_selftest.txt" >&2; echo "ABORT: full r4d_selftest failed" >&2; exit 2; }
  tail -n 15 "$OUT_DIR/9a_r4d_selftest.txt"
fi

BASE_ENV="-e RADIANCE_ML5_SHEXP_OVERLAP=1 -e RADIANCE_PREFILL_STAGE_MIN_ROWS=4097 -e RADIANCE_ML5_MOE_PASS_ROWS=4096 -e RADIANCE_STAGER_MAX_FRAC=85 -e RADIANCE_MOE_SHORT_K_WIDE_N=1024 -e RADIANCE_MOE_RUN_K3584=1 -e RADIANCE_CPUTAIL_WROWS4_MAX_NG=128 -e RADIANCE_DRAFT_RESIDENCY_MULT=3.0"

run_cputail_check() {
  local tag="$1"
  local extra_env="$2"
  echo "=== [9A.2] CPU_TAIL_CHECK=1 (${tag}) ==="
  wait_cool 85
  abort_if_hot
  local cfg="$OUT_DIR/9a_check_${tag}.yaml"
  write_cfg "$cfg" 32768 16384 3 0.85 false high
  # shellcheck disable=SC2086
  docker run -d --name "$CNAME" --network host \
    --device /dev/kfd --device /dev/dri "${GPU_GROUPS[@]}" \
    --security-opt seccomp=unconfined --ipc=host --ulimit memlock=-1:-1 --ulimit stack=67108864 \
    -v "$MODELS:/models:ro" -v "$cfg:/cfg.yaml:ro" -v "$OUT_DIR:/out" \
    $BASE_ENV $extra_env -e RADIANCE_CPU_TAIL_CHECK=1 \
    "$IMG" --config /cfg.yaml >/dev/null
  wait_ready
  python3 - "$BASE" "$MODEL_ID" <<'PY'
import json, sys, urllib.request
base, model = sys.argv[1], sys.argv[2]
body = json.dumps({
    "model": model,
    "messages": [{"role": "user", "content": "Explain why 2+2=4 in two concise sentences."}],
    "max_tokens": 96, "temperature": 0.2,
}).encode()
req = urllib.request.Request(f"{base}/v1/chat/completions", data=body, headers={"Content-Type": "application/json"})
with urllib.request.urlopen(req, timeout=180) as r:
    d = json.loads(r.read().decode())
print("[9A.2] probe ok:", d["usage"])
PY
  docker stop -t 10 "$CNAME" >/dev/null 2>&1 || true
  docker logs "$CNAME" 2>&1 | grep -i -E "ar instance:|VRAM budget|experts |arena:|cpu tail:|check rows|rel l2|timeout|error" > "$OUT_DIR/9a_cputail_check_${tag}.txt" || true
  cat "$OUT_DIR/9a_cputail_check_${tag}.txt"
  if grep -qiE "merge timeouts [1-9]" "$OUT_DIR/9a_cputail_check_${tag}.txt"; then
    echo "ABORT: CPU_TAIL merge timeouts > 0 in ${tag}" >&2
    cleanup
    exit 3
  fi
  cleanup
}

if [[ "${V21_SKIP_CHECK:-0}" != "1" ]]; then
  run_cputail_check "share0" "-e RADIANCE_CPU_TAIL_GPU_SHARE=0"
  run_cputail_check "share1" "-e RADIANCE_CPU_TAIL_GPU_SHARE=1"
fi

if [[ "${V21_SKIP_AB:-0}" != "1" ]]; then
  run_ab "p1_v200_ref"      32768 16384 3 0.85 "$BASE_ENV -e RADIANCE_ML5_DENSE_PASS_ROWS=0 -e RADIANCE_ML5_SHEXP_PASS_ROWS=0 -e RADIANCE_ARENA_HOLD_MS=2000 -e RADIANCE_MOE_RUN_K3584_MAX_T=512 -e RADIANCE_CPU_TAIL_GPU_SHARE=0"
  run_ab "p1_e1_e4_base"    32768 16384 3 0.85 "$BASE_ENV -e RADIANCE_CPU_TAIL_GPU_SHARE=0"
  run_ab "p1_dl_min_65"     32768 16384 3 0.85 "$BASE_ENV -e RADIANCE_ML5_DL_MIN_T=65"
  run_ab "p1_e5_mtp_shexp"  32768 16384 3 0.85 "$BASE_ENV -e RADIANCE_ML5_MTP_SHEXP_OVERLAP=1"
  run_ab "p1_e6_gpu_share1" 32768 16384 3 0.85 "$BASE_ENV -e RADIANCE_CPU_TAIL_GPU_SHARE=1"
  run_ab "p1_e6_gpu_share2" 32768 16384 3 0.85 "$BASE_ENV -e RADIANCE_CPU_TAIL_GPU_SHARE=2"
  run_ab "p1_e7_mtp_k4_s85" 32768 16384 4 0.85 "$BASE_ENV -e RADIANCE_ML5_MTP_FUSE_SDSA_AR=1 -e RADIANCE_ML5_MTP_PRUNE_HISTORY=1"
  run_ab "p1_e7_mtp_k4_s80" 32768 16384 4 0.80 "$BASE_ENV -e RADIANCE_ML5_MTP_FUSE_SDSA_AR=1 -e RADIANCE_ML5_MTP_PRUNE_HISTORY=1"
  run_ab "p1_e7_draft_mult5" 32768 16384 3 0.85 "-e RADIANCE_ML5_SHEXP_OVERLAP=1 -e RADIANCE_PREFILL_STAGE_MIN_ROWS=4097 -e RADIANCE_ML5_MOE_PASS_ROWS=4096 -e RADIANCE_STAGER_MAX_FRAC=85 -e RADIANCE_MOE_SHORT_K_WIDE_N=1024 -e RADIANCE_MOE_RUN_K3584=1 -e RADIANCE_CPUTAIL_WROWS4_MAX_NG=128 -e RADIANCE_DRAFT_RESIDENCY_MULT=5.0"
  run_ab "p1_16k_compare"   16384 8192  3 0.85 "$BASE_ENV -e RADIANCE_CPU_TAIL_GPU_SHARE=0"

  echo "=== [9B SUMMARY] ==="
  python3 - "$OUT_DIR" <<'PY'
import glob, json, os, re, sys
d = sys.argv[1]
print(f"{'label':<20} {'dec_med':>7} {'dec_avg':>7} {'p2k5':>7} {'p33k':>7} {'33k_dec':>7} {'experts':>10} {'arena':>9} {'maxT':>9}")
for p in sorted(glob.glob(os.path.join(d, "ab_*.json"))):
    j = json.load(open(p))
    sp = p.replace(".json", ".startup.txt")
    exp_s = arena_s = "-"
    if os.path.exists(sp):
        txt = open(sp).read()
        m1 = re.search(r"experts\s+([0-9.]+ [KMGT]?iB)", txt)
        m2 = re.search(r"activation arena\s+([0-9.]+ [KMGT]?iB)", txt)
        if m1: exp_s = m1.group(1)
        if m2: arena_s = m2.group(1)
    print(f"{j['label']:<20} {j['dec_med_tok_s']:>7.2f} {j['dec_avg_tok_s']:>7.2f} {j['p_2k5']['prefill_tok_s']:>7.1f} {j['p_33k']['prefill_tok_s']:>7.1f} {j['p_33k']['decode_tok_s']:>7.2f} {exp_s:>10} {arena_s:>9} {str(j['p_33k']['max_temp_c']):>9}")
PY
fi

echo "=== [9C] Profile-ops capture on best 32K base (or V21_PROF_ENV) ==="
if [[ "${V21_RUN_PROF:-1}" == "1" ]]; then
  wait_cool 85
  abort_if_hot
  PROF_ENV="${V21_PROF_ENV:-$BASE_ENV}"
  PROF_K="${V21_PROF_K:-3}"
  PROF_STOP="${V21_PROF_STOP:-0.85}"
  PROF_CFG="$OUT_DIR/v21_prof.yaml"
  write_cfg "$PROF_CFG" 32768 16384 "$PROF_K" "$PROF_STOP" true high
  # shellcheck disable=SC2086
  docker run -d --name "$CNAME" --network host \
    --device /dev/kfd --device /dev/dri "${GPU_GROUPS[@]}" \
    --security-opt seccomp=unconfined --ipc=host --ulimit memlock=-1:-1 --ulimit stack=67108864 \
    -v "$MODELS:/models:ro" -v "$PROF_CFG:/cfg.yaml:ro" -v "$OUT_DIR:/out" \
    $PROF_ENV "$IMG" --config /cfg.yaml >/dev/null
  wait_ready
  python3 "$REPO/scripts/bench_nemochonk.py" --base "$BASE" --model "$MODEL_ID" --cells warm --out "$OUT_DIR/v2_1_prof_warm.json"
  docker stop -t 15 "$CNAME" >/dev/null 2>&1 || true
  docker logs "$CNAME" > "$OUT_DIR/profile_ops_v2_1.txt" 2>&1 || true
  cleanup
fi

echo "=== [9D] Hermes parameter quality/decisiveness probe ==="
if [[ "${V21_RUN_9D:-1}" == "1" ]]; then
  wait_cool 85
  abort_if_hot
  Q_CFG="$OUT_DIR/9d_params.yaml"
  write_cfg "$Q_CFG" 32768 16384 3 0.85 false high
  # shellcheck disable=SC2086
  docker run -d --name "$CNAME" --network host \
    --device /dev/kfd --device /dev/dri "${GPU_GROUPS[@]}" \
    --security-opt seccomp=unconfined --ipc=host --ulimit memlock=-1:-1 --ulimit stack=67108864 \
    -v "$MODELS:/models:ro" -v "$Q_CFG:/cfg.yaml:ro" -v "$OUT_DIR:/out" \
    $BASE_ENV \
    -e RADIANCE_THINK_SOFT_CLOSE_FRAC=0.70 \
    -e RADIANCE_THINK_FREEZE_BREAKER=1 \
    -e RADIANCE_DRY_GEN_ONLY=1 \
    -e RADIANCE_DRY_RESET_ON_THINK_CLOSE=1 \
    -e RADIANCE_DRY_SKIP_CONSTRAINED=1 \
    -e RADIANCE_DRY_SKIP_THINK=1 \
    -e RADIANCE_RECOVER_UNCLOSED_THINK_JSON=1 \
    "$IMG" --config /cfg.yaml >/dev/null
  wait_ready
  python3 - "$BASE" "$MODEL_ID" "$OUT_DIR/9d_param_probe.json" <<'PY'
import json, re, sys, time, urllib.request
base, model, outp = sys.argv[1], sys.argv[2], sys.argv[3]
prompts = [
    ("plan_tool", "I need to check if nginx is listening on port 8080 and inspect its latest error line on Linux. Give exact command and brief rationale."),
    ("debug_c", "A multi-threaded C ring buffer sometimes loses the last published item on ARM64 even though x86_64 passes. Name the root cause and minimal fix."),
    ("primes", "List all primes strictly between 50 and 80 and give their exact sum."),
    ("cyber_sigma", "Write a concise Sigma rule detecting suspicious PowerShell -EncodedCommand execution spawning rundll32.exe."),
]
configs = [
    ("high_b4096_pp0",  {"reasoning_effort": "high", "thinking_token_budget": 4096, "presence_penalty": 0.0}),
    ("high_b2048_pp0",  {"reasoning_effort": "high", "thinking_token_budget": 2048, "presence_penalty": 0.0}),
    ("high_b2048_pp01", {"reasoning_effort": "high", "thinking_token_budget": 2048, "presence_penalty": 0.1}),
    ("low_b2048_pp0",   {"reasoning_effort": "low",  "thinking_token_budget": 2048, "presence_penalty": 0.0}),
]
hes_re = re.compile(r"\b(perhaps|should i|could be|maybe|wait|actually|alternative|before i)\b", re.I)
results = {}
for cname, eb in configs:
    rows = []
    tot_r = tot_c = tot_hes = 0
    for pid, pr in prompts:
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": pr}],
            "max_tokens": 2048,
            "temperature": 1.0,
            "top_p": 1.0,
            "min_p": 0.005,
            "presence_penalty": eb["presence_penalty"],
            "reasoning_effort": eb["reasoning_effort"],
            "thinking_token_budget": eb["thinking_token_budget"],
        }
        req = urllib.request.Request(f"{base}/v1/chat/completions", data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
        t0 = time.time()
        with urllib.request.urlopen(req, timeout=180) as r:
            d = json.loads(r.read().decode())
        dt = round(time.time() - t0, 2)
        msg = d["choices"][0]["message"]
        rc = msg.get("reasoning_content") or ""
        cc = msg.get("content") or ""
        u = d.get("usage") or {}
        hes = len(hes_re.findall(rc))
        tot_r += len(rc); tot_c += len(cc); tot_hes += hes
        ok_check = True
        if pid == "primes":
            ok_check = ("53" in cc and "79" in cc and "463" in cc)
        elif pid == "debug_c":
            ok_check = ("barrier" in cc.lower() or "release" in cc.lower() or "acquire" in cc.lower() or "memory order" in cc.lower())
        elif pid == "cyber_sigma":
            ok_check = ("encodedcommand" in cc.lower() or "detection:" in cc.lower())
        rows.append({
            "id": pid, "dt_s": dt, "finish": d["choices"][0].get("finish_reason"),
            "comp_tok": u.get("completion_tokens", 0), "reason_chars": len(rc),
            "content_chars": len(cc), "hesitation_hits": hes, "ok": ok_check,
        })
    results[cname] = {"tot_reason_chars": tot_r, "tot_content_chars": tot_c, "tot_hes": tot_hes, "rows": rows}
    print(f"[9D] {cname:<16} reason_ch={tot_r:>6} content_ch={tot_c:>5} hes={tot_hes:>3} ok={sum(x['ok'] for x in rows)}/{len(rows)}")
json.dump(results, open(outp, "w"), indent=2)
PY
  docker stop -t 10 "$CNAME" >/dev/null 2>&1 || true
  cleanup
fi

echo "=== GPU WINDOW COMPLETE (${OUT_DIR}) ==="
