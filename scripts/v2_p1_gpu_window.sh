#!/usr/bin/env bash
set -euo pipefail

# Pass 1 (v2.0.0-p1) GPU Window #7:
#   7A: r4d_selftest (from nemochonk-build:v2p1-cpp) + live CPU_TAIL_CHECK=1 on v2.0.0-p1
#   7B: Fast A/B matrix & prefill/drafter sweeps on v2.0.0-p1
#   7C: Full release suite (bench, agentic, quality, hermes_stress, --profile-ops) on winner
# ALWAYS invoke via scripts/idle_gpu_window.sh (never --force).

REPO="/mnt/fast-storage/nemochonk-radiance"
MODELS="/mnt/fast-storage/NemoChonk-Flash-422B-Derisked-rad"
OUT_DIR="$REPO/docs/v2_p1"
IMG="${V2_P1_IMG:-nemochonk-flash-422b-r9700-radiance:v2.0.0-p1}"
BUILD_IMG="${V2_P1_BUILD_IMG:-nemochonk-build:v2p1-cpp}"
CNAME="nemochonk-bench-v2p1"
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
    echo "[v2p1] cooling: max_temp=${t}C > ${target}C; sleeping 5s"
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
  local max_s=420 elapsed=0
  while (( elapsed < max_s )); do
    if curl -sf "${BASE}/v1/models" >/dev/null 2>&1; then
      echo "[v2p1] server ready after ${elapsed}s"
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
  local max_batch="${2:-16384}"
  local ckpt_int="${3:-8192}"
  local spec_k="${4:-3}"
  local depth_stop="${5:-0.85}"
  local profile_ops="${6:-false}"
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
    reasoning-effort: high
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
    t0 = time.time(); ttft = None; usage = {}
    with urllib.request.urlopen(req, timeout=360) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            obj = json.loads(line[6:])
            if obj.get("usage"): usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices and ttft is None:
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
        "ttft_s": round(ttft or 0, 3),
        "prefill_tok_s": round(pt / max(0.001, ttft or 1), 1),
        "decode_tok_s": round(ct / gen, 2),
        "avg_gpu_w": avg_w,
        "max_temp_c": max_t,
        "avg_mem_busy_pct": avg_mb,
    }

def max_temp_c():
    best = 0
    for p in glob.glob("/sys/class/drm/card*/device/hwmon/hwmon*/temp2_input"):
        try:
            v = int(open(p).read().strip()) // 1000
            if v > best:
                best = v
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
                print(f"ABORT: mid-probe thermal limit ({t}C >= 108C) during pause before {stage}", flush=True)
                sys.exit(99)
            if t <= 90:
                return

# Warmup + decode c=1 + prefill 2.5K + prefill 33K
_ = run_call("WARM", "Say hi.", 16, 0.2)
dec_prompt = f"NONCE-{label}-DEC-{time.time_ns()} Write a crisp technical explanation of PCIe DMA rings and L2 cache bypass on GPUs in about 220 words."
check_thermal("d1")
d1 = run_call("DEC1", dec_prompt, 256, 0.2)
d2 = run_call("DEC2", dec_prompt + " Add one paragraph about speculative decoding.", 256, 0.2)
check_thermal("p2k5")
p2k5 = run_call("P2K5", f"NONCE-{label}-2K5-{time.time_ns()} " + ("alpha beta gamma delta epsilon zeta eta theta " * 300) + " Summarize in one short sentence.", 32, 0.2)
check_thermal("p33k")
p33k = run_call("P33K", f"NONCE-{label}-33K-{time.time_ns()} " + ("alpha beta gamma delta epsilon zeta eta theta " * 3800) + " Summarize in one short sentence.", 32, 0.2)
res = {
    "label": label,
    "dec_med_tok_s": round((d1["decode_tok_s"] + d2["decode_tok_s"]) / 2.0, 2),
    "d1": d1,
    "d2": d2,
    "p_2k5": p2k5,
    "p_33k": p33k,
}
json.dump(res, open(outp, "w"), indent=2)
print(f"[AB] {label}: dec_avg={res['dec_med_tok_s']} tok/s | p2k5={p2k5['prefill_tok_s']} tok/s ({p2k5['ttft_s']}s) | p33k={p33k['prefill_tok_s']} tok/s ({p33k['ttft_s']}s) | W={p33k['avg_gpu_w']} maxT={p33k['max_temp_c']}")
PY
}

run_ab() {
  local label="$1"
  local max_batch="$2"
  local ckpt_int="$3"
  local spec_k="$4"
  local depth_stop="$5"
  local env_str="$6"
  echo "=== [7B] ${label} (batch=${max_batch} ckpt=${ckpt_int} K=${spec_k} stop=${depth_stop} temp=$(max_temp_c)C) ==="
  wait_cool 85
  abort_if_hot
  cleanup
  local cfg="$OUT_DIR/ab_${label}.yaml"
  write_cfg "$cfg" "$max_batch" "$ckpt_int" "$spec_k" "$depth_stop" "false"
  # shellcheck disable=SC2086
  docker run -d --name "$CNAME" --network host \
    --device /dev/kfd --device /dev/dri \
    "${GPU_GROUPS[@]}" \
    --security-opt seccomp=unconfined \
    --ipc=host --ulimit memlock=-1:-1 --ulimit stack=67108864 \
    -v "$MODELS:/models:ro" \
    -v "$cfg:/cfg.yaml:ro" \
    -v "$OUT_DIR:/out" \
    -e RADIANCE_DRAFT_RESIDENCY_MULT=3.0 \
    $env_str \
    "$IMG" --config /cfg.yaml >/dev/null
  if ! wait_ready; then
    echo "WARN: ${label} failed to start; skipping" >&2
    docker logs --tail 40 "$CNAME" > "$OUT_DIR/ab_${label}.err.txt" 2>&1 || true
    cleanup
    return 0
  fi
  docker logs "$CNAME" 2>&1 | grep -i -E "coded form|VRAM budget|experts |kv cache|prefill staging|arena:|cpu tail|settled|draft|lends |warn|error" > "$OUT_DIR/ab_${label}.startup.txt" || true
  quick_probe "$label" || {
    local prc=$?
    if (( prc == 99 )); then
      docker stop -t 10 "$CNAME" >/dev/null 2>&1 || true
      cleanup
      exit 99
    fi
    echo "WARN: probe failed for ${label} (rc=${prc})" >&2
  }
  docker stop -t 10 "$CNAME" >/dev/null 2>&1 || true
  docker logs "$CNAME" 2>&1 | grep -i -E "coded form|cpu tail:|mover:|timeout|warn|error" >> "$OUT_DIR/ab_${label}.startup.txt" || true
  cleanup
}

if [[ "${V2_P1_RESTART_HERMES_GATEWAY:-0}" == "1" ]]; then
  echo "=== [Phase 1 Activate] Restarting hermes-gateway.service while idle + ESTOP ==="
  systemctl --user restart hermes-gateway.service
  for _ in $(seq 1 15); do
    if systemctl --user is-active --quiet hermes-gateway.service && curl -sf --max-time 2 http://127.0.0.1:9119/health >/dev/null 2>&1; then
      echo "[Phase 1] hermes-gateway.service active & healthy (Patch 0008 live)"
      break
    fi
    sleep 2
  done
fi

if [[ "${V2_P1_SKIP_SELFTEST:-0}" != "1" ]]; then
  echo "=== [7A.1] r4d_selftest on card (from ${BUILD_IMG}) ==="
  abort_if_hot
  docker run --rm --device /dev/kfd --device /dev/dri "${GPU_GROUPS[@]}" \
    --security-opt seccomp=unconfined --ipc=host --ulimit memlock=-1:-1 \
    "$BUILD_IMG" /build/bin/r4d_selftest /build/radiance_home/kernels/libr4d.so > "$OUT_DIR/7a_r4d_selftest.txt" 2>&1 \
    || { tail -n 60 "$OUT_DIR/7a_r4d_selftest.txt" >&2; echo "ABORT: r4d_selftest failed" >&2; exit 2; }
  tail -n 15 "$OUT_DIR/7a_r4d_selftest.txt"
else
  echo "=== [7A.1] Skipping r4d_selftest (reusing ${OUT_DIR}/7a_r4d_selftest.txt) ==="
fi

BASE_ENV="-e RADIANCE_ML5_SHEXP_OVERLAP=1 -e RADIANCE_PREFILL_STAGE_MIN_ROWS=4097 -e RADIANCE_ML5_MOE_PASS_ROWS=2048"
if [[ "${V2_P1_SKIP_7A2:-0}" != "1" ]]; then
  echo "=== [7A.2] CPU_TAIL_CHECK=1 on ${IMG} ==="
  wait_cool 85
  abort_if_hot
  CHK_CFG="$OUT_DIR/7a_check.yaml"
  write_cfg "$CHK_CFG" 16384 8192 3 0.85 false
  # shellcheck disable=SC2086
  docker run -d --name "$CNAME" --network host \
    --device /dev/kfd --device /dev/dri \
    "${GPU_GROUPS[@]}" \
    --security-opt seccomp=unconfined \
    --ipc=host --ulimit memlock=-1:-1 --ulimit stack=67108864 \
    -v "$MODELS:/models:ro" \
    -v "$CHK_CFG:/cfg.yaml:ro" \
    -v "$OUT_DIR:/out" \
    -e RADIANCE_DRAFT_RESIDENCY_MULT=3.0 \
    $BASE_ENV \
    -e RADIANCE_CPU_TAIL_CHECK=1 \
    "$IMG" --config /cfg.yaml >/dev/null
  wait_ready
  docker logs "$CNAME" 2>&1 | grep -i -E "coded form|VRAM budget|experts |kv cache|prefill staging|arena:|cpu tail|settled|draft|lends |warn|error" > "$OUT_DIR/7a_startup.txt" || true
  python3 - "$BASE" "$MODEL_ID" <<'PY'
import json, sys, urllib.request
base, model = sys.argv[1], sys.argv[2]
body = json.dumps({
    "model": model,
    "messages": [{"role": "user", "content": "Reply with one concise sentence explaining why 2+2=4."}],
    "max_tokens": 96, "temperature": 0.2,
}).encode()
req = urllib.request.Request(f"{base}/v1/chat/completions", data=body, headers={"Content-Type": "application/json"})
with urllib.request.urlopen(req, timeout=180) as r:
    d = json.loads(r.read().decode())
print("[7A.2] probe ok:", d["usage"])
PY
  docker stop -t 10 "$CNAME" >/dev/null 2>&1 || true
  docker logs "$CNAME" 2>&1 | grep -i -E "coded form|cpu tail:|check rows|rel l2|timeout|error" > "$OUT_DIR/7a_cputail_check.txt" || true
  cat "$OUT_DIR/7a_cputail_check.txt"
  if grep -qiE "merge timeouts [1-9]" "$OUT_DIR/7a_cputail_check.txt"; then
    echo "ABORT: CPU_TAIL merge timeouts > 0 in 7A.2" >&2
    cleanup
    exit 3
  fi
  cleanup
else
  echo "=== [7A.2] Skipping CPU_TAIL_CHECK=1 (reusing ${OUT_DIR}/7a_cputail_check.txt) ==="
fi

# 7B: Baseline + single-lever A/B matrix (all compared against v2p1_base)
run_ab "v2p1_base"         16384 8192 3 0.85 "$BASE_ENV"
if ! grep -qi "coded form in use" "$OUT_DIR/ab_v2p1_base.startup.txt"; then
  echo "ABORT: #1710 'coded form in use' missing from ab_v2p1_base.startup.txt" >&2
  cleanup
  exit 4
fi
echo "[7B] #1710 'coded form in use' verified in ab_v2p1_base.startup.txt"
run_ab "moe_nt_off"        16384 8192 3 0.85 "$BASE_ENV -e RADIANCE_MOE_NT_LOAD=0"
run_ab "gdp_nt_30"         16384 8192 3 0.85 "$BASE_ENV -e RADIANCE_GDP_STATE_NT_MB=30"
run_ab "mtp_fp8_kv"        16384 8192 3 0.85 "$BASE_ENV -e RADIANCE_MTP_FP8_KV=1"
run_ab "mtp_opts"          16384 8192 3 0.85 "$BASE_ENV -e RADIANCE_ML5_MTP_FUSE_SDSA_AR=1 -e RADIANCE_ML5_MTP_PRUNE_HISTORY=1 -e RADIANCE_ML5_MTP_SHEXP_OVERLAP=1"
run_ab "hip_spin_2"        16384 8192 3 0.85 "$BASE_ENV -e RADIANCE_HIP_SPIN_SYNC=2"
run_ab "mover_skip512"     16384 8192 3 0.85 "$BASE_ENV -e RADIANCE_MOVER_SKIP_PREFILL_MIN=512"
run_ab "stager_85"         16384 8192 3 0.85 "$BASE_ENV -e RADIANCE_STAGER_MAX_FRAC=85"
run_ab "pass_4096"         16384 8192 3 0.85 "-e RADIANCE_ML5_SHEXP_OVERLAP=1 -e RADIANCE_PREFILL_STAGE_MIN_ROWS=4097 -e RADIANCE_ML5_MOE_PASS_ROWS=4096"
run_ab "relu2_g256"        16384 8192 3 0.85 "$BASE_ENV -e RADIANCE_RELU2_G256=1"
run_ab "short_k_1024"      16384 8192 3 0.85 "$BASE_ENV -e RADIANCE_MOE_SHORT_K_WIDE_N=1024"

# Prefill chunk/stager sweeps
run_ab "prefill_16k_s2049" 16384 8192  3 0.85 "-e RADIANCE_ML5_SHEXP_OVERLAP=1 -e RADIANCE_PREFILL_STAGE_MIN_ROWS=2049 -e RADIANCE_ML5_MOE_PASS_ROWS=2048"
run_ab "prefill_24k_s4097" 24576 8192  3 0.85 "$BASE_ENV"
run_ab "prefill_32k_s4097" 32768 16384 3 0.85 "$BASE_ENV"

# Drafter sweeps
run_ab "draft_k3_s075"     16384 8192 3 0.75 "$BASE_ENV -e RADIANCE_DRAFT_DEPTH_PRIOR=nemochonk"
run_ab "draft_k5_s080"     16384 8192 5 0.80 "$BASE_ENV -e RADIANCE_DRAFT_DEPTH_PRIOR=nemochonk"
run_ab "draft_k5_s075"     16384 8192 5 0.75 "$BASE_ENV -e RADIANCE_DRAFT_DEPTH_PRIOR=nemochonk"
run_ab "draft_k5_s070"     16384 8192 5 0.70 "$BASE_ENV -e RADIANCE_DRAFT_DEPTH_PRIOR=nemochonk"

echo "=== [7B SUMMARY] ==="
python3 - "$OUT_DIR" <<'PY'
import glob, json, os, sys
d = sys.argv[1]
rows = []
for p in sorted(glob.glob(os.path.join(d, "ab_*.json"))):
    j = json.load(open(p))
    rows.append((j["label"], j["dec_med_tok_s"], j["p_2k5"]["prefill_tok_s"], j["p_33k"]["prefill_tok_s"], j["p_33k"]["ttft_s"], j["p_33k"]["max_temp_c"]))
print(f"{'label':<22} {'dec':>7} {'p2k5':>8} {'p33k':>8} {'33k_s':>7} {'maxT':>10}")
for r in rows:
    print(f"{r[0]:<22} {r[1]:>7.2f} {r[2]:>8.1f} {r[3]:>8.1f} {r[4]:>7.2f} {str(r[5]):>10}")
PY

echo "=== [7B COMBO PLAN] ==="
python3 - "$OUT_DIR" <<'PY'
import glob, json, math, os, shlex, sys

d = sys.argv[1]
data = {}
for p in sorted(glob.glob(os.path.join(d, "ab_*.json"))):
    j = json.load(open(p))
    data[j["label"]] = j

if "v2p1_base" not in data:
    raise SystemExit("ERROR: v2p1_base missing from ab_*.json")

base = data["v2p1_base"]
b_dec = float(base["dec_med_tok_s"])
b_p2k = float(base["p_2k5"]["prefill_tok_s"])
b_p33 = float(base["p_33k"]["prefill_tok_s"])

def gmean(j):
    return (max(1e-6, float(j["dec_med_tok_s"]))
            * max(1e-6, float(j["p_2k5"]["prefill_tok_s"]))
            * max(1e-6, float(j["p_33k"]["prefill_tok_s"]))) ** (1.0 / 3.0)

def qualifies(j):
    dec = float(j["dec_med_tok_s"])
    p2k = float(j["p_2k5"]["prefill_tok_s"])
    p33 = float(j["p_33k"]["prefill_tok_s"])
    if dec < b_dec * 0.985 or p33 < b_p33 * 0.98:
        return False
    return (dec >= b_dec * 1.01) or (p2k >= b_p2k * 1.01) or (p33 >= b_p33 * 1.01)

env_map = {
    "RADIANCE_ML5_SHEXP_OVERLAP": "1",
    "RADIANCE_PREFILL_STAGE_MIN_ROWS": "4097",
    "RADIANCE_ML5_MOE_PASS_ROWS": "2048",
}
chosen_labels = []

ortho = [
    ("moe_nt_off", {"RADIANCE_MOE_NT_LOAD": "0"}),
    ("gdp_nt_30", {"RADIANCE_GDP_STATE_NT_MB": "30"}),
    ("mtp_fp8_kv", {"RADIANCE_MTP_FP8_KV": "1"}),
    ("mtp_opts", {
        "RADIANCE_ML5_MTP_FUSE_SDSA_AR": "1",
        "RADIANCE_ML5_MTP_PRUNE_HISTORY": "1",
        "RADIANCE_ML5_MTP_SHEXP_OVERLAP": "1",
    }),
    ("hip_spin_2", {"RADIANCE_HIP_SPIN_SYNC": "2"}),
    ("mover_skip512", {"RADIANCE_MOVER_SKIP_PREFILL_MIN": "512"}),
    ("stager_85", {"RADIANCE_STAGER_MAX_FRAC": "85"}),
    ("pass_4096", {"RADIANCE_ML5_MOE_PASS_ROWS": "4096"}),
    ("relu2_g256", {"RADIANCE_RELU2_G256": "1"}),
    ("short_k_1024", {"RADIANCE_MOE_SHORT_K_WIDE_N": "1024"}),
]
for lbl, kvs in ortho:
    if lbl in data and qualifies(data[lbl]):
        env_map.update(kvs)
        chosen_labels.append(lbl)

# Best prefill shape
prefill_cands = [
    ("v2p1_base", 16384, 8192, "4097"),
    ("prefill_16k_s2049", 16384, 8192, "2049"),
    ("prefill_24k_s4097", 24576, 8192, "4097"),
    ("prefill_32k_s4097", 32768, 16384, "4097"),
]
best_pf = prefill_cands[0]
best_pf_score = gmean(base)
for cand in prefill_cands[1:]:
    lbl = cand[0]
    if lbl in data and qualifies(data[lbl]):
        sc = gmean(data[lbl])
        if sc > best_pf_score:
            best_pf_score = sc
            best_pf = cand
combo_batch, combo_ckpt, stage_min = best_pf[1], best_pf[2], best_pf[3]
if best_pf[0] != "v2p1_base":
    env_map["RADIANCE_PREFILL_STAGE_MIN_ROWS"] = stage_min
    chosen_labels.append(best_pf[0])

# Best drafter setting
draft_cands = [
    ("v2p1_base", 3, "0.85", False),
    ("draft_k3_s075", 3, "0.75", True),
    ("draft_k5_s080", 5, "0.80", True),
    ("draft_k5_s075", 5, "0.75", True),
    ("draft_k5_s070", 5, "0.70", True),
]
best_dr = draft_cands[0]
best_dr_score = gmean(base)
for cand in draft_cands[1:]:
    lbl = cand[0]
    if lbl in data and qualifies(data[lbl]):
        sc = gmean(data[lbl])
        if sc > best_dr_score:
            best_dr_score = sc
            best_dr = cand
combo_k, combo_stop = best_dr[1], best_dr[2]
if best_dr[3]:
    env_map["RADIANCE_DRAFT_DEPTH_PRIOR"] = "nemochonk"
    chosen_labels.append(best_dr[0])

combo_env = " ".join(f"-e {k}={v}" for k, v in env_map.items())
run_combo = 1 if len(chosen_labels) >= 2 else 0
with open(os.path.join(d, "combo_plan.sh"), "w") as f:
    f.write(f"RUN_COMBO={run_combo}\n")
    f.write(f"COMBO_BATCH={combo_batch}\n")
    f.write(f"COMBO_CKPT={combo_ckpt}\n")
    f.write(f"COMBO_K={combo_k}\n")
    f.write(f"COMBO_STOP={shlex.quote(combo_stop)}\n")
    f.write(f"COMBO_ENV={shlex.quote(combo_env)}\n")
    f.write(f"COMBO_LABELS={shlex.quote(','.join(chosen_labels))}\n")
print(f"[7B] combo_plan: run_combo={run_combo} labels={chosen_labels} batch={combo_batch} ckpt={combo_ckpt} K={combo_k} stop={combo_stop}")
PY

# shellcheck disable=SC1091
source "$OUT_DIR/combo_plan.sh"
if [[ "$RUN_COMBO" == "1" ]]; then
  run_ab "v2p1_combo" "$COMBO_BATCH" "$COMBO_CKPT" "$COMBO_K" "$COMBO_STOP" "$COMBO_ENV"
fi

echo "=== [7B WINNER SELECTION] ==="
python3 - "$OUT_DIR" <<'PY'
import glob, json, os, shlex, sys

d = sys.argv[1]
data = {}
for p in sorted(glob.glob(os.path.join(d, "ab_*.json"))):
    j = json.load(open(p))
    data[j["label"]] = j

base = data["v2p1_base"]
b_dec = float(base["dec_med_tok_s"])
b_p33 = float(base["p_33k"]["prefill_tok_s"])

base_env = "RADIANCE_ML5_SHEXP_OVERLAP=1 RADIANCE_PREFILL_STAGE_MIN_ROWS=4097 RADIANCE_ML5_MOE_PASS_ROWS=2048"
specs = {
    "v2p1_base":         (16384, 8192,  3, "0.85", f"-e {base_env.replace(' ', ' -e ')}"),
    "moe_nt_off":        (16384, 8192,  3, "0.85", f"-e {base_env.replace(' ', ' -e ')} -e RADIANCE_MOE_NT_LOAD=0"),
    "gdp_nt_30":         (16384, 8192,  3, "0.85", f"-e {base_env.replace(' ', ' -e ')} -e RADIANCE_GDP_STATE_NT_MB=30"),
    "mtp_fp8_kv":        (16384, 8192,  3, "0.85", f"-e {base_env.replace(' ', ' -e ')} -e RADIANCE_MTP_FP8_KV=1"),
    "mtp_opts":          (16384, 8192,  3, "0.85", f"-e {base_env.replace(' ', ' -e ')} -e RADIANCE_ML5_MTP_FUSE_SDSA_AR=1 -e RADIANCE_ML5_MTP_PRUNE_HISTORY=1 -e RADIANCE_ML5_MTP_SHEXP_OVERLAP=1"),
    "hip_spin_2":        (16384, 8192,  3, "0.85", f"-e {base_env.replace(' ', ' -e ')} -e RADIANCE_HIP_SPIN_SYNC=2"),
    "mover_skip512":     (16384, 8192,  3, "0.85", f"-e {base_env.replace(' ', ' -e ')} -e RADIANCE_MOVER_SKIP_PREFILL_MIN=512"),
    "stager_85":         (16384, 8192,  3, "0.85", f"-e {base_env.replace(' ', ' -e ')} -e RADIANCE_STAGER_MAX_FRAC=85"),
    "pass_4096":         (16384, 8192,  3, "0.85", "-e RADIANCE_ML5_SHEXP_OVERLAP=1 -e RADIANCE_PREFILL_STAGE_MIN_ROWS=4097 -e RADIANCE_ML5_MOE_PASS_ROWS=4096"),
    "relu2_g256":        (16384, 8192,  3, "0.85", f"-e {base_env.replace(' ', ' -e ')} -e RADIANCE_RELU2_G256=1"),
    "short_k_1024":      (16384, 8192,  3, "0.85", f"-e {base_env.replace(' ', ' -e ')} -e RADIANCE_MOE_SHORT_K_WIDE_N=1024"),
    "prefill_16k_s2049": (16384, 8192,  3, "0.85", "-e RADIANCE_ML5_SHEXP_OVERLAP=1 -e RADIANCE_PREFILL_STAGE_MIN_ROWS=2049 -e RADIANCE_ML5_MOE_PASS_ROWS=2048"),
    "prefill_24k_s4097": (24576, 8192,  3, "0.85", f"-e {base_env.replace(' ', ' -e ')}"),
    "prefill_32k_s4097": (32768, 16384, 3, "0.85", f"-e {base_env.replace(' ', ' -e ')}"),
    "draft_k3_s075":     (16384, 8192,  3, "0.75", f"-e {base_env.replace(' ', ' -e ')} -e RADIANCE_DRAFT_DEPTH_PRIOR=nemochonk"),
    "draft_k5_s080":     (16384, 8192,  5, "0.80", f"-e {base_env.replace(' ', ' -e ')} -e RADIANCE_DRAFT_DEPTH_PRIOR=nemochonk"),
    "draft_k5_s075":     (16384, 8192,  5, "0.75", f"-e {base_env.replace(' ', ' -e ')} -e RADIANCE_DRAFT_DEPTH_PRIOR=nemochonk"),
    "draft_k5_s070":     (16384, 8192,  5, "0.70", f"-e {base_env.replace(' ', ' -e ')} -e RADIANCE_DRAFT_DEPTH_PRIOR=nemochonk"),
}

# Load combo spec if present
combo_vals = {}
for line in open(os.path.join(d, "combo_plan.sh")):
    if "=" in line:
        k, v = line.strip().split("=", 1)
        combo_vals[k] = shlex.split(v)[0] if v else ""
if "v2p1_combo" in data:
    specs["v2p1_combo"] = (
        int(combo_vals["COMBO_BATCH"]),
        int(combo_vals["COMBO_CKPT"]),
        int(combo_vals["COMBO_K"]),
        combo_vals["COMBO_STOP"],
        combo_vals["COMBO_ENV"],
    )

def gmean(j):
    return (max(1e-6, float(j["dec_med_tok_s"]))
            * max(1e-6, float(j["p_2k5"]["prefill_tok_s"]))
            * max(1e-6, float(j["p_33k"]["prefill_tok_s"]))) ** (1.0 / 3.0)

best_single_lbl = "v2p1_base"
best_single_sc = -1.0
for lbl, j in data.items():
    if lbl == "v2p1_combo" or lbl not in specs:
        continue
    if float(j["dec_med_tok_s"]) < 0.98 * b_dec or float(j["p_33k"]["prefill_tok_s"]) < 0.98 * b_p33:
        continue
    sc = gmean(j)
    if sc > best_single_sc:
        best_single_sc = sc
        best_single_lbl = lbl

cands = ["v2p1_base", best_single_lbl]
if "v2p1_combo" in data:
    cj = data["v2p1_combo"]
    if float(cj["dec_med_tok_s"]) >= 0.98 * b_dec and float(cj["p_33k"]["prefill_tok_s"]) >= 0.98 * b_p33:
        cands.append("v2p1_combo")

win_lbl = max(cands, key=lambda l: gmean(data[l]))
wb, wc, wk, ws, we = specs[win_lbl]
wj = data[win_lbl]
summary = {
    "winner": win_lbl,
    "best_single": best_single_lbl,
    "candidates_considered": list(dict.fromkeys(cands)),
    "batch": wb,
    "ckpt": wc,
    "k": wk,
    "stop": ws,
    "env": we,
    "geomean": round(gmean(wj), 3),
    "base_geomean": round(gmean(base), 3),
    "dec_med_tok_s": wj["dec_med_tok_s"],
    "p_2k5_tok_s": wj["p_2k5"]["prefill_tok_s"],
    "p_33k_tok_s": wj["p_33k"]["prefill_tok_s"],
    "combo_labels": combo_vals.get("COMBO_LABELS", ""),
}
json.dump(summary, open(os.path.join(d, "winner.json"), "w"), indent=2)
with open(os.path.join(d, "winner.sh"), "w") as f:
    f.write(f"WIN_LABEL={shlex.quote(win_lbl)}\n")
    f.write(f"WIN_BATCH={wb}\n")
    f.write(f"WIN_CKPT={wc}\n")
    f.write(f"WIN_K={wk}\n")
    f.write(f"WIN_STOP={shlex.quote(ws)}\n")
    f.write(f"WIN_ENV={shlex.quote(we)}\n")
print(f"[7B WINNER] {win_lbl}: geomean={summary['geomean']} (base={summary['base_geomean']}) | dec={summary['dec_med_tok_s']} p2k5={summary['p_2k5_tok_s']} p33k={summary['p_33k_tok_s']}")
PY

# 7C: Full release suite on selected winner (unless V2_P1_SKIP_7C=1 or caller overrides winner args)
if [[ "${V2_P1_SKIP_7C:-0}" != "1" ]]; then
  if [[ -z "${V2_P1_WIN_ENV:-}" && -f "$OUT_DIR/winner.sh" ]]; then
    # shellcheck disable=SC1091
    source "$OUT_DIR/winner.sh"
  else
    WIN_LABEL="override"
    WIN_BATCH="${V2_P1_WIN_BATCH:-16384}"
    WIN_CKPT="${V2_P1_WIN_CKPT:-8192}"
    WIN_K="${V2_P1_WIN_K:-3}"
    WIN_STOP="${V2_P1_WIN_STOP:-0.85}"
    WIN_ENV="${V2_P1_WIN_ENV:-$BASE_ENV}"
  fi
  echo "=== [7C] Full Suite on ${WIN_LABEL} (batch=${WIN_BATCH} ckpt=${WIN_CKPT} K=${WIN_K} stop=${WIN_STOP} env=${WIN_ENV}) ==="
  wait_cool 85
  abort_if_hot
  WIN_CFG="$OUT_DIR/radiance-v2-p1-winner.yaml"
  write_cfg "$WIN_CFG" "$WIN_BATCH" "$WIN_CKPT" "$WIN_K" "$WIN_STOP" false
  # shellcheck disable=SC2086
  docker run -d --name "$CNAME" --network host \
    --device /dev/kfd --device /dev/dri \
    "${GPU_GROUPS[@]}" \
    --security-opt seccomp=unconfined \
    --ipc=host --ulimit memlock=-1:-1 --ulimit stack=67108864 \
    -v "$MODELS:/models:ro" \
    -v "$WIN_CFG:/cfg.yaml:ro" \
    -v "$OUT_DIR:/out" \
    -e RADIANCE_DRAFT_RESIDENCY_MULT=3.0 \
    $WIN_ENV \
    "$IMG" --config /cfg.yaml >/dev/null
  wait_ready
  python3 "$REPO/scripts/bench_nemochonk.py" --base "$BASE" --model "$MODEL_ID" --out "$OUT_DIR/bench_v2_p1.json"
  python3 "$REPO/scripts/bench_nemochonk_agentic.py" --base "$BASE" --model "$MODEL_ID" --out "$OUT_DIR/agentic_v2_p1.json"
  python3 "$REPO/scripts/verify_nemochonk_quality.py" --base "$BASE" --model "$MODEL_ID" --out "$OUT_DIR/quality_v2_p1.json"
  python3 "$REPO/scripts/verify_hermes_stress.py" --base "$BASE" --model "$MODEL_ID" --out "$OUT_DIR/hermes_stress_v2_p1.json"
  docker stop -t 15 "$CNAME" >/dev/null 2>&1 || true
  docker logs "$CNAME" 2>&1 | grep -i -E "coded form|VRAM budget|experts |kv cache|prefill staging|arena:|cpu tail|lends |mover|timeout|warn|error|req " > "$OUT_DIR/v2_p1_winner_log.txt" || true
  cleanup

  echo "=== [7C] --profile-ops capture ==="
  wait_cool 85
  PROF_CFG="$OUT_DIR/v2_p1_prof.yaml"
  write_cfg "$PROF_CFG" "$WIN_BATCH" "$WIN_CKPT" "$WIN_K" "$WIN_STOP" true
  # shellcheck disable=SC2086
  docker run -d --name "$CNAME" --network host \
    --device /dev/kfd --device /dev/dri \
    "${GPU_GROUPS[@]}" \
    --security-opt seccomp=unconfined \
    --ipc=host --ulimit memlock=-1:-1 --ulimit stack=67108864 \
    -v "$MODELS:/models:ro" \
    -v "$PROF_CFG:/cfg.yaml:ro" \
    -v "$OUT_DIR:/out" \
    -e RADIANCE_DRAFT_RESIDENCY_MULT=3.0 \
    $WIN_ENV \
    "$IMG" --config /cfg.yaml >/dev/null
  wait_ready
  python3 "$REPO/scripts/bench_nemochonk.py" --base "$BASE" --model "$MODEL_ID" --cells warm --out "$OUT_DIR/v2_p1_prof_warm.json"
  docker stop -t 15 "$CNAME" >/dev/null 2>&1 || true
  docker logs "$CNAME" > "$OUT_DIR/profile_ops_v2_p1.txt" 2>&1 || true
  cleanup
fi
echo "=== PASS 1 GPU WINDOW #7 COMPLETE ==="
