#!/usr/bin/env bash
set -euo pipefail

# Pass 2 (v2.0.0-p2) GPU Window #8:
#   8A.1: targeted + full r4d_selftest (from nemochonk-build:v2p2, expecting 666/666, 0 fails)
#   8A.2: CPU_TAIL_CHECK=1 on v2.0.0-p2 (WRows=4, rel_l2 < 5e-4, 0 merge timeouts)
#   8B:   13 curated A/B configs + auto p2_combo + winner.json
#   8C:   full suite (bench, agentic, quality, hermes_stress, --profile-ops) on winner

REPO="/mnt/fast-storage/nemochonk-radiance"
MODELS="/mnt/fast-storage/NemoChonk-Flash-422B-Derisked-rad"
OUT_DIR="$REPO/docs/v2_p2"
IMG="${V2_P2_IMG:-nemochonk-flash-422b-r9700-radiance:v2.0.0-p2}"
BUILD_IMG="${V2_P2_BUILD_IMG:-nemochonk-build:v2p2}"
CNAME="nemochonk-bench-v2p2"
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
    echo "[v2p2] cooling: max_temp=${t}C > ${target}C; sleeping 5s"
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
      echo "[v2p2] server ready after ${elapsed}s"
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
                print(f"ABORT: mid-probe thermal limit ({t}C >= 108C) during pause before {stage}", flush=True)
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
  echo "=== [8B] ${label} (batch=${max_batch} ckpt=${ckpt_int} K=${spec_k} stop=${depth_stop} temp=$(max_temp_c)C) ==="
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
    echo "WARN: ${label} failed to start; saving err log" >&2
    docker logs --tail 100 "$CNAME" > "$OUT_DIR/ab_${label}.err.txt" 2>&1 || true
    cleanup
    return 0
  fi
  docker logs "$CNAME" 2>&1 | grep -i -E "coded form|VRAM budget|experts |kv cache|prefill staging|arena:|cpu tail|settled|draft|lends |warn|error" > "$OUT_DIR/ab_${label}.startup.txt" || true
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
  docker logs "$CNAME" 2>&1 | grep -i -E "coded form|cpu tail:|mover:|timeout|warn|error" >> "$OUT_DIR/ab_${label}.startup.txt" || true
  if grep -q '"completion_tokens": 0' "$OUT_DIR/ab_${label}.json" 2>/dev/null; then
    docker logs --tail 120 "$CNAME" > "$OUT_DIR/ab_${label}.err.txt" 2>&1 || true
  fi
  cleanup
}

if [[ "${V2_P2_SKIP_SELFTEST:-0}" != "1" ]]; then
  echo "=== [8A.1a] Targeted r4d_selftest (oracle fix + moe_gemm_mxfp4a8) ==="
  abort_if_hot
  docker run --rm --device /dev/kfd --device /dev/dri "${GPU_GROUPS[@]}" \
    --security-opt seccomp=unconfined --ipc=host --ulimit memlock=-1:-1 \
    "$BUILD_IMG" /build/bin/r4d_selftest /build/radiance_home/kernels/libr4d.so \
    --case ar_wres_write_read_had_quant_iq8r --case ar_wres_write_read_had_quant_iq8r_host \
    --case moe_gemm_mxfp4a8 > "$OUT_DIR/8a_r4d_selftest_targeted.txt" 2>&1 \
    || { tail -n 60 "$OUT_DIR/8a_r4d_selftest_targeted.txt" >&2; echo "ABORT: targeted r4d_selftest failed" >&2; exit 2; }
  tail -n 15 "$OUT_DIR/8a_r4d_selftest_targeted.txt"

  echo "=== [8A.1b] Full r4d_selftest (expecting 0 failures) ==="
  abort_if_hot
  docker run --rm --device /dev/kfd --device /dev/dri "${GPU_GROUPS[@]}" \
    --security-opt seccomp=unconfined --ipc=host --ulimit memlock=-1:-1 \
    "$BUILD_IMG" /build/bin/r4d_selftest /build/radiance_home/kernels/libr4d.so \
    > "$OUT_DIR/8a_r4d_selftest.txt" 2>&1 \
    || { tail -n 60 "$OUT_DIR/8a_r4d_selftest.txt" >&2; echo "ABORT: full r4d_selftest failed" >&2; exit 2; }
  tail -n 15 "$OUT_DIR/8a_r4d_selftest.txt"
else
  echo "=== [8A.1] Skipping r4d_selftest ==="
fi

BASE_ENV="-e RADIANCE_ML5_SHEXP_OVERLAP=1 -e RADIANCE_PREFILL_STAGE_MIN_ROWS=4097 -e RADIANCE_ML5_MOE_PASS_ROWS=4096 -e RADIANCE_MOE_SHORT_K_WIDE_N=1024 -e RADIANCE_MOE_RUN_K3584=1 -e RADIANCE_CPUTAIL_WROWS4_MAX_NG=128"

if [[ "${V2_P2_SKIP_8A2:-0}" != "1" ]]; then
  echo "=== [8A.2] CPU_TAIL_CHECK=1 (WRows=4) on ${IMG} ==="
  wait_cool 85
  abort_if_hot
  CHK_CFG="$OUT_DIR/8a_check.yaml"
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
print("[8A.2] probe ok:", d["usage"])
PY
  docker stop -t 10 "$CNAME" >/dev/null 2>&1 || true
  docker logs "$CNAME" 2>&1 | grep -i -E "coded form|cpu tail:|check rows|rel l2|timeout|error" > "$OUT_DIR/8a_cputail_check.txt" || true
  cat "$OUT_DIR/8a_cputail_check.txt"
  if grep -qiE "merge timeouts [1-9]" "$OUT_DIR/8a_cputail_check.txt"; then
    echo "ABORT: CPU_TAIL merge timeouts > 0 in 8A.2" >&2
    cleanup
    exit 3
  fi
  cleanup
fi

# 8B: 13 curated A/B configs
run_ab "p2_base"           16384 8192  3 0.85 "$BASE_ENV"
run_ab "p2_run_k3584_off"  16384 8192  3 0.85 "$BASE_ENV -e RADIANCE_MOE_RUN_K3584=0"
run_ab "p2_wrows4_off"     16384 8192  3 0.85 "$BASE_ENV -e RADIANCE_CPUTAIL_WROWS4_MAX_NG=32"
run_ab "p2_stager85"       16384 8192  3 0.85 "$BASE_ENV -e RADIANCE_STAGER_MAX_FRAC=85"
run_ab "p2_pass8192_s85"   16384 8192  3 0.85 "-e RADIANCE_ML5_SHEXP_OVERLAP=1 -e RADIANCE_PREFILL_STAGE_MIN_ROWS=4097 -e RADIANCE_ML5_MOE_PASS_ROWS=8192 -e RADIANCE_MOE_SHORT_K_WIDE_N=1024 -e RADIANCE_MOE_RUN_K3584=1 -e RADIANCE_CPUTAIL_WROWS4_MAX_NG=128 -e RADIANCE_STAGER_MAX_FRAC=85"
run_ab "p2_32k_p4096_s85"  32768 16384 3 0.85 "$BASE_ENV -e RADIANCE_STAGER_MAX_FRAC=85"
run_ab "p2_32k_p8192_s85"  32768 16384 3 0.85 "-e RADIANCE_ML5_SHEXP_OVERLAP=1 -e RADIANCE_PREFILL_STAGE_MIN_ROWS=4097 -e RADIANCE_ML5_MOE_PASS_ROWS=8192 -e RADIANCE_MOE_SHORT_K_WIDE_N=1024 -e RADIANCE_MOE_RUN_K3584=1 -e RADIANCE_CPUTAIL_WROWS4_MAX_NG=128 -e RADIANCE_STAGER_MAX_FRAC=85"
run_ab "p2_partial256"     16384 8192  3 0.85 "$BASE_ENV -e RADIANCE_STAGER_MAX_FRAC=85 -e RADIANCE_PARTIAL_STAGE_MAX_MIB=256 -e RADIANCE_PARTIAL_STAGE_MIN_ROWS=1024"
run_ab "p2_mtp_fp8_kv"     16384 8192  3 0.85 "$BASE_ENV -e RADIANCE_MTP_FP8_KV=1"
run_ab "p2_mtp_fuse_ar"    16384 8192  3 0.85 "$BASE_ENV -e RADIANCE_ML5_MTP_FUSE_SDSA_AR=1"
run_ab "p2_mtp_prune_hist" 16384 8192  3 0.85 "$BASE_ENV -e RADIANCE_ML5_MTP_PRUNE_HISTORY=1"
run_ab "p2_mtp_shexp_ovl"  16384 8192  3 0.85 "$BASE_ENV -e RADIANCE_ML5_MTP_SHEXP_OVERLAP=1"
run_ab "p2_spec_quad_mono" 16384 8192  3 0.85 "$BASE_ENV -e RADIANCE_SPEC_QUAD_PRIOR=1 -e RADIANCE_SPEC_MONO_SURV=1"

echo "=== [8B SUMMARY] ==="
python3 - "$OUT_DIR" <<'PY'
import glob, json, os, sys
d = sys.argv[1]
print(f"{'label':<22} {'dec':>7} {'p2k5':>8} {'2k5_s':>6} {'p33k':>8} {'33k_s':>6} {'maxT':>10}")
for p in sorted(glob.glob(os.path.join(d, "ab_*.json"))):
    j = json.load(open(p))
    print(f"{j['label']:<22} {j['dec_med_tok_s']:>7.2f} {j['p_2k5']['prefill_tok_s']:>8.1f} {j['p_2k5']['ttft_s']:>6.2f} {j['p_33k']['prefill_tok_s']:>8.1f} {j['p_33k']['ttft_s']:>6.2f} {str(j['p_33k']['max_temp_c']):>10}")
PY

echo "=== [8B COMBO PLAN] ==="
python3 - "$OUT_DIR" <<'PY'
import glob, json, os, shlex, sys
d = sys.argv[1]
data = {json.load(open(p))["label"]: json.load(open(p)) for p in sorted(glob.glob(os.path.join(d, "ab_*.json")))}
base = data["p2_base"]
b_dec = float(base["dec_med_tok_s"])
b_p2k = float(base["p_2k5"]["prefill_tok_s"])
b_p33 = float(base["p_33k"]["prefill_tok_s"])

def gmean(j):
    return (max(1e-6, float(j["dec_med_tok_s"])) * max(1e-6, float(j["p_2k5"]["prefill_tok_s"])) * max(1e-6, float(j["p_33k"]["prefill_tok_s"]))) ** (1.0 / 3.0)

def valid_ok(j, dec_floor=0.95, p33_floor=0.98):
    if float(j["dec_med_tok_s"]) <= 0 or float(j["p_2k5"]["prefill_tok_s"]) <= 0 or float(j["p_33k"]["prefill_tok_s"]) <= 0:
        return False
    mt = max(j["p_33k"].get("max_temp_c") or [0])
    if mt >= 107:
        return False
    return float(j["dec_med_tok_s"]) >= b_dec * dec_floor and float(j["p_33k"]["prefill_tok_s"]) >= b_p33 * p33_floor

def improves(j):
    return valid_ok(j) and (
        float(j["dec_med_tok_s"]) >= b_dec * 1.01
        or float(j["p_2k5"]["prefill_tok_s"]) >= b_p2k * 1.01
        or float(j["p_33k"]["prefill_tok_s"]) >= b_p33 * 1.01
    )

env_map = {
    "RADIANCE_ML5_SHEXP_OVERLAP": "1",
    "RADIANCE_PREFILL_STAGE_MIN_ROWS": "4097",
    "RADIANCE_ML5_MOE_PASS_ROWS": "4096",
    "RADIANCE_MOE_SHORT_K_WIDE_N": "1024",
    "RADIANCE_MOE_RUN_K3584": "1",
    "RADIANCE_CPUTAIL_WROWS4_MAX_NG": "128",
}
chosen = []

# Best prefill shape
pf_cands = [
    ("p2_base", 16384, 8192, {}),
    ("p2_stager85", 16384, 8192, {"RADIANCE_STAGER_MAX_FRAC": "85"}),
    ("p2_pass8192_s85", 16384, 8192, {"RADIANCE_ML5_MOE_PASS_ROWS": "8192", "RADIANCE_STAGER_MAX_FRAC": "85"}),
    ("p2_32k_p4096_s85", 32768, 16384, {"RADIANCE_STAGER_MAX_FRAC": "85"}),
    ("p2_32k_p8192_s85", 32768, 16384, {"RADIANCE_ML5_MOE_PASS_ROWS": "8192", "RADIANCE_STAGER_MAX_FRAC": "85"}),
]
best_pf = max([c for c in pf_cands if c[0] in data and valid_ok(data[c[0]])], key=lambda c: gmean(data[c[0]]), default=pf_cands[0])
cb, cc = best_pf[1], best_pf[2]
if best_pf[0] != "p2_base":
    env_map.update(best_pf[3]); chosen.append(best_pf[0])

# Revert checks
if "p2_run_k3584_off" in data and valid_ok(data["p2_run_k3584_off"]) and gmean(data["p2_run_k3584_off"]) > gmean(base) * 1.015:
    env_map["RADIANCE_MOE_RUN_K3584"] = "0"; chosen.append("p2_run_k3584_off")
if "p2_wrows4_off" in data and valid_ok(data["p2_wrows4_off"]) and gmean(data["p2_wrows4_off"]) > gmean(base) * 1.015:
    env_map["RADIANCE_CPUTAIL_WROWS4_MAX_NG"] = "32"; chosen.append("p2_wrows4_off")

# Orthogonal wins
ortho = [
    ("p2_partial256", {"RADIANCE_PARTIAL_STAGE_MAX_MIB": "256", "RADIANCE_PARTIAL_STAGE_MIN_ROWS": "1024", "RADIANCE_STAGER_MAX_FRAC": "85"}),
    ("p2_mtp_fp8_kv", {"RADIANCE_MTP_FP8_KV": "1"}),
    ("p2_mtp_fuse_ar", {"RADIANCE_ML5_MTP_FUSE_SDSA_AR": "1"}),
    ("p2_mtp_prune_hist", {"RADIANCE_ML5_MTP_PRUNE_HISTORY": "1"}),
    ("p2_mtp_shexp_ovl", {"RADIANCE_ML5_MTP_SHEXP_OVERLAP": "1"}),
    ("p2_spec_quad_mono", {"RADIANCE_SPEC_QUAD_PRIOR": "1", "RADIANCE_SPEC_MONO_SURV": "1"}),
]
for lbl, kvs in ortho:
    if lbl in data and improves(data[lbl]):
        env_map.update(kvs); chosen.append(lbl)

combo_env = " ".join(f"-e {k}={v}" for k, v in env_map.items())
run_combo = 1 if len(chosen) >= 2 else 0
with open(os.path.join(d, "combo_plan.sh"), "w") as f:
    f.write(f"RUN_COMBO={run_combo}\nCOMBO_BATCH={cb}\nCOMBO_CKPT={cc}\nCOMBO_K=3\nCOMBO_STOP='0.85'\nCOMBO_ENV={shlex.quote(combo_env)}\nCOMBO_LABELS={shlex.quote(','.join(chosen))}\n")
print(f"[8B] combo_plan: run_combo={run_combo} chosen={chosen} batch={cb} ckpt={cc}")
PY

# shellcheck disable=SC1091
source "$OUT_DIR/combo_plan.sh"
if [[ "$RUN_COMBO" == "1" ]]; then
  run_ab "p2_combo" "$COMBO_BATCH" "$COMBO_CKPT" "$COMBO_K" "$COMBO_STOP" "$COMBO_ENV"
fi

echo "=== [8B WINNER] ==="
python3 - "$OUT_DIR" <<'PY'
import glob, json, os, shlex, sys
d = sys.argv[1]
data = {json.load(open(p))["label"]: json.load(open(p)) for p in sorted(glob.glob(os.path.join(d, "ab_*.json")))}
base = data["p2_base"]
b_dec = float(base["dec_med_tok_s"])

base_env = "-e RADIANCE_ML5_SHEXP_OVERLAP=1 -e RADIANCE_PREFILL_STAGE_MIN_ROWS=4097 -e RADIANCE_ML5_MOE_PASS_ROWS=4096 -e RADIANCE_MOE_SHORT_K_WIDE_N=1024 -e RADIANCE_MOE_RUN_K3584=1 -e RADIANCE_CPUTAIL_WROWS4_MAX_NG=128"
specs = {
    "p2_base":           (16384, 8192,  3, "0.85", base_env),
    "p2_run_k3584_off":  (16384, 8192,  3, "0.85", base_env + " -e RADIANCE_MOE_RUN_K3584=0"),
    "p2_wrows4_off":     (16384, 8192,  3, "0.85", base_env + " -e RADIANCE_CPUTAIL_WROWS4_MAX_NG=32"),
    "p2_stager85":       (16384, 8192,  3, "0.85", base_env + " -e RADIANCE_STAGER_MAX_FRAC=85"),
    "p2_pass8192_s85":   (16384, 8192,  3, "0.85", "-e RADIANCE_ML5_SHEXP_OVERLAP=1 -e RADIANCE_PREFILL_STAGE_MIN_ROWS=4097 -e RADIANCE_ML5_MOE_PASS_ROWS=8192 -e RADIANCE_MOE_SHORT_K_WIDE_N=1024 -e RADIANCE_MOE_RUN_K3584=1 -e RADIANCE_CPUTAIL_WROWS4_MAX_NG=128 -e RADIANCE_STAGER_MAX_FRAC=85"),
    "p2_32k_p4096_s85":  (32768, 16384, 3, "0.85", base_env + " -e RADIANCE_STAGER_MAX_FRAC=85"),
    "p2_32k_p8192_s85":  (32768, 16384, 3, "0.85", "-e RADIANCE_ML5_SHEXP_OVERLAP=1 -e RADIANCE_PREFILL_STAGE_MIN_ROWS=4097 -e RADIANCE_ML5_MOE_PASS_ROWS=8192 -e RADIANCE_MOE_SHORT_K_WIDE_N=1024 -e RADIANCE_MOE_RUN_K3584=1 -e RADIANCE_CPUTAIL_WROWS4_MAX_NG=128 -e RADIANCE_STAGER_MAX_FRAC=85"),
    "p2_partial256":     (16384, 8192,  3, "0.85", base_env + " -e RADIANCE_STAGER_MAX_FRAC=85 -e RADIANCE_PARTIAL_STAGE_MAX_MIB=256 -e RADIANCE_PARTIAL_STAGE_MIN_ROWS=1024"),
    "p2_mtp_fp8_kv":     (16384, 8192,  3, "0.85", base_env + " -e RADIANCE_MTP_FP8_KV=1"),
    "p2_mtp_fuse_ar":    (16384, 8192,  3, "0.85", base_env + " -e RADIANCE_ML5_MTP_FUSE_SDSA_AR=1"),
    "p2_mtp_prune_hist": (16384, 8192,  3, "0.85", base_env + " -e RADIANCE_ML5_MTP_PRUNE_HISTORY=1"),
    "p2_mtp_shexp_ovl":  (16384, 8192,  3, "0.85", base_env + " -e RADIANCE_ML5_MTP_SHEXP_OVERLAP=1"),
    "p2_spec_quad_mono": (16384, 8192,  3, "0.85", base_env + " -e RADIANCE_SPEC_QUAD_PRIOR=1 -e RADIANCE_SPEC_MONO_SURV=1"),
}
cv = {}
for line in open(os.path.join(d, "combo_plan.sh")):
    if "=" in line:
        k, v = line.strip().split("=", 1)
        cv[k] = shlex.split(v)[0] if v else ""
if "p2_combo" in data:
    specs["p2_combo"] = (int(cv["COMBO_BATCH"]), int(cv["COMBO_CKPT"]), int(cv["COMBO_K"]), cv["COMBO_STOP"], cv["COMBO_ENV"])

def gmean(j):
    return (max(1e-6, float(j["dec_med_tok_s"])) * max(1e-6, float(j["p_2k5"]["prefill_tok_s"])) * max(1e-6, float(j["p_33k"]["prefill_tok_s"]))) ** (1.0 / 3.0)

valid = []
for lbl, j in data.items():
    if lbl not in specs: continue
    mt = max(j["p_33k"].get("max_temp_c") or [0])
    if float(j["dec_med_tok_s"]) >= 0.94 * b_dec and float(j["p_2k5"]["prefill_tok_s"]) > 0 and float(j["p_33k"]["prefill_tok_s"]) > 0 and mt < 107:
        valid.append(lbl)
if not valid: valid = ["p2_base"]
win = max(valid, key=lambda l: gmean(data[l]))
wb, wc, wk, ws, we = specs[win]
wj = data[win]
out = {
    "winner": win, "batch": wb, "ckpt": wc, "k": wk, "stop": ws, "env": we,
    "geomean": round(gmean(wj), 3), "base_geomean": round(gmean(base), 3),
    "dec_med_tok_s": wj["dec_med_tok_s"], "p_2k5_tok_s": wj["p_2k5"]["prefill_tok_s"], "p_33k_tok_s": wj["p_33k"]["prefill_tok_s"],
    "max_temp_c": wj["p_33k"]["max_temp_c"], "combo_labels": cv.get("COMBO_LABELS", ""),
}
json.dump(out, open(os.path.join(d, "winner.json"), "w"), indent=2)
with open(os.path.join(d, "winner.sh"), "w") as f:
    f.write(f"WIN_LABEL={shlex.quote(win)}\nWIN_BATCH={wb}\nWIN_CKPT={wc}\nWIN_K={wk}\nWIN_STOP={shlex.quote(ws)}\nWIN_ENV={shlex.quote(we)}\n")
print(f"[8B WINNER] {win}: geomean={out['geomean']} (base={out['base_geomean']}) dec={out['dec_med_tok_s']} p2k5={out['p_2k5_tok_s']} p33k={out['p_33k_tok_s']} maxT={out['max_temp_c']}")
PY

if [[ "${V2_P2_SKIP_8C:-0}" != "1" ]]; then
  # shellcheck disable=SC1091
  source "$OUT_DIR/winner.sh"
  echo "=== [8C] Full Suite on ${WIN_LABEL} (batch=${WIN_BATCH} ckpt=${WIN_CKPT} K=${WIN_K} stop=${WIN_STOP}) ==="
  wait_cool 85
  abort_if_hot
  WIN_CFG="$OUT_DIR/radiance-v2-p2-winner.yaml"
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
  python3 "$REPO/scripts/bench_nemochonk.py" --base "$BASE" --model "$MODEL_ID" --out "$OUT_DIR/bench_v2_p2.json"
  python3 "$REPO/scripts/bench_nemochonk_agentic.py" --base "$BASE" --model "$MODEL_ID" --out "$OUT_DIR/agentic_v2_p2.json"
  set +e
  python3 "$REPO/scripts/verify_nemochonk_quality.py" --base "$BASE" --model "$MODEL_ID" --out "$OUT_DIR/quality_v2_p2.json"
  echo $? > "$OUT_DIR/quality_rc.txt"
  python3 "$REPO/scripts/verify_hermes_stress.py" --base "$BASE" --model "$MODEL_ID" --out "$OUT_DIR/hermes_stress_v2_p2.json"
  echo $? > "$OUT_DIR/stress_rc.txt"
  set -e
  docker stop -t 15 "$CNAME" >/dev/null 2>&1 || true
  docker logs "$CNAME" 2>&1 | grep -i -E "coded form|VRAM budget|experts |kv cache|prefill staging|arena:|cpu tail|lends |mover|timeout|warn|error|req " > "$OUT_DIR/v2_p2_winner_log.txt" || true
  cleanup

  echo "=== [8C] --profile-ops capture ==="
  wait_cool 85
  PROF_CFG="$OUT_DIR/v2_p2_prof.yaml"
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
  python3 "$REPO/scripts/bench_nemochonk.py" --base "$BASE" --model "$MODEL_ID" --cells warm --out "$OUT_DIR/v2_p2_prof_warm.json"
  docker stop -t 15 "$CNAME" >/dev/null 2>&1 || true
  docker logs "$CNAME" > "$OUT_DIR/profile_ops_v2_p2.txt" 2>&1 || true
  cleanup
fi
echo "=== PASS 2 GPU WINDOW #8 COMPLETE ==="
