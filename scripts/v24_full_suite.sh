#!/usr/bin/env bash
set -euo pipefail

# Window #13C: Full v2.4.0 release verification suite on nemochonk-radiance:v240-rc
# NO extra -e overrides on docker run so Dockerfile defaults are verified end-to-end.
#   13C.0: Targeted post-reset r4d_selftest -> docs/v2_4_p1/13c_r4d_selftest_targeted.txt
#   13C.1: bench_nemochonk.py -> docs/v2_4_p1/bench_v2_4.json
#   13C.2: bench_nemochonk_agentic.py -> docs/v2_4_p1/agentic_v2_4.json
#   13C.3: verify_nemochonk_quality.py --reasoning-effort high -> docs/v2_4_p1/quality_v2_4.json
#   13C.4: production low-effort cyber probe -> docs/v2_4_p1/quality_v2_4_low_cyber.json
#   13C.5: verify_hermes_stress.py -> docs/v2_4_p1/stress_v2_4.json
#   13C.6: pure-phase profile-ops (warm decode + 3.2K prefill + 6.0K prefill)

REPO="/mnt/fast-storage/nemochonk-radiance"
MODELS="/mnt/fast-storage/NemoChonk-Flash-422B-Derisked-rad"
OUT_DIR="${V24_OUT_DIR:-$REPO/docs/v2_4_p2}"
IMG="${V24_RC_IMG:-nemochonk-radiance:v240-rc2}"
CNAME="nemochonk-bench-v24full"
PORT=8000
BASE="http://127.0.0.1:${PORT}"
MODEL_ID="nemochonk-flash-422b-derisked"

mkdir -p "$OUT_DIR"
chmod 1777 "$OUT_DIR"
RENDER_GID="$(stat -c %g /dev/kfd)"
VIDEO_GID="$(getent group video | cut -d: -f3)"
GPU_GROUPS=(--group-add "$RENDER_GID" --group-add "$VIDEO_GID")

cleanup() {
  docker rm -f "$CNAME" "${CNAME}-selftest" >/dev/null 2>&1 || true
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
  local target="${1:-80}"
  for _ in $(seq 1 60); do
    local t
    t="$(max_temp_c)"
    if (( t <= target )); then return 0; fi
    echo "[13C] cooling: max_temp=${t}C > ${target}C; sleeping 5s"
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
      echo "[13C] server ready after ${elapsed}s"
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
  return 1
}

write_cfg() {
  local path="$1" profile_ops="${2:-false}" effort="${3:-high}"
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
    reasoning-effort: ${effort}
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
    prefix-cache-mib: 32768
    checkpoint-policy: keep-all
    checkpoint-slots: 128
    checkpoint-interval: 16384
    prefix-resume: nearest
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
EOF
  chmod 644 "$path"
}

start_srv() {
  local cfg="$1"
  cleanup
  docker run -d --name "$CNAME" --network host \
    --device /dev/kfd --device /dev/dri "${GPU_GROUPS[@]}" \
    --cpuset-cpus=0-95 \
    --security-opt seccomp=unconfined --ipc=host --ulimit memlock=-1:-1 --ulimit stack=67108864 \
    -v "$MODELS:/models:ro" -v "$cfg:/cfg.yaml:ro" -v "$OUT_DIR:/out" \
    "$IMG" --config /cfg.yaml >/dev/null
  wait_ready
}

echo "=== [13C.0] Targeted post-reset r4d_selftest on $IMG (temp=$(max_temp_c)C at $(date -Is)) ==="
wait_cool 80; abort_if_hot
set +e
timeout -k 10 180 docker run --rm --name "${CNAME}-selftest" \
  --device /dev/kfd --device /dev/dri "${GPU_GROUPS[@]}" \
  --security-opt seccomp=unconfined --ipc=host --ulimit memlock=-1:-1 \
  --entrypoint /opt/radiance/bin/r4d_selftest "$IMG" \
  --case moe_mxfp4_relu2_fp8,ar_wres_write_read_had_quant_i8g,ar_wres_write_read_had_quant_i8g_host,gemm_i8a8_nt_m16 \
  /opt/radiance/share/radiance/kernels/libr4d.so \
  2>&1 | tee "$OUT_DIR/13c_r4d_selftest_targeted.txt"
ST_RC=${PIPESTATUS[0]}
set -e
docker rm -f "${CNAME}-selftest" >/dev/null 2>&1 || true
if (( ST_RC != 0 )) || grep -qE "^[[:space:]]+FAIL " "$OUT_DIR/13c_r4d_selftest_targeted.txt"; then
  echo "ABORT: targeted r4d_selftest failed (rc=$ST_RC)!" >&2
  exit 1
fi

echo "=== [13C.1-13C.5] Release Suite on $IMG (temp=$(max_temp_c)C at $(date -Is)) ==="
wait_cool 55; abort_if_hot
CFG="$OUT_DIR/radiance-v2.4.0-winner.yaml"
write_cfg "$CFG" false high
start_srv "$CFG"

echo "--- [13C.1] bench_nemochonk.py ---"
python3 "$REPO/scripts/bench_nemochonk.py" --base "$BASE" --model "$MODEL_ID" --out "$OUT_DIR/bench_v2_4.json"

wait_cool 80; abort_if_hot
echo "--- [13C.2] bench_nemochonk_agentic.py ---"
python3 "$REPO/scripts/bench_nemochonk_agentic.py" --base "$BASE" --model "$MODEL_ID" --out "$OUT_DIR/agentic_v2_4.json"

wait_cool 80; abort_if_hot
echo "--- [13C.3] verify_nemochonk_quality.py (high effort) ---"
set +e
python3 "$REPO/scripts/verify_nemochonk_quality.py" --base "$BASE" --model "$MODEL_ID" --reasoning-effort high --out "$OUT_DIR/quality_v2_4.json"
QRC=$?
set -e
echo "$QRC" > "$OUT_DIR/quality_rc.txt"
echo "[13C.3] quality high rc=$QRC"

wait_cool 80; abort_if_hot
echo "--- [13C.4] low-effort cyber probe ---"
python3 - "$BASE" "$MODEL_ID" "$OUT_DIR/quality_v2_4_low_cyber.json" <<'PY'
import json, sys
base, model, outp = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path.insert(0, "/mnt/fast-storage/nemochonk-radiance/scripts")
import verify_nemochonk_quality as vq
res = vq.run_cyber_suite(base, model, "low", 0.2)
json.dump(res, open(outp, "w"), indent=2)
print(f"[13C.4] low cyber passed={res['passed']}/{res['total']}", flush=True)
PY

wait_cool 80; abort_if_hot
echo "--- [13C.5] verify_hermes_stress.py ---"
set +e
python3 "$REPO/scripts/verify_hermes_stress.py" --base "$BASE" --model "$MODEL_ID" --out "$OUT_DIR/stress_v2_4.json"
SRC=$?
set -e
echo "$SRC" > "$OUT_DIR/stress_rc.txt"
echo "[13C.5] stress rc=$SRC"

docker stop -t 30 "$CNAME" >/dev/null 2>&1 || true
docker logs "$CNAME" > "$OUT_DIR/v2_4_winner_log.txt" 2>&1 || true
cleanup

echo "=== [13C.6] Pure-phase profile-ops (warm decode + 3.2K prefill + 6.0K prefill) ==="
PCFG="$OUT_DIR/v2_4_prof.yaml"
write_cfg "$PCFG" true low

wait_cool 80; abort_if_hot
start_srv "$PCFG"
python3 "$REPO/scripts/bench_nemochonk.py" --base "$BASE" --model "$MODEL_ID" --cells warm --out "$OUT_DIR/v2_4_prof_warm.json"
docker stop -t 30 "$CNAME" >/dev/null 2>&1 || true
docker logs "$CNAME" > "$OUT_DIR/profile_ops_v2_4_decode.txt" 2>&1 || true
cleanup

wait_cool 80; abort_if_hot
start_srv "$PCFG"
python3 - "$BASE" "$MODEL_ID" <<'PY'
import json, time, urllib.request, sys
base, model = sys.argv[1], sys.argv[2]
unit = "alpha beta gamma delta epsilon zeta eta theta "
prompt = f"PROF-3K2-{time.time_ns()} " + (unit * 396) + " OK."
body = json.dumps({"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": 1, "temperature": 0.0}).encode()
req = urllib.request.Request(f"{base}/v1/chat/completions", data=body, headers={"Content-Type": "application/json"})
with urllib.request.urlopen(req, timeout=240) as r:
    d = json.loads(r.read().decode())
print("[13C.6] 3.2K prefill profile:", d.get("usage"))
PY
docker stop -t 30 "$CNAME" >/dev/null 2>&1 || true
docker logs "$CNAME" > "$OUT_DIR/profile_ops_v2_4_prefill3k2.txt" 2>&1 || true
cleanup

wait_cool 80; abort_if_hot
start_srv "$PCFG"
python3 - "$BASE" "$MODEL_ID" <<'PY'
import json, time, urllib.request, sys
base, model = sys.argv[1], sys.argv[2]
unit = "alpha beta gamma delta epsilon zeta eta theta "
prompt = f"PROF-6K0-{time.time_ns()} " + (unit * 745) + " OK."
body = json.dumps({"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": 1, "temperature": 0.0}).encode()
req = urllib.request.Request(f"{base}/v1/chat/completions", data=body, headers={"Content-Type": "application/json"})
with urllib.request.urlopen(req, timeout=240) as r:
    d = json.loads(r.read().decode())
print("[13C.6] 6.0K prefill profile:", d.get("usage"))
PY
docker stop -t 30 "$CNAME" >/dev/null 2>&1 || true
docker logs "$CNAME" > "$OUT_DIR/profile_ops_v2_4_prefill6k0.txt" 2>&1 || true
cleanup

{
  echo "=== PURE DECODE PROFILE-OPS ==="
  grep -A 40 -i "profile-ops\|op profile\|Top ops\|total.*ms" "$OUT_DIR/profile_ops_v2_4_decode.txt" | tail -n 80 || true
  echo "=== PURE 3.2K PREFILL PROFILE-OPS ==="
  grep -A 40 -i "profile-ops\|op profile\|Top ops\|total.*ms" "$OUT_DIR/profile_ops_v2_4_prefill3k2.txt" | tail -n 80 || true
  echo "=== PURE 6.0K PREFILL PROFILE-OPS ==="
  grep -A 40 -i "profile-ops\|op profile\|Top ops\|total.*ms" "$OUT_DIR/profile_ops_v2_4_prefill6k0.txt" | tail -n 80 || true
} > "$OUT_DIR/profile_ops_v2_4.txt"

echo "=== [13C COMPLETE] quality_rc=$QRC stress_rc=$SRC max_temp_now=$(max_temp_c)C at $(date -Is) ==="
