#!/usr/bin/env bash
set -euo pipefail

# Window #10C: Full v2.1.0 benchmark + quality + stress + profile-ops suite on p2_share1.
REPO="/mnt/fast-storage/nemochonk-radiance"
MODELS="/mnt/fast-storage/NemoChonk-Flash-422B-Derisked-rad"
OUT_DIR="$REPO/docs/v2_1_p2"
IMG="nemochonk-radiance:v210-p2"
CNAME="nemochonk-bench-v21full"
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
  local target="${1:-80}"
  for _ in $(seq 1 48); do
    local t
    t="$(max_temp_c)"
    if (( t <= target )); then return 0; fi
    echo "[v21full] cooling: max_temp=${t}C > ${target}C; sleeping 5s"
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
      echo "[v21full] server ready after ${elapsed}s"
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
  local path="$1" profile_ops="${2:-false}"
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
EOF
  chmod 644 "$path"
}

WIN_ENV=(
  -e RADIANCE_ML5_SHEXP_OVERLAP=1
  -e RADIANCE_PREFILL_STAGE_MIN_ROWS=4097
  -e RADIANCE_ML5_MOE_PASS_ROWS=4096
  -e RADIANCE_STAGER_MAX_FRAC=85
  -e RADIANCE_MOE_SHORT_K_WIDE_N=1024
  -e RADIANCE_MOE_RUN_K3584=1
  -e RADIANCE_CPUTAIL_WROWS4_MAX_NG=128
  -e RADIANCE_DRAFT_RESIDENCY_MULT=3.0
  -e RADIANCE_ML5_DENSE_PASS_ROWS=4096
  -e RADIANCE_ML5_SHEXP_PASS_ROWS=4096
  -e RADIANCE_ARENA_HOLD_MS=50
  -e RADIANCE_MOE_RUN_K3584_MAX_T=32
  -e RADIANCE_GDP_CHUNK_SCRATCH_MAX_M=4096
  -e RADIANCE_CPU_TAIL_GPU_SHARE=1
  -e RADIANCE_CPU_TAIL_GPU_MIN_HOST=5
  -e RADIANCE_CPUTAIL_DN_CHUNK=32
  -e RADIANCE_THINK_SOFT_CLOSE_FRAC=0.70
  -e RADIANCE_THINK_FREEZE_BREAKER=1
  -e RADIANCE_DRY_GEN_ONLY=1
  -e RADIANCE_DRY_RESET_ON_THINK_CLOSE=1
  -e RADIANCE_DRY_SKIP_CONSTRAINED=1
  -e RADIANCE_DRY_SKIP_THINK=1
  -e RADIANCE_RECOVER_UNCLOSED_THINK_JSON=1
)

echo "=== [10C.1] Full bench_nemochonk + agentic + quality + stress (temp=$(max_temp_c)C) ==="
wait_cool 80
abort_if_hot
cleanup
CFG="$OUT_DIR/radiance-v2.1.0-winner.yaml"
write_cfg "$CFG" false
docker run -d --name "$CNAME" --network host \
  --device /dev/kfd --device /dev/dri "${GPU_GROUPS[@]}" \
  --security-opt seccomp=unconfined --ipc=host --ulimit memlock=-1:-1 --ulimit stack=67108864 \
  -v "$MODELS:/models:ro" -v "$CFG:/cfg.yaml:ro" -v "$OUT_DIR:/out" \
  "${WIN_ENV[@]}" "$IMG" --config /cfg.yaml >/dev/null
wait_ready

echo "--- [10C.1a] bench_nemochonk.py (all cells) ---"
python3 "$REPO/scripts/bench_nemochonk.py" --base "$BASE" --model "$MODEL_ID" --out "$OUT_DIR/bench_v2_1.json"

wait_cool 80; abort_if_hot
echo "--- [10C.1b] bench_nemochonk_agentic.py (8-turn) ---"
python3 "$REPO/scripts/bench_nemochonk_agentic.py" --base "$BASE" --model "$MODEL_ID" --out "$OUT_DIR/agentic_v2_1.json"

wait_cool 80; abort_if_hot
echo "--- [10C.1c] verify_nemochonk_quality.py ---"
set +e
python3 "$REPO/scripts/verify_nemochonk_quality.py" --base "$BASE" --model "$MODEL_ID" --out "$OUT_DIR/quality_v2_1.json"
QRC=$?
set -e
echo "$QRC" > "$OUT_DIR/quality_rc.txt"
echo "[10C.1c] quality rc=$QRC"

wait_cool 80; abort_if_hot
echo "--- [10C.1d] verify_hermes_stress.py ---"
set +e
python3 "$REPO/scripts/verify_hermes_stress.py" --base "$BASE" --model "$MODEL_ID" --out "$OUT_DIR/hermes_stress_v2_1.json"
SRC=$?
set -e
echo "$SRC" > "$OUT_DIR/stress_rc.txt"
echo "[10C.1d] stress rc=$SRC"

docker stop -t 15 "$CNAME" >/dev/null 2>&1 || true
docker logs "$CNAME" > "$OUT_DIR/v2_1_winner_log.txt" 2>&1 || true
cleanup

echo "=== [10C.2] profile-ops capture on p2_share1 (temp=$(max_temp_c)C) ==="
wait_cool 80; abort_if_hot
PCFG="$OUT_DIR/v2_1_prof.yaml"
write_cfg "$PCFG" true
docker run -d --name "$CNAME" --network host \
  --device /dev/kfd --device /dev/dri "${GPU_GROUPS[@]}" \
  --security-opt seccomp=unconfined --ipc=host --ulimit memlock=-1:-1 --ulimit stack=67108864 \
  -v "$MODELS:/models:ro" -v "$PCFG:/cfg.yaml:ro" -v "$OUT_DIR:/out" \
  "${WIN_ENV[@]}" "$IMG" --config /cfg.yaml >/dev/null
wait_ready
python3 "$REPO/scripts/bench_nemochonk.py" --base "$BASE" --model "$MODEL_ID" --cells warm --out "$OUT_DIR/v2_1_prof_warm.json"
docker stop -t 15 "$CNAME" >/dev/null 2>&1 || true
docker logs "$CNAME" > "$OUT_DIR/profile_ops_v2_1_p2.txt" 2>&1 || true
cleanup

echo "=== [10C COMPLETE] quality_rc=$QRC stress_rc=$SRC max_temp_now=$(max_temp_c)C ==="
