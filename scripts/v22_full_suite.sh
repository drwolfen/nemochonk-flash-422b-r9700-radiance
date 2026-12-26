#!/usr/bin/env bash
set -euo pipefail

# Window #11C: Full v2.2.0 release benchmark + quality + stress + profile-ops suite on p2_lag0_suf.
#   11C.0: Shipped PM=16 CPU_TAIL_CHECK=1 parity gate on high-entropy T~1800 C++ code
#   11C.1: bench_nemochonk + bench_nemochonk_agentic + verify_nemochonk_quality + verify_hermes_stress
#   11C.2: profile-ops capture on warm_decode

REPO="/mnt/fast-storage/nemochonk-radiance"
MODELS="/mnt/fast-storage/NemoChonk-Flash-422B-Derisked-rad"
OUT_DIR="$REPO/docs/v2_2_p2"
IMG="nemochonk-radiance:v220-p2"
CNAME="nemochonk-bench-v22full"
PORT=8000
BASE="http://127.0.0.1:${PORT}"
MODEL_ID="nemochonk-flash-422b-derisked"

mkdir -p "$OUT_DIR"
chmod 1777 "$OUT_DIR"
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
    echo "[v22full] cooling: max_temp=${t}C > ${target}C; sleeping 5s"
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
      echo "[v22full] server ready after ${elapsed}s"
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

WIN_ENV=(
  -e GPU_MAX_HW_QUEUES=1
  -e RADIANCE_DUAL_NUMA_POOL=1
  -e RADIANCE_PLE_NUMA_THP=1
  -e RADIANCE_CPU_TAIL=1
  -e RADIANCE_CPU_TAIL_THREADS=23
  -e RADIANCE_CPU_TAIL_PF=2
  -e RADIANCE_CPU_TAIL_PREFILL_MAX=2048
  -e RADIANCE_CPU_TAIL_PREFILL_MAX_EXPERT_ROWS=16
  -e RADIANCE_HOST_WAIT_SPIN_US=150
  -e RADIANCE_KFD_PREFLIGHT=1
  -e RADIANCE_MOVER_DEFER_BUSY=1
  -e RADIANCE_MOVER_SKIP_STAGED=1
  -e RADIANCE_DRY_GEN_ONLY=1
  -e RADIANCE_DRY_RESET_ON_THINK_CLOSE=1
  -e RADIANCE_DRY_SKIP_CONSTRAINED=1
  -e RADIANCE_DRY_SKIP_THINK=1
  -e RADIANCE_THINK_FREEZE_BREAKER=1
  -e RADIANCE_THINK_SOFT_CLOSE_FRAC=0.70
  -e RADIANCE_RECOVER_UNCLOSED_THINK_JSON=1
  -e RADIANCE_SPEC_RECOVERY_V2=1
  -e RADIANCE_ADAPTIVE_COST_RESCALE=1
  -e RADIANCE_SPEC_QUAD_PRIOR=1
  -e RADIANCE_SUFFIX_GATE_V2=1
  -e RADIANCE_SAM_PROGRESSION=1
  -e RADIANCE_DRAFT_RESIDENCY_MULT=3.0
  -e RADIANCE_PREFILL_STAGE_MIN_ROWS=4097
  -e RADIANCE_ML5_MOE_PASS_ROWS=4096
  -e RADIANCE_ML5_DENSE_PASS_ROWS=4096
  -e RADIANCE_ML5_SHEXP_PASS_ROWS=4096
  -e RADIANCE_ML5_SHEXP_OVERLAP=1
  -e RADIANCE_ARENA_HOLD_MS=50
  -e RADIANCE_STAGER_MAX_FRAC=85
  -e RADIANCE_MOE_SHORT_K_WIDE_N=1024
  -e RADIANCE_MOE_RUN_K3584=1
  -e RADIANCE_MOE_RUN_K3584_MAX_T=32
  -e RADIANCE_GDP_CHUNK_SCRATCH_MAX_M=4096
  -e RADIANCE_CPUTAIL_WROWS4_MAX_NG=128
  -e RADIANCE_CPU_TAIL_GPU_SHARE=1
  -e RADIANCE_CPU_TAIL_GPU_MIN_HOST=5
  -e RADIANCE_CPUTAIL_DN_CHUNK=32
)

# ========================================================================= 11C.0
echo "=== [11C.0] Shipped PM=16 CPU_TAIL_CHECK=1 parity gate (temp=$(max_temp_c)C at $(date -Is)) ==="
wait_cool 80; abort_if_hot; cleanup
CFG="$OUT_DIR/radiance-v2.2.0-winner.yaml"
write_cfg "$CFG" false
docker run -d --name "$CNAME" --network host \
  --device /dev/kfd --device /dev/dri "${GPU_GROUPS[@]}" \
  --cpuset-cpus=0-95 \
  --security-opt seccomp=unconfined --ipc=host --ulimit memlock=-1:-1 --ulimit stack=67108864 \
  -v "$MODELS:/models:ro" -v "$CFG:/cfg.yaml:ro" -v "$OUT_DIR:/out" \
  "${WIN_ENV[@]}" -e RADIANCE_CPU_TAIL_CHECK=1 "$IMG" --config /cfg.yaml >/dev/null
wait_ready
python3 - "$BASE" "$MODEL_ID" "$REPO/core/engine.cpp" <<'PY'
import json, sys, time, urllib.request
base, model, src = sys.argv[1], sys.argv[2], sys.argv[3]
code = open(src, "r", encoding="utf-8", errors="replace").read()
slice_txt = code[10000:16600]
prompt = f"// UNIQUE-{time.time_ns()}\nSummarize the key functions in 2 short sentences:\n```cpp\n{slice_txt}\n```"
body = json.dumps({
    "model": model,
    "messages": [{"role": "user", "content": prompt}],
    "max_tokens": 96, "temperature": 0.2,
}).encode()
req = urllib.request.Request(f"{base}/v1/chat/completions", data=body, headers={"Content-Type": "application/json"})
with urllib.request.urlopen(req, timeout=240) as r:
    d = json.loads(r.read().decode())
print(f"[11C.0] usage={d['usage']}")
PY
docker stop -t 15 "$CNAME" >/dev/null 2>&1 || true
docker logs "$CNAME" 2>&1 | grep -i -E "prefill_max_exp_rows|min_p|already held|experts |cpu tail:|check rows|rel l2|timeout|warn|error" > "$OUT_DIR/11c_cputail_check_pm16.txt" || true
cat "$OUT_DIR/11c_cputail_check_pm16.txt"
python3 - "$OUT_DIR/11c_cputail_check_pm16.txt" <<'PY'
import re, sys
txt = open(sys.argv[1]).read()
if re.search(r"merge timeouts [1-9]", txt, re.I):
    print("ABORT: merge timeouts > 0", file=sys.stderr); sys.exit(3)
rels = [float(x) for x in re.findall(r"rel l2\s+([0-9.eE+-]+)", txt)]
if not rels:
    print("ABORT: no rel l2 found", file=sys.stderr); sys.exit(3)
if any(v >= 5e-4 for v in rels):
    print(f"ABORT: rel l2 >= 5e-4: {rels}", file=sys.stderr); sys.exit(3)
print(f"[11C.0] PASS: rel l2 = {rels}, merge timeouts = 0")
PY
cleanup

# ========================================================================= 11C.1
echo "=== [11C.1] Full bench_nemochonk + agentic + quality + stress (temp=$(max_temp_c)C at $(date -Is)) ==="
wait_cool 80; abort_if_hot; cleanup
docker run -d --name "$CNAME" --network host \
  --device /dev/kfd --device /dev/dri "${GPU_GROUPS[@]}" \
  --cpuset-cpus=0-95 \
  --security-opt seccomp=unconfined --ipc=host --ulimit memlock=-1:-1 --ulimit stack=67108864 \
  -v "$MODELS:/models:ro" -v "$CFG:/cfg.yaml:ro" -v "$OUT_DIR:/out" \
  "${WIN_ENV[@]}" "$IMG" --config /cfg.yaml >/dev/null
wait_ready

echo "--- [11C.1a] bench_nemochonk.py (all cells) ---"
python3 "$REPO/scripts/bench_nemochonk.py" --base "$BASE" --model "$MODEL_ID" --out "$OUT_DIR/bench_v2_2.json"

wait_cool 80; abort_if_hot
echo "--- [11C.1b] bench_nemochonk_agentic.py (8-turn) ---"
python3 "$REPO/scripts/bench_nemochonk_agentic.py" --base "$BASE" --model "$MODEL_ID" --out "$OUT_DIR/agentic_v2_2.json"

wait_cool 80; abort_if_hot
echo "--- [11C.1c] verify_nemochonk_quality.py ---"
set +e
python3 "$REPO/scripts/verify_nemochonk_quality.py" --base "$BASE" --model "$MODEL_ID" --out "$OUT_DIR/quality_v2_2.json"
QRC=$?
set -e
echo "$QRC" > "$OUT_DIR/quality_rc.txt"
echo "[11C.1c] quality rc=$QRC"

wait_cool 80; abort_if_hot
echo "--- [11C.1d] verify_hermes_stress.py ---"
set +e
python3 "$REPO/scripts/verify_hermes_stress.py" --base "$BASE" --model "$MODEL_ID" --out "$OUT_DIR/hermes_stress_v2_2.json"
SRC=$?
set -e
echo "$SRC" > "$OUT_DIR/stress_rc.txt"
echo "[11C.1d] stress rc=$SRC"

docker stop -t 15 "$CNAME" >/dev/null 2>&1 || true
docker logs "$CNAME" > "$OUT_DIR/v2_2_winner_log.txt" 2>&1 || true
cleanup

# ========================================================================= 11C.2
echo "=== [11C.2] profile-ops capture on p2_lag0_suf (temp=$(max_temp_c)C at $(date -Is)) ==="
wait_cool 80; abort_if_hot
PCFG="$OUT_DIR/v2_2_prof.yaml"
write_cfg "$PCFG" true
docker run -d --name "$CNAME" --network host \
  --device /dev/kfd --device /dev/dri "${GPU_GROUPS[@]}" \
  --cpuset-cpus=0-95 \
  --security-opt seccomp=unconfined --ipc=host --ulimit memlock=-1:-1 --ulimit stack=67108864 \
  -v "$MODELS:/models:ro" -v "$PCFG:/cfg.yaml:ro" -v "$OUT_DIR:/out" \
  "${WIN_ENV[@]}" "$IMG" --config /cfg.yaml >/dev/null
wait_ready
python3 "$REPO/scripts/bench_nemochonk.py" --base "$BASE" --model "$MODEL_ID" --cells warm --out "$OUT_DIR/v2_2_prof_warm.json"
docker stop -t 15 "$CNAME" >/dev/null 2>&1 || true
docker logs "$CNAME" > "$OUT_DIR/profile_ops_v2_2.txt" 2>&1 || true
cleanup

echo "=== [11C COMPLETE] quality_rc=$QRC stress_rc=$SRC max_temp_now=$(max_temp_c)C at $(date -Is) ==="
