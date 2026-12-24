#!/usr/bin/env bash
set -euo pipefail

# Pass 4 (v1.1.0) GPU Window #6 — Focused validation on p4_16k_pass2048_s4097.
# ALWAYS invoke via scripts/idle_gpu_window.sh.

REPO="/mnt/fast-storage/nemochonk-radiance"
MODELS="/mnt/fast-storage/NemoChonk-Flash-422B-Derisked-rad"
OUT_DIR="$REPO/docs/pass4"
IMG="${PASS4_IMG:-nemochonk-flash-422b-r9700-radiance:v1.1.0}"
CNAME="nemochonk-bench-p4w6"
PORT=8000
BASE="http://127.0.0.1:${PORT}"
MODEL_ID="nemochonk-flash-422b-derisked"
NAME="p4_16k_pass2048_s4097"
EXTRA_ENV="-e RADIANCE_ML5_SHEXP_OVERLAP=1 -e RADIANCE_PREFILL_STAGE_MIN_ROWS=4097 -e RADIANCE_ML5_MOE_PASS_ROWS=2048"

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
    echo "[p4w6] cooling: max_temp=${t}C > ${target}C; sleeping 5s"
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
      echo "[p4w6] server ready after ${elapsed}s"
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
EOF
  chmod 644 "$path"
}

probe_prefill() {
  python3 - "$BASE" "$MODEL_ID" "$OUT_DIR/${NAME}_prefill.json" <<'PY'
import glob, json, sys, threading, time, urllib.request

base, model, outp = sys.argv[1], sys.argv[2], sys.argv[3]
stop = threading.Event()
samples = []

def read1(p):
    try: return open(p).read().strip()
    except Exception: return ""

def sampler():
    cards = [(f"/sys/class/drm/{c}/device", sorted(glob.glob(f"/sys/class/drm/{c}/device/hwmon/hwmon*"))[0])
             for c in ("card1", "card2")]
    while not stop.is_set():
        row = []
        for dev, hwm in cards:
            try:
                pw = int(read1(f"{hwm}/power1_average")) / 1e6
                gb = int(read1(f"{dev}/gpu_busy_percent") or 0)
                mb = int(read1(f"{dev}/mem_busy_percent") or 0)
                row.append((pw, gb, mb))
            except Exception:
                pass
        if row: samples.append(row)
        time.sleep(0.5)

def run_probe(tag, repeats, max_tok):
    samples.clear()
    stop.clear()
    th = threading.Thread(target=sampler, daemon=True)
    th.start()
    prompt = (f"NONCE-{tag} " + ("alpha beta gamma delta epsilon zeta eta theta " * repeats)
              + " Summarize in one short sentence.")
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tok,
        "temperature": 0.2,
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
    avg_mb = [round(sum(s[i][2] for s in samples)/max(1,len(samples)), 1) for i in range(2)] if samples else []
    return {
        "prompt_tokens": pt,
        "completion_tokens": ct,
        "ttft_s": round(ttft or 0, 3),
        "prefill_tok_s": round(pt / max(0.001, ttft or 1), 1),
        "decode_tok_s": round(ct / gen, 2),
        "avg_gpu_w": avg_w,
        "avg_mem_busy_pct": avg_mb,
        "n_samples": len(samples),
    }

res = {
    "p_1k": run_probe(f"P4W6D1K-{time.time_ns()}", 110, 64),
    "p_2k5": run_probe(f"P4W6D2K5-{time.time_ns()}", 300, 64),
    "p_33k": run_probe(f"P4W6D33K-{time.time_ns()}", 3800, 64),
}
json.dump(res, open(outp, "w"), indent=2)
print(json.dumps(res, indent=2))
PY
}

# Preserve Window #5 s2049 release outputs for comparison
for f in bench_v1.1.0.json agentic_v1.1.0.json quality_v1.1.0.json hermes_stress_v1.1.0.json p4_winner_log.txt p4_prof_warm.json profile_ops_v1.1.0.txt radiance-v1.1.0-winner.yaml winner.txt; do
  if [[ -f "$OUT_DIR/$f" && ! -f "$OUT_DIR/w5_s2049_${f}" ]]; then
    cp "$OUT_DIR/$f" "$OUT_DIR/w5_s2049_${f}"
  fi
done

CFG="$OUT_DIR/${NAME}.yaml"
write_cfg "$CFG"

echo "=== Window #6: Full Suite on ${NAME} (temp=$(max_temp_c)C) ==="
wait_cool 85
abort_if_hot
# shellcheck disable=SC2086
docker run -d --name "$CNAME" --network host \
  --device /dev/kfd --device /dev/dri \
  "${GPU_GROUPS[@]}" \
  --security-opt seccomp=unconfined \
  --ipc=host --ulimit memlock=-1:-1 --ulimit stack=67108864 \
  -v "$MODELS:/models:ro" \
  -v "$CFG:/cfg.yaml:ro" \
  -v "$OUT_DIR:/out" \
  -e RADIANCE_DRAFT_RESIDENCY_MULT=3.0 \
  $EXTRA_ENV \
  "$IMG" --config /cfg.yaml >/dev/null
wait_ready

docker logs "$CNAME" 2>&1 | grep -i -E "VRAM budget|static |elastic |experts |kv cache|prefill staging|arena:|cpu tail|settled|draft|lends |warn|error" > "$OUT_DIR/${NAME}.startup.txt" || true
probe_prefill
python3 "$REPO/scripts/bench_nemochonk.py" --base "$BASE" --model "$MODEL_ID" --out "$OUT_DIR/bench_v1.1.0.json"
python3 "$REPO/scripts/bench_nemochonk_agentic.py" --base "$BASE" --model "$MODEL_ID" --out "$OUT_DIR/agentic_v1.1.0.json"
python3 "$REPO/scripts/verify_nemochonk_quality.py" --base "$BASE" --model "$MODEL_ID" --out "$OUT_DIR/quality_v1.1.0.json"
python3 "$REPO/scripts/verify_hermes_stress.py" --base "$BASE" --model "$MODEL_ID" --out "$OUT_DIR/hermes_stress_v1.1.0.json"
docker stop -t 15 "$CNAME" >/dev/null 2>&1 || true
docker logs "$CNAME" 2>&1 | grep -i -E "VRAM budget|experts |kv cache|prefill staging|arena:|cpu tail|lends |mover|timeout|warn|error|req " > "$OUT_DIR/p4_winner_log.txt" || true
docker logs "$CNAME" 2>&1 | grep -i "cpu tail:" | tail -n 6 >> "$OUT_DIR/${NAME}.startup.txt" || true
cleanup

echo "${NAME}|w6|${EXTRA_ENV}" > "$OUT_DIR/winner.txt"
cp "$CFG" "$OUT_DIR/radiance-v1.1.0-winner.yaml"

echo "=== Window #6: Balanced --profile-ops on ${NAME} ==="
wait_cool 85
PROF_CFG="$OUT_DIR/p4_winner_prof.yaml"
sed 's|^\(    model: .*\)|\1\n    profile-ops: true|' "$OUT_DIR/radiance-v1.1.0-winner.yaml" > "$PROF_CFG"
chmod 644 "$PROF_CFG"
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
  $EXTRA_ENV \
  "$IMG" --config /cfg.yaml >/dev/null
wait_ready
python3 "$REPO/scripts/bench_nemochonk.py" --base "$BASE" --model "$MODEL_ID" --cells warm --out "$OUT_DIR/p4_prof_warm.json"
docker stop -t 15 "$CNAME" >/dev/null 2>&1 || true
docker logs "$CNAME" > "$OUT_DIR/profile_ops_v1.1.0.txt" 2>&1 || true
cleanup
echo "=== PASS 4 GPU WINDOW #6 COMPLETE ==="
