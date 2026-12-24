#!/usr/bin/env bash
set -euo pipefail

# Pass 4 (v1.1.0) GPU Window #5 — ALWAYS invoke via scripts/idle_gpu_window.sh.
# Phases:
#   5A: Dual-rank live RADIANCE_CPU_TAIL_CHECK=1 (verifies i16_vpmaddwd rel_l2 < 5e-4, 0 timeouts)
#   5B: A/B matrix (8K shexp0/1, 16K pass2048 s512/s2049, optional 24K/32K) + 1K/2.5K/33K probes + GPU W/mem_busy
#   5C: Full release bench + agentic + quality + Hermes 3x stress + balanced --profile-ops

REPO="/mnt/fast-storage/nemochonk-radiance"
MODELS="/mnt/fast-storage/NemoChonk-Flash-422B-Derisked-rad"
OUT_DIR="$REPO/docs/pass4"
IMG="${PASS4_IMG:-nemochonk-flash-422b-r9700-radiance:v1.1.0}"
CNAME="nemochonk-bench-p4"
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
    echo "[p4] cooling: max_temp=${t}C > ${target}C; sleeping 5s"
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
      echo "[p4] server ready after ${elapsed}s"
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
  local path="$1" seqs="$2" qres="$3" batch="$4" span="$5" smin="$6"
  cat > "$path" <<EOF
server:
  host: 0.0.0.0
  port: ${PORT}
  max-body-mib: 512
cards: [0, 1]
memory:
  gpu-headroom-mib: 128
  queue-reserve: ${qres}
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
    max-num-seqs: ${seqs}
    max-num-batched-tokens: ${batch}
    prefill-span: ${span}
    prefill-span-min: ${smin}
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

run_cfg() {
  local name="$1" cfg="$2" extra_env="$3"
  cleanup
  wait_cool 85
  abort_if_hot
  echo "=== START ${name} (temp=$(max_temp_c)C, env='${extra_env}') ==="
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
    $extra_env \
    "$IMG" --config /cfg.yaml >/dev/null
  wait_ready
}

# Measure ~1K delta (512..1024 ring), ~2.5K delta (1025..4096 ring), and ~33K cold prefill + GPU W/mem_busy
probe_prefill() {
  local name="$1"
  python3 - "$BASE" "$MODEL_ID" "$OUT_DIR/${name}_prefill.json" <<'PY'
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
    "p_1k": run_probe(f"P4D1K-{time.time_ns()}", 110, 64),
    "p_2k5": run_probe(f"P4D2K5-{time.time_ns()}", 300, 64),
    "p_33k": run_probe(f"P4D33K-{time.time_ns()}", 3800, 64),
}
json.dump(res, open(outp, "w"), indent=2)
print(json.dumps(res, indent=2))
PY
}

echo "=== Phase 5A: Dual-Rank live RADIANCE_CPU_TAIL_CHECK=1 ==="
CFG_CHK="$OUT_DIR/cfg_check.yaml"
write_cfg "$CFG_CHK" 2 1 8192 4 4096
run_cfg "p4_ct_check" "$CFG_CHK" "-e RADIANCE_CPU_TAIL_CHECK=1 -e RADIANCE_ML5_MOE_PASS_ROWS=2048 -e RADIANCE_PREFILL_STAGE_MIN_ROWS=512 -e RADIANCE_ML5_SHEXP_OVERLAP=1"
python3 "$REPO/scripts/bench_nemochonk.py" --base "$BASE" --model "$MODEL_ID" --cells warm --out "$OUT_DIR/p4_ct_check.json"
# Ensure >20s elapsed so both ranks emit periodic cpu tail check logs
sleep 5
python3 "$REPO/scripts/bench_nemochonk.py" --base "$BASE" --model "$MODEL_ID" --cells warm --out "$OUT_DIR/p4_ct_check2.json"
docker stop -t 15 "$CNAME" >/dev/null 2>&1 || true
docker logs "$CNAME" 2>&1 | grep -i -E "cpu tail|VRAM budget|settled|timeout|error|warn|scratch" | tee "$OUT_DIR/p4_ct_check_log.txt"
python3 - "$OUT_DIR/p4_ct_check_log.txt" <<'PY'
import re, sys
txt = open(sys.argv[1], errors="replace").read()
if re.search(r"RAD_E_SCRATCH|scratch region|overrun", txt, re.I):
    print("ABORT: lane-1 scratch refusal detected", file=sys.stderr)
    sys.exit(2)
checks = re.findall(r"rank (\d+): cpu tail check: (\d+) rows against the card, rel l2 ([0-9.eE+-]+)", txt)
checks += re.findall(r"rank (\d+): cpu tail: .*?check rows (\d+) rel l2 ([0-9.eE+-]+)", txt)
timeouts = re.findall(r"merge timeouts (\d+)", txt)
print(f"[p4] check lines: {checks}")
print(f"[p4] timeouts: {timeouts}")
if any(int(t) > 0 for t in timeouts):
    print("ABORT: CPU-TAIL merge timeout detected!", file=sys.stderr)
    sys.exit(3)
ranks_ok = set()
for r, rows, rel in checks:
    val = float(rel)
    if val >= 5e-4:
        print(f"ABORT: rank {r} rel_l2={val:.3e} >= 5e-4", file=sys.stderr)
        sys.exit(4)
    if int(rows) > 0:
        ranks_ok.add(r)
if ranks_ok != {"0", "1"}:
    print(f"ABORT: expected CPU_TAIL_CHECK on ranks 0 and 1, got {sorted(ranks_ok)}", file=sys.stderr)
    sys.exit(5)
print("[p4] Phase 5A CPU_TAIL_CHECK PASSED on both ranks (rel_l2 < 5e-4, 0 timeouts)")
PY
cleanup

echo "=== Phase 5B: Pass 4 A/B Matrix ==="
CONFIGS=(
  "p4_8k_shexp0|2|1|8192|4|4096|-e RADIANCE_ML5_SHEXP_OVERLAP=0 -e RADIANCE_PREFILL_STAGE_MIN_ROWS=512 -e RADIANCE_ML5_MOE_PASS_ROWS=2048"
  "p4_8k_shexp1|2|1|8192|4|4096|-e RADIANCE_ML5_SHEXP_OVERLAP=1 -e RADIANCE_PREFILL_STAGE_MIN_ROWS=512 -e RADIANCE_ML5_MOE_PASS_ROWS=2048"
  "p4_16k_pass2048_s512|2|1|16384|4|4096|-e RADIANCE_ML5_SHEXP_OVERLAP=1 -e RADIANCE_PREFILL_STAGE_MIN_ROWS=512 -e RADIANCE_ML5_MOE_PASS_ROWS=2048"
  "p4_16k_pass2048_s2049|2|1|16384|4|4096|-e RADIANCE_ML5_SHEXP_OVERLAP=1 -e RADIANCE_PREFILL_STAGE_MIN_ROWS=2049 -e RADIANCE_ML5_MOE_PASS_ROWS=2048"
  "p4_24k_pass2048_s512|2|1|24576|4|4096|-e RADIANCE_ML5_SHEXP_OVERLAP=1 -e RADIANCE_PREFILL_STAGE_MIN_ROWS=512 -e RADIANCE_ML5_MOE_PASS_ROWS=2048"
  "p4_32k_pass2048_s512|2|1|32768|4|4096|-e RADIANCE_ML5_SHEXP_OVERLAP=1 -e RADIANCE_PREFILL_STAGE_MIN_ROWS=512 -e RADIANCE_ML5_MOE_PASS_ROWS=2048"
)

BEST_NAME=""
BEST_SCORE=""
BEST_ENV=""
BEST_CFG=""
FALLBACK_NAME=""
FALLBACK_SCORE=""
FALLBACK_ENV=""
FALLBACK_CFG=""

for entry in "${CONFIGS[@]}"; do
  IFS='|' read -r name seqs qres batch span smin extra_env <<< "$entry"
  cfg="$OUT_DIR/${name}.yaml"
  write_cfg "$cfg" "$seqs" "$qres" "$batch" "$span" "$smin"
  if ! run_cfg "$name" "$cfg" "$extra_env"; then
    echo "WARN: $name failed startup; saving error log"
    docker logs "$CNAME" > "$OUT_DIR/${name}.err.log" 2>&1 || true
    cleanup
    continue
  fi
  docker logs "$CNAME" 2>&1 | grep -i -E "VRAM budget|static |elastic |experts |kv cache|prefill staging|arena:|cpu tail|settled|draft|warn|error" > "$OUT_DIR/${name}.startup.txt" || true
  python3 "$REPO/scripts/bench_nemochonk.py" --base "$BASE" --model "$MODEL_ID" --cells warm --out "$OUT_DIR/${name}.json"
  probe_prefill "$name"
  docker stop -t 15 "$CNAME" >/dev/null 2>&1 || true
  docker logs "$CNAME" 2>&1 | grep -i "cpu tail:" | tail -n 6 >> "$OUT_DIR/${name}.startup.txt" || true
  cleanup

  # Balanced score: estimated Hermes turn seconds (lower is better):
  #   p_1k.ttft_s + p_2k5.ttft_s + (p_33k.ttft_s / 3.0) + (512.0 / max(1.0, dec))
  # Reject candidates with warm_decode < 44.0 tok/s unless none reach >= 44.0.
  summary="$(python3 - "$OUT_DIR/${name}.json" "$OUT_DIR/${name}_prefill.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
p = json.load(open(sys.argv[2]))
dec = d["warm_decode"]["median_decode_tok_s"]
t1 = p["p_1k"]["ttft_s"]
t25 = p["p_2k5"]["ttft_s"]
t33 = p["p_33k"]["ttft_s"]
est = t1 + t25 + (t33 / 3.0) + (512.0 / max(1.0, dec))
print(f"{dec:.2f}|{est:.2f}")
PY
)"
  dec="$(echo "$summary" | cut -d'|' -f1)"
  est="$(echo "$summary" | cut -d'|' -f2)"
  echo "[p4] ${name}: warm_dec=${dec} tok/s, est_turn=${est}s"
  if [[ -z "$FALLBACK_NAME" ]] || [[ "$(python3 -c "print(1 if float('$est') < float('$FALLBACK_SCORE') else 0)")" == "1" ]]; then
    FALLBACK_NAME="$name"; FALLBACK_SCORE="$est"; FALLBACK_ENV="$extra_env"; FALLBACK_CFG="$cfg"
  fi
  if [[ "$(python3 -c "print(1 if float('$dec') >= 44.0 else 0)")" == "1" ]]; then
    if [[ -z "$BEST_NAME" ]] || [[ "$(python3 -c "print(1 if float('$est') < float('$BEST_SCORE') else 0)")" == "1" ]]; then
      BEST_NAME="$name"; BEST_SCORE="$est"; BEST_ENV="$extra_env"; BEST_CFG="$cfg"
    fi
  fi
done

if [[ -z "$BEST_NAME" ]]; then
  echo "WARN: no candidate achieved warm_decode >= 44.0 tok/s; using fastest fallback"
  BEST_NAME="$FALLBACK_NAME"; BEST_SCORE="$FALLBACK_SCORE"; BEST_ENV="$FALLBACK_ENV"; BEST_CFG="$FALLBACK_CFG"
fi

echo "=== WINNER: ${BEST_NAME} (est_turn=${BEST_SCORE}s) ==="
echo "${BEST_NAME}|${BEST_SCORE}|${BEST_ENV}" > "$OUT_DIR/winner.txt"
cp "$BEST_CFG" "$OUT_DIR/radiance-v1.1.0-winner.yaml"

echo "=== Phase 5C: Full Release Suite on ${BEST_NAME} ==="
run_cfg "p4_winner" "$OUT_DIR/radiance-v1.1.0-winner.yaml" "$BEST_ENV"
python3 "$REPO/scripts/bench_nemochonk.py" --base "$BASE" --model "$MODEL_ID" --out "$OUT_DIR/bench_v1.1.0.json"
python3 "$REPO/scripts/bench_nemochonk_agentic.py" --base "$BASE" --model "$MODEL_ID" --out "$OUT_DIR/agentic_v1.1.0.json"
python3 "$REPO/scripts/verify_nemochonk_quality.py" --base "$BASE" --model "$MODEL_ID" --out "$OUT_DIR/quality_v1.1.0.json" || echo "WARN: quality_v1.1.0 exited non-zero"
python3 "$REPO/scripts/verify_hermes_stress.py" --base "$BASE" --model "$MODEL_ID" --out "$OUT_DIR/hermes_stress_v1.1.0.json" || echo "WARN: hermes_stress_v1.1.0 exited non-zero"
docker stop -t 15 "$CNAME" >/dev/null 2>&1 || true
docker logs "$CNAME" 2>&1 | grep -i -E "VRAM budget|experts |kv cache|prefill staging|arena:|cpu tail|mover|timeout|warn|error|req " > "$OUT_DIR/p4_winner_log.txt" || true
cleanup

echo "=== Phase 5C: Balanced --profile-ops on Winner ==="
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
  $BEST_ENV \
  "$IMG" --config /cfg.yaml >/dev/null
wait_ready
python3 "$REPO/scripts/bench_nemochonk.py" --base "$BASE" --model "$MODEL_ID" --cells warm --out "$OUT_DIR/p4_prof_warm.json"
docker stop -t 15 "$CNAME" >/dev/null 2>&1 || true
docker logs "$CNAME" > "$OUT_DIR/profile_ops_v1.1.0.txt" 2>&1 || true
cleanup
echo "=== PASS 4 GPU WINDOW #5 COMPLETE ==="
