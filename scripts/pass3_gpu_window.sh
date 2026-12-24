#!/usr/bin/env bash
set -euo pipefail

# Pass 3 GPU Window #4 harness (run ONLY via scripts/idle_gpu_window.sh).
# Phases:
#   4A: r4d_selftest (gated_quant + gemm_nt_f32_bf16_m16)
#   4B: live Dual-Rank RADIANCE_CPU_TAIL_CHECK=1
#   4C: isolated Pass 3 YAML A/B (warm_decode + 19.6K cold prefill/decode)
#   4D: full release bench + agentic + quality + Hermes 3x stress + balanced --profile-ops

REPO="/mnt/fast-storage/nemochonk-radiance"
MODELS="/mnt/fast-storage/NemoChonk-Flash-422B-Derisked-rad"
OUT_DIR="$REPO/docs/pass3"
IMG="${IMG:-nemochonk-flash-422b-r9700-radiance:v1.0.0}"
BUILD_IMG="${BUILD_IMG:-nemochonk-build:p3}"
CNAME="nemochonk-p3-test"
BASE="http://127.0.0.1:8000"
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
  local mx=0 t
  for f in /sys/class/drm/card*/device/hwmon/hwmon*/temp2_input /sys/class/drm/card*/device/hwmon/hwmon*/temp1_input; do
    [[ -r "$f" ]] || continue
    t=$(cat "$f" 2>/dev/null || echo 0)
    t=$((t / 1000))
    (( t > mx )) && mx=$t
  done
  echo "$mx"
}

wait_cool() {
  local limit="${1:-85}" i=0 cur
  while (( i < 30 )); do
    cur=$(max_temp_c)
    if (( cur < limit )); then return 0; fi
    if (( cur >= 108 )); then
      echo "ABORT: thermal limit reached (${cur}C >= 108C)" >&2
      return 1
    fi
    sleep 2
    i=$((i + 1))
  done
  echo "WARN: cooling wait timed out at $(max_temp_c)C"
}

wait_ready() {
  local max_s=420 elapsed=0
  while (( elapsed < max_s )); do
    if curl -sf --max-time 3 "$BASE/v1/models" 2>/dev/null | grep -q "$MODEL_ID"; then
      echo "[p3] server ready after ${elapsed}s"
      return 0
    fi
    if ! docker ps -q --filter "name=^${CNAME}$" | grep -q .; then
      echo "ERROR: container exited early:" >&2
      docker logs --tail 80 "$CNAME" >&2 || true
      return 1
    fi
    sleep 3
    elapsed=$((elapsed + 3))
  done
  echo "ERROR: server health timeout after ${max_s}s" >&2
  docker logs --tail 80 "$CNAME" >&2 || true
  return 1
}

write_cfg() {
  local path="$1" seqs="$2" qres="$3" btok="$4" pspan="$5" pmin="$6" dplace="$7" dsfx="$8" xprof="$9"
  cat > "$path" <<YAML
server:
  host: 0.0.0.0
  port: 8000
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
    max-num-batched-tokens: ${btok}
    prefill-span: ${pspan}
    prefill-span-min: ${pmin}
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
    draft-expert-placement: ${dplace}
    draft-suffix: "${dsfx}"
YAML
  if [[ "$xprof" == "1" ]]; then
    echo "    expert-profile: /models/nemochonk-expert-profile.json" >> "$path"
  fi
  cat >> "$path" <<YAML
    plugin-options:
      mistrallarge5:
        expert-split: width
        draft-vocab: /models/nemochonk-draft-vocab.txt
        draft-vocab-rows: 49152
        shortcut-overlap: "auto"
YAML
  chmod 644 "$path"
}

run_cfg() {
  local name="$1" cfg="$2" shift_args="${3:-}"
  cleanup
  wait_cool 85
  echo "=== START $name (temp=$(max_temp_c)C) ==="
  # shellcheck disable=SC2086
  docker run -d --name "$CNAME" --network host \
    --device /dev/kfd --device /dev/dri \
    "${GPU_GROUPS[@]}" \
    --security-opt seccomp=unconfined \
    --ipc=host --ulimit memlock=-1:-1 --ulimit stack=67108864 \
    -v "$MODELS:/models:ro" \
    -v "$cfg:/cfg.yaml:ro" \
    -v "$OUT_DIR:/out" \
    $shift_args \
    "$IMG" --config /cfg.yaml >/dev/null
  wait_ready
}

echo "=== Phase 4A: r4d_selftest (already verified in r4d_selftest_p3.txt if present) ==="
if [[ -s "$OUT_DIR/r4d_selftest_p3.txt" ]] && grep -q "gated_had_quant_i8g is byte-identical" "$OUT_DIR/r4d_selftest_p3.txt"; then
  echo "[p3] r4d_selftest_p3.txt already green; skipping"
else
  docker run --rm --device /dev/kfd --device /dev/dri "${GPU_GROUPS[@]}" --security-opt seccomp=unconfined \
    "$BUILD_IMG" sh -c \
    "set -e; SO=/stage/opt/radiance/share/radiance/kernels/libr4d.so; ST=/stage/opt/radiance/bin/r4d_selftest; \$ST \$SO --case gemm_nt_f32_bf16_m16 && \$ST \$SO --case gated_quant_fp8 && \$ST \$SO --case gated_had_quant_i8g" \
    2>&1 | tee "$OUT_DIR/r4d_selftest_p3.txt"
fi

echo "=== Phase 4B: Dual-Rank live RADIANCE_CPU_TAIL_CHECK=1 ==="
CFG_CHK="$OUT_DIR/cfg_check.yaml"
write_cfg "$CFG_CHK" 4 2 8192 4 4096 auto off 0
run_cfg "p3_ct_check" "$CFG_CHK" "-e RADIANCE_CPU_TAIL_CHECK=1"
python3 "$REPO/scripts/bench_nemochonk.py" --base "$BASE" --model "$MODEL_ID" --cells warm --repeats 2 --out "$OUT_DIR/p3_ct_check.json"
docker logs "$CNAME" 2>&1 | grep -E "cpu tail:|pool extent|rel l2|timeout|VRAM budget" | tee "$OUT_DIR/p3_ct_check_log.txt"
cleanup

echo "=== Phase 4C: Pass 3 Isolated A/B ==="
# (name seqs qres btok pspan pmin dplace dsfx xprof extra_env)
CONFIGS=(
  "p3_base_s4_8k|4|2|8192|4|4096|auto|off|0|"
  "p3_s2_q1_8k|2|1|8192|4|4096|auto|off|0|"
  "p3_s2_q1_bal_8k|2|1|8192|4|4096|balanced|off|1|-e RADIANCE_DRAFT_RESIDENCY_MULT=3.0"
  "p3_s2_q1_bal_16k|2|1|16384|2|8192|balanced|off|1|-e RADIANCE_DRAFT_RESIDENCY_MULT=3.0"
  "p3_s2_q1_bal_32k|2|1|32768|4|8192|balanced|off|1|-e RADIANCE_DRAFT_RESIDENCY_MULT=3.0"
)

BEST_NAME=""
BEST_SCORE="0"
BEST_CFG=""
BEST_ENV=""

for spec in "${CONFIGS[@]}"; do
  IFS='|' read -r name seqs qres btok pspan pmin dplace dsfx xprof extra_env <<< "$spec"
  cfg="$OUT_DIR/${name}.yaml"
  write_cfg "$cfg" "$seqs" "$qres" "$btok" "$pspan" "$pmin" "$dplace" "$dsfx" "$xprof"
  if ! run_cfg "$name" "$cfg" "$extra_env"; then
    echo "WARN: $name failed to start; skipping"
    docker logs --tail 40 "$CNAME" > "$OUT_DIR/${name}.err.log" 2>&1 || true
    cleanup
    continue
  fi
  docker logs "$CNAME" 2>&1 | grep -E "VRAM budget|experts|kv cache|prefill staging|prefill-span|cpu tail:" | head -n 60 > "$OUT_DIR/${name}.startup.txt" || true
  python3 "$REPO/scripts/bench_nemochonk.py" --base "$BASE" --model "$MODEL_ID" --cells warm --repeats 3 --out "$OUT_DIR/${name}.json"
  # Quick 19.6K cold prefill/decode probe
  python3 - "$BASE" "$MODEL_ID" "$OUT_DIR/${name}_19k.json" <<'PY' || true
import json, sys, time, http.client, urllib.parse
base, model, outp = sys.argv[1], sys.argv[2], sys.argv[3]
text = ("The quick brown fox jumps over the lazy dog while verifying long context prefill. " * 1100)
text += " REMEMBER_CODE: P3-SIGMA-7712. " + ("End filler line for prefill throughput test. " * 20)
payload = {"model": model, "messages": [{"role": "user", "content": text + " Output only the code."}], "max_tokens": 128, "temperature": 1.0, "top_p": 1.0, "min_p": 0.005, "stream": True, "stream_options": {"include_usage": True}}
p = urllib.parse.urlsplit(base)
c = http.client.HTTPConnection(p.netloc, timeout=300)
t0 = time.monotonic()
ttft = None
usage = {}
c.request("POST", "/v1/chat/completions", json.dumps(payload).encode(), {"Content-Type": "application/json"})
r = c.getresponse()
for raw in r:
    line = raw.decode("utf-8", "ignore").strip()
    if not line.startswith("data: "): continue
    d = line[6:]
    if d == "[DONE]": break
    try: obj = json.loads(d)
    except Exception: continue
    if obj.get("usage"): usage = obj["usage"]
    ch = obj.get("choices") or []
    if ch and ttft is None and ((ch[0].get("delta") or {}).get("content") or (ch[0].get("delta") or {}).get("reasoning_content")):
        ttft = time.monotonic() - t0
t1 = time.monotonic()
pt = usage.get("prompt_tokens", 0)
ct = usage.get("completion_tokens", 0)
ttft = ttft or (t1 - t0)
gen_s = max(t1 - t0 - ttft, 1e-6)
res = {"prompt_tokens": pt, "completion_tokens": ct, "ttft_s": round(ttft, 3), "prefill_tok_s": round(pt / max(ttft, 1e-6), 1), "decode_tok_s": round(ct / gen_s, 2)}
json.dump(res, open(outp, "w"), indent=2)
print(f"[19k probe] {res}")
PY
  score=$(python3 -c "import json; d=json.load(open('$OUT_DIR/${name}.json')); print(d['warm_decode']['median_decode_tok_s'])")
  echo "[p3] $name warm_decode median=$score tok/s"
  if python3 -c "import sys; sys.exit(0 if float('$score') > float('$BEST_SCORE') else 1)"; then
    BEST_SCORE="$score"
    BEST_NAME="$name"
    BEST_CFG="$cfg"
    BEST_ENV="$extra_env"
  fi
  cleanup
done

# Test draft-suffix: on atop the winner
IFS='|' read -r _ bseqs bqres bbtok bpspan bpmin bdplace _ bxprof _ <<< "$(for s in "${CONFIGS[@]}"; do [[ "$s" == "$BEST_NAME|"* ]] && echo "$s"; done)"
SFX_CFG="$OUT_DIR/p3_best_sfx.yaml"
write_cfg "$SFX_CFG" "$bseqs" "$bqres" "$bbtok" "$bpspan" "$bpmin" "$bdplace" "on" "$bxprof"
if run_cfg "p3_best_sfx" "$SFX_CFG" "$BEST_ENV"; then
  python3 "$REPO/scripts/bench_nemochonk.py" --base "$BASE" --model "$MODEL_ID" --cells warm --repeats 3 --out "$OUT_DIR/p3_best_sfx.json"
  sscore=$(python3 -c "import json; d=json.load(open('$OUT_DIR/p3_best_sfx.json')); print(d['warm_decode']['median_decode_tok_s'])")
  echo "[p3] p3_best_sfx warm_decode median=$sscore tok/s (prev best $BEST_NAME=$BEST_SCORE)"
  if python3 -c "import sys; sys.exit(0 if float('$sscore') > float('$BEST_SCORE') else 1)"; then
    BEST_SCORE="$sscore"
    BEST_NAME="p3_best_sfx"
    BEST_CFG="$SFX_CFG"
  fi
  cleanup
fi

echo "=== WINNER: $BEST_NAME ($BEST_SCORE tok/s) ==="
cp "$BEST_CFG" "$OUT_DIR/radiance-v1.0.0-winner.yaml"
echo "$BEST_NAME|$BEST_SCORE|$BEST_ENV" > "$OUT_DIR/winner.txt"

echo "=== Phase 4D: Full Release Suite on $BEST_NAME ==="
run_cfg "p3_winner" "$OUT_DIR/radiance-v1.0.0-winner.yaml" "$BEST_ENV"
python3 "$REPO/scripts/bench_nemochonk.py" --base "$BASE" --model "$MODEL_ID" --repeats 3 --out "$OUT_DIR/bench_v1.0.0.json"
wait_cool 85
python3 "$REPO/scripts/bench_nemochonk_agentic.py" --base-url "$BASE" --model "$MODEL_ID" --out "$OUT_DIR/agentic_v1.0.0.json"
wait_cool 85
python3 "$REPO/scripts/verify_nemochonk_quality.py" --base "$BASE" --model "$MODEL_ID" --out "$OUT_DIR/quality_v1.0.0.json" || echo "WARN: quality_v1.0.0 exited non-zero"
python3 "$REPO/scripts/verify_hermes_stress.py" --base "$BASE" --model "$MODEL_ID" --out "$OUT_DIR/hermes_stress_v1.0.0.json" || echo "WARN: hermes_stress exited non-zero"
docker logs "$CNAME" 2>&1 | grep -E "cpu tail:|pool extent|timeout|VRAM budget|prefill staging" > "$OUT_DIR/p3_winner_log.txt" || true
cleanup

echo "=== Phase 4D: Balanced --profile-ops on Winner ==="
wait_cool 85
PROF_CFG="$OUT_DIR/p3_winner_prof.yaml"
sed 's|^\(    model: .*\)|\1\n    profile-ops: true|' "$OUT_DIR/radiance-v1.0.0-winner.yaml" > "$PROF_CFG"
chmod 644 "$PROF_CFG"
docker run -d --name "$CNAME" --network host \
  --device /dev/kfd --device /dev/dri \
  "${GPU_GROUPS[@]}" \
  --security-opt seccomp=unconfined \
  --ipc=host --ulimit memlock=-1:-1 --ulimit stack=67108864 \
  -v "$MODELS:/models:ro" \
  -v "$PROF_CFG:/cfg.yaml:ro" \
  -v "$OUT_DIR:/out" \
  $BEST_ENV \
  "$IMG" --config /cfg.yaml >/dev/null
wait_ready
python3 "$REPO/scripts/bench_nemochonk.py" --base "$BASE" --model "$MODEL_ID" --cells warm --repeats 2 --out "$OUT_DIR/p3_prof_warm.json"
docker stop -t 15 "$CNAME" >/dev/null 2>&1 || true
docker logs "$CNAME" > "$OUT_DIR/profile_ops_v1.0.0.txt" 2>&1 || true
cleanup
echo "=== PASS 3 GPU WINDOW #4 COMPLETE ==="
