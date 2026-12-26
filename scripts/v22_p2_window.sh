#!/usr/bin/env bash
set -euo pipefail

# v2.2.0-p2 Focused GPU Window #11B-p2:
#   11B-p2.1: High-entropy T~1700 CPU_TAIL_CHECK=1 (prefill_split_pm8) proving ct_post_k runs on prefill
#   11B-p2.2: Live Pixtral vision cache reuse ("vision cache reused 1 image(s)") + swscaler_lines=0
#   11B-p2.3: 6-arm high-entropy A/B matrix + top-3 unprofiled bench_nemochonk.py --cells warm

REPO="/mnt/fast-storage/nemochonk-radiance"
MODELS="/mnt/fast-storage/NemoChonk-Flash-422B-Derisked-rad"
OUT_DIR="${V22_OUT_DIR:-$REPO/docs/v2_2_p2}"
IMG="${V22_IMG:-nemochonk-radiance:v220-p2}"
CNAME="nemochonk-bench-v22p2"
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
  local target="${1:-85}"
  for _ in $(seq 1 48); do
    local t
    t="$(max_temp_c)"
    if (( t <= target )); then return 0; fi
    echo "[v22p2] cooling: max_temp=${t}C > ${target}C; sleeping 5s"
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
  local max_s="${1:-900}" elapsed=0
  while (( elapsed < max_s )); do
    if curl -sf "${BASE}/v1/models" >/dev/null 2>&1; then
      echo "[v22p2] server ready after ${elapsed}s"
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
  local spec_k="${2:-3}"
  local depth_stop="${3:-0.85}"
  local depth_lag="${4:-1}"
  local suffix="${5:-off}"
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
    reasoning-effort: low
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
    num-speculative-tokens: ${spec_k}
    draft-coupling: "on"
    draft-depth: adaptive
    draft-depth-stop: ${depth_stop}
    draft-depth-lag: ${depth_lag}
    draft-hybrid: "on"
    draft-expert-placement: balanced
    draft-suffix: "${suffix}"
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

BASE_ENV="-e GPU_MAX_HW_QUEUES=1 -e RADIANCE_DUAL_NUMA_POOL=1 -e RADIANCE_PLE_NUMA_THP=1 -e RADIANCE_CPU_TAIL=1 -e RADIANCE_CPU_TAIL_THREADS=23 -e RADIANCE_CPU_TAIL_PF=2 -e RADIANCE_HOST_WAIT_SPIN_US=150 -e RADIANCE_KFD_PREFLIGHT=1 -e RADIANCE_MOVER_DEFER_BUSY=1 -e RADIANCE_MOVER_SKIP_STAGED=1 -e RADIANCE_DRY_GEN_ONLY=1 -e RADIANCE_DRY_RESET_ON_THINK_CLOSE=1 -e RADIANCE_DRY_SKIP_CONSTRAINED=1 -e RADIANCE_DRY_SKIP_THINK=1 -e RADIANCE_THINK_FREEZE_BREAKER=1 -e RADIANCE_THINK_SOFT_CLOSE_FRAC=0.70 -e RADIANCE_RECOVER_UNCLOSED_THINK_JSON=1 -e RADIANCE_SPEC_RECOVERY_V2=1 -e RADIANCE_ADAPTIVE_COST_RESCALE=1 -e RADIANCE_SPEC_QUAD_PRIOR=1 -e RADIANCE_SUFFIX_GATE_V2=1 -e RADIANCE_SAM_PROGRESSION=1 -e RADIANCE_DRAFT_RESIDENCY_MULT=3.0 -e RADIANCE_PREFILL_STAGE_MIN_ROWS=4097 -e RADIANCE_ML5_MOE_PASS_ROWS=4096 -e RADIANCE_ML5_DENSE_PASS_ROWS=4096 -e RADIANCE_ML5_SHEXP_PASS_ROWS=4096 -e RADIANCE_ML5_SHEXP_OVERLAP=1 -e RADIANCE_ARENA_HOLD_MS=50 -e RADIANCE_STAGER_MAX_FRAC=85 -e RADIANCE_MOE_SHORT_K_WIDE_N=1024 -e RADIANCE_MOE_RUN_K3584=1 -e RADIANCE_MOE_RUN_K3584_MAX_T=32 -e RADIANCE_GDP_CHUNK_SCRATCH_MAX_M=4096 -e RADIANCE_CPUTAIL_WROWS4_MAX_NG=128 -e RADIANCE_CPU_TAIL_GPU_SHARE=1 -e RADIANCE_CPU_TAIL_GPU_MIN_HOST=5 -e RADIANCE_CPUTAIL_DN_CHUNK=32"

start_srv() {
  local cfg="$1" env_str="$2" max_s="${3:-900}"
  cleanup
  # shellcheck disable=SC2086
  docker run -d --name "$CNAME" --network host \
    --device /dev/kfd --device /dev/dri "${GPU_GROUPS[@]}" \
    --cpuset-cpus=0-95 \
    --security-opt seccomp=unconfined --ipc=host --ulimit memlock=-1:-1 --ulimit stack=67108864 \
    -v "$MODELS:/models:ro" -v "$cfg:/cfg.yaml:ro" -v "$OUT_DIR:/out" \
    $env_str "$IMG" --config /cfg.yaml >/dev/null
  wait_ready "$max_s"
}

# ========================================================================= 11B-p2.1
if [[ "${V22_SKIP_CHECK:-0}" != "1" ]]; then
  echo "=== [11B-p2.1] High-Entropy T~1700 CPU_TAIL_CHECK=1 (prefill_split_pm8 at $(date -Is)) ==="
  wait_cool 85; abort_if_hot
  CHK_CFG="$OUT_DIR/p2_check_pm8.yaml"
  write_cfg "$CHK_CFG" 3 0.85 1 off
  start_srv "$CHK_CFG" "$BASE_ENV -e RADIANCE_CPU_TAIL_PREFILL_MAX=2048 -e RADIANCE_CPU_TAIL_PREFILL_MAX_EXPERT_ROWS=8 -e RADIANCE_CPU_TAIL_CHECK=1"
  python3 - "$BASE" "$MODEL_ID" "$REPO/core/engine.cpp" <<'PY'
import json, sys, time, urllib.request
base, model, src = sys.argv[1], sys.argv[2], sys.argv[3]
code = open(src, "r", encoding="utf-8", errors="replace").read()
slice_txt = code[2000:8500]
prompt = f"// UNIQUE-{time.time_ns()}\nSummarize the key functions and control flow in 2 short sentences:\n```cpp\n{slice_txt}\n```"
body = json.dumps({
    "model": model,
    "messages": [{"role": "user", "content": prompt}],
    "max_tokens": 96, "temperature": 0.2,
}).encode()
req = urllib.request.Request(f"{base}/v1/chat/completions", data=body, headers={"Content-Type": "application/json"})
with urllib.request.urlopen(req, timeout=240) as r:
    d = json.loads(r.read().decode())
print(f"[11B-p2.1] usage={d['usage']} reply={repr((d['choices'][0]['message'].get('content') or '')[:160])}")
PY
  docker stop -t 15 "$CNAME" >/dev/null 2>&1 || true
  docker logs "$CNAME" 2>&1 | grep -i -E "prefill_max_exp_rows|cpu tail:|check rows|rel l2|timeout|min_p|already held|experts |warn|error" > "$OUT_DIR/p2_cputail_check_pm8.txt" || true
  cat "$OUT_DIR/p2_cputail_check_pm8.txt"
  if grep -qiE "merge timeouts [1-9]" "$OUT_DIR/p2_cputail_check_pm8.txt"; then
    echo "ABORT: merge timeouts > 0 in 11B-p2.1" >&2
    cleanup
    exit 3
  fi
  cleanup
fi

# ========================================================================= 11B-p2.2
if [[ "${V22_SKIP_VISION:-0}" != "1" ]]; then
  echo "=== [11B-p2.2] Live Pixtral vision_cache_ + swscaler=0 Proof (at $(date -Is)) ==="
  wait_cool 85; abort_if_hot
  VCFG="$OUT_DIR/p2_vision.yaml"
  write_cfg "$VCFG" 3 0.85 1 off
  start_srv "$VCFG" "$BASE_ENV -e RADIANCE_CPU_TAIL_PREFILL_MAX=256 -e RADIANCE_CPU_TAIL_PREFILL_MAX_EXPERT_ROWS=0"
  V_RES="$(python3 - "$BASE" "$MODEL_ID" <<'PY'
import base64, io, json, sys, time, urllib.request
from PIL import Image
base, model = sys.argv[1], sys.argv[2]
im = Image.new("RGB", (256, 256))
px = im.load()
for y in range(256):
    for x in range(256):
        px[x, y] = (x, y, (x ^ y) & 255)
buf = io.BytesIO()
im.save(buf, format="JPEG", quality=85)
raw = buf.getvalue()
url = f"data:image/jpeg;base64,{base64.b64encode(raw).decode()}"

def send(sid, msgs):
    body = json.dumps({
        "model": model, "session_id": sid,
        "messages": msgs, "max_tokens": 32, "temperature": 0.0,
    }).encode()
    req = urllib.request.Request(f"{base}/v1/chat/completions", data=body, headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=180) as r:
        d = json.loads(r.read().decode())
    return {"elapsed_s": round(time.time() - t0, 3), "usage": d.get("usage"), "reply": (d["choices"][0]["message"].get("content") or "")[:100]}

m1 = [{"role": "user", "content": [{"type": "text", "text": "Describe the colors in one sentence."}, {"type": "image_url", "image_url": {"url": url}}]}]
r1 = send("v22-p2-vision-1", m1)
# Put the SAME image in a DIFFERENT prefix (no KV prefix cache hit) with same session_id so the encoder path runs and hits vision_cache_.
m2 = [{"role": "user", "content": [{"type": "text", "text": "Which corner is darkest? Answer briefly."}, {"type": "image_url", "image_url": {"url": url}}]}]
r2 = send("v22-p2-vision-1", m2)
r3 = send("v22-p2-vision-2", m1)
print(json.dumps({"format": "jpeg", "bytes": len(raw), "turn1": r1, "turn2_same_session_new_prompt": r2, "turn3_new_session": r3}))
PY
)"
  docker stop -t 15 "$CNAME" >/dev/null 2>&1 || true
  docker logs "$CNAME" > "$OUT_DIR/p2_vision.log" 2>&1 || true
  cleanup
  SWS_CNT="$(grep -c "swscaler" "$OUT_DIR/p2_vision.log" || true)"
  VC_LINES="$(grep -i "vision cache reused" "$OUT_DIR/p2_vision.log" || true)"
  echo "[11B-p2.2] ${V_RES}"
  echo "[11B-p2.2] swscaler_lines=${SWS_CNT}"
  echo "[11B-p2.2] vision_cache_lines=${VC_LINES}"
  python3 - "$OUT_DIR/p2_vision_cache.json" "$V_RES" "$SWS_CNT" "$VC_LINES" <<'PY'
import json, sys
out, res, sws, vc = sys.argv[1:]
d = json.loads(res)
d["swscaler_warning_lines"] = int(sws)
d["vision_cache_log_lines"] = [ln for ln in vc.splitlines() if ln.strip()]
json.dump(d, open(out, "w"), indent=2)
PY
fi

# ========================================================================= 11B-p2.3
quick_probe_he() {
  local label="$1"
  local outp="$OUT_DIR/ab_${label}.json"
  python3 - "$BASE" "$MODEL_ID" "$outp" "$label" "$REPO/core/engine.cpp" <<'PY'
import glob, json, sys, threading, time, urllib.request

base, model, outp, label, src = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5]
code = open(src, "r", encoding="utf-8", errors="replace").read()
slice_1k7 = code[10000:16600]   # ~1.7K real C++ tokens
slice_2k5 = code[20000:30000]   # ~2.6K real C++ tokens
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
        if hs: cards.append((f"/sys/class/drm/{c}/device", hs[0]))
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
        "max_tokens": max_tok, "temperature": temp,
        "stream": True, "stream_options": {"include_usage": True},
    }).encode()
    req = urllib.request.Request(f"{base}/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    t0 = time.time(); ttft = None; usage = {}; finish = None
    with urllib.request.urlopen(req, timeout=360) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data: ") or line == "data: [DONE]": continue
            obj = json.loads(line[6:])
            if obj.get("usage"): usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices:
                if choices[0].get("finish_reason"): finish = choices[0]["finish_reason"]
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
    return {
        "prompt_tokens": pt, "completion_tokens": ct, "finish_reason": finish,
        "ttft_s": round(ttft or 0, 3), "gen_s": round(gen, 3),
        "prefill_tok_s": round(pt / max(0.001, ttft or 1), 1),
        "decode_tok_s": round(ct / gen, 2),
        "avg_gpu_w": avg_w, "max_temp_c": max_t,
    }

_ = run_call("WARM", "Say hi.", 16, 0.2)
dec_prompt = f"NONCE-{label}-DEC-{time.time_ns()} Write a crisp technical explanation of PCIe DMA rings and L2 cache bypass on GPUs in about 220 words."
check_thermal("d1")
d1 = run_call("DEC1", dec_prompt, 256, 0.2)
d2 = run_call("DEC2", dec_prompt + " Add one paragraph about speculative decoding.", 256, 0.2)
d3 = run_call("DEC3", dec_prompt + " Contrast dual-lane overlap with sequential execution.", 256, 0.2)
check_thermal("p1k7")
p1k7 = run_call("P1K7", f"// NONCE-{label}-1K7-{time.time_ns()}\nSummarize these C++ functions in one sentence:\n```cpp\n{slice_1k7}\n```", 32, 0.2)
check_thermal("p2k5")
p2k5 = run_call("P2K5", f"// NONCE-{label}-2K5-{time.time_ns()}\nSummarize these C++ functions in one sentence:\n```cpp\n{slice_2k5}\n```", 32, 0.2)
check_thermal("p33k")
p33k = run_call("P33K", f"NONCE-{label}-33K-{time.time_ns()} " + ("alpha beta gamma delta epsilon zeta eta theta " * 3800) + " Summarize in one short sentence.", 96, 0.2)
decs = sorted([d1["decode_tok_s"], d2["decode_tok_s"], d3["decode_tok_s"]])
res = {
    "label": label,
    "dec_med_tok_s": decs[1],
    "dec_avg_tok_s": round(sum(decs) / 3.0, 2),
    "d1": d1, "d2": d2, "d3": d3,
    "p_1k7": p1k7, "p_2k5": p2k5, "p_33k": p33k,
}
json.dump(res, open(outp, "w"), indent=2)
print(f"[AB] {label}: dec_med={res['dec_med_tok_s']} avg={res['dec_avg_tok_s']} | p1k7={p1k7['prefill_tok_s']} ({p1k7['ttft_s']}s, {p1k7['prompt_tokens']}t) | p2k5={p2k5['prefill_tok_s']} ({p2k5['ttft_s']}s, {p2k5['prompt_tokens']}t) | p33k={p33k['prefill_tok_s']} ({p33k['ttft_s']}s) 33kd={p33k['decode_tok_s']} | maxT={p33k['max_temp_c']}")
PY
}

run_ab() {
  local label="$1" depth_stop="$2" depth_lag="$3" suffix="$4" env_str="$5"
  echo "=== [11B-p2.3] ${label} (stop=${depth_stop} lag=${depth_lag} suf=${suffix} temp=$(max_temp_c)C at $(date -Is)) ==="
  wait_cool 85; abort_if_hot; cleanup
  local cfg="$OUT_DIR/ab_${label}.yaml"
  write_cfg "$cfg" 3 "$depth_stop" "$depth_lag" "$suffix"
  printf '%s\n' "$env_str" > "$OUT_DIR/ab_${label}.env"
  if ! start_srv "$cfg" "$env_str"; then
    echo "WARN: ${label} failed to start" >&2
    docker logs --tail 100 "$CNAME" > "$OUT_DIR/ab_${label}.err.txt" 2>&1 || true
    cleanup
    return 0
  fi
  docker logs "$CNAME" 2>&1 | grep -i -E "prefill_max_exp_rows|min_p|already held|activation arena|VRAM budget|experts |cpu tail|draft|vision cache|warn|error" > "$OUT_DIR/ab_${label}.startup.txt" || true
  quick_probe_he "$label" || {
    local prc=$?
    docker logs --tail 120 "$CNAME" > "$OUT_DIR/ab_${label}.err.txt" 2>&1 || true
    if (( prc == 99 )); then docker stop -t 10 "$CNAME" >/dev/null 2>&1 || true; cleanup; exit 99; fi
    echo "WARN: probe failed for ${label} (rc=${prc})" >&2
  }
  docker stop -t 15 "$CNAME" >/dev/null 2>&1 || true
  docker logs "$CNAME" 2>&1 | grep -i -E "cpu tail:|draft depth adaptive|timeout|warn|error" >> "$OUT_DIR/ab_${label}.startup.txt" || true
  cleanup
}

if [[ "${V22_SKIP_AB:-0}" != "1" ]]; then
  run_ab "p2_base" 0.85 1 off "$BASE_ENV -e RADIANCE_CPU_TAIL_PREFILL_MAX=256 -e RADIANCE_CPU_TAIL_PREFILL_MAX_EXPERT_ROWS=0"
  run_ab "p2_pm8"  0.85 1 off "$BASE_ENV -e RADIANCE_CPU_TAIL_PREFILL_MAX=2048 -e RADIANCE_CPU_TAIL_PREFILL_MAX_EXPERT_ROWS=8"
  run_ab "p2_pm16" 0.85 1 off "$BASE_ENV -e RADIANCE_CPU_TAIL_PREFILL_MAX=2048 -e RADIANCE_CPU_TAIL_PREFILL_MAX_EXPERT_ROWS=16"

  BEST_PM="$(python3 - "$OUT_DIR" <<'PY'
import json, os, sys
d = sys.argv[1]
base_j = json.load(open(os.path.join(d, "ab_p2_base.json")))
best = ("0", base_j["p_1k7"]["ttft_s"] + base_j["p_2k5"]["ttft_s"])
for pm, lbl in [("8", "p2_pm8"), ("16", "p2_pm16")]:
    p = os.path.join(d, f"ab_{lbl}.json")
    if not os.path.exists(p): continue
    j = json.load(open(p))
    if j["dec_med_tok_s"] < base_j["dec_med_tok_s"] * 0.97:
        continue
    sc = j["p_1k7"]["ttft_s"] + j["p_2k5"]["ttft_s"]
    if sc < best[1]:
        best = (pm, sc)
print(best[0])
PY
)"
  PM_PMAX="256"; if [[ "$BEST_PM" != "0" ]]; then PM_PMAX="2048"; fi
  BEST_PM_ENV="$BASE_ENV -e RADIANCE_CPU_TAIL_PREFILL_MAX=${PM_PMAX} -e RADIANCE_CPU_TAIL_PREFILL_MAX_EXPERT_ROWS=${BEST_PM}"
  echo "[11B-p2.3] Selected BEST_PM=${BEST_PM} (PREFILL_MAX=${PM_PMAX})"

  run_ab "p2_lag0_s85" 0.85 0 off "$BEST_PM_ENV"
  run_ab "p2_lag0_s75" 0.75 0 off "$BEST_PM_ENV"

  BEST_STOP="$(python3 - "$OUT_DIR" <<'PY'
import json, os, sys
d = sys.argv[1]
j85 = json.load(open(os.path.join(d, "ab_p2_lag0_s85.json")))
j75 = json.load(open(os.path.join(d, "ab_p2_lag0_s75.json")))
print("0.75" if j75["dec_med_tok_s"] > j85["dec_med_tok_s"] else "0.85")
PY
)"
  echo "[11B-p2.3] Selected BEST_STOP=${BEST_STOP}"
  run_ab "p2_lag0_suf" "$BEST_STOP" 0 on "$BEST_PM_ENV"

  echo "=== [11B-p2.3 SUMMARY] ==="
  python3 - "$OUT_DIR" <<'PY'
import glob, json, os, re, sys
d = sys.argv[1]
print(f"{'label':<14} {'d_med':>6} {'d_avg':>6} {'p1k7':>6} {'1k7s':>5} {'p2k5':>6} {'2k5s':>5} {'p33k':>6} {'33kd':>5} {'ct_r0':>7} {'ct_r1':>7} {'rows/L':>6} {'dr/r':>5}")
for p in sorted(glob.glob(os.path.join(d, "ab_*.json"))):
    j = json.load(open(p))
    sp = p.replace(".json", ".startup.txt")
    txt = open(sp).read() if os.path.exists(sp) else ""
    r0 = re.search(r"rank 0: cpu tail: \d+ layers, .*?([0-9.]+) us a layer", txt)
    r1 = re.search(r"rank 1: cpu tail: \d+ layers, .*?([0-9.]+) us a layer", txt)
    rw = re.search(r"rank 0: cpu tail: \d+ layers, [0-9.]+ experts and ([0-9.]+) rows a layer", txt)
    dr = re.findall(r"draft depth adaptive \(final\): \d+ drafting step\(s\), drafts/row ([0-9.]+)", txt)
    print(f"{j['label']:<14} {j['dec_med_tok_s']:>6.2f} {j['dec_avg_tok_s']:>6.2f} {j['p_1k7']['prefill_tok_s']:>6.1f} {j['p_1k7']['ttft_s']:>5.2f} {j['p_2k5']['prefill_tok_s']:>6.1f} {j['p_2k5']['ttft_s']:>5.2f} {j['p_33k']['prefill_tok_s']:>6.1f} {j['p_33k']['decode_tok_s']:>5.2f} {(r0.group(1) if r0 else '-'):>7} {(r1.group(1) if r1 else '-'):>7} {(rw.group(1) if rw else '-'):>6} {(dr[-1] if dr else '-'):>5}")
PY
fi

# ========================================================================= 11B-p2-warm
if [[ "${V22_SKIP_WARM:-0}" != "1" ]]; then
  read -r BEST_LAG1 BEST_LAG0 < <(python3 - "$OUT_DIR" <<'PY'
import glob, json, os, re, sys
d = sys.argv[1]
l1, l0 = [], []
for p in sorted(glob.glob(os.path.join(d, "ab_*.json"))):
    j = json.load(open(p))
    lbl = j["label"]
    cfg = os.path.join(d, f"ab_{lbl}.yaml")
    lag = 1
    if os.path.exists(cfg):
        m = re.search(r"draft-depth-lag:\s*(\d+)", open(cfg).read())
        if m: lag = int(m.group(1))
    (l0 if lag == 0 else l1).append((lbl, j["dec_med_tok_s"]))
b1 = max(l1, key=lambda x: x[1])[0] if l1 else "p2_base"
b0 = max(l0, key=lambda x: x[1])[0] if l0 else ""
print(b1, b0)
PY
)
  echo "[11B-p2-warm] Running warm bench on: p2_base ${BEST_LAG1} ${BEST_LAG0}"
  run_warm_for() {
    local lbl="$1"
    local cfg="$OUT_DIR/ab_${lbl}.yaml"
    local envf="$OUT_DIR/ab_${lbl}.env"
    [[ -f "$cfg" && -f "$envf" ]] || return 0
    echo "=== [11B-p2-warm] ${lbl} (temp=$(max_temp_c)C at $(date -Is)) ==="
    wait_cool 80; abort_if_hot; cleanup
    start_srv "$cfg" "$(cat "$envf")"
    python3 "$REPO/scripts/bench_nemochonk.py" --base "$BASE" --model "$MODEL_ID" --cells warm --out "$OUT_DIR/warm_${lbl}.json"
    docker stop -t 15 "$CNAME" >/dev/null 2>&1 || true
    docker logs "$CNAME" 2>&1 | grep -i -E "prefill_max_exp_rows|min_p|already held|experts |cpu tail:|draft depth adaptive|timeout|vision cache|warn|error" > "$OUT_DIR/warm_${lbl}.log.txt" || true
    cleanup
  }
  run_warm_for "p2_base"
  if [[ "$BEST_LAG1" != "p2_base" ]]; then run_warm_for "$BEST_LAG1"; fi
  if [[ -n "$BEST_LAG0" && "$BEST_LAG0" != "p2_base" && "$BEST_LAG0" != "$BEST_LAG1" ]]; then run_warm_for "$BEST_LAG0"; fi
fi

echo "=== WINDOW 11B-p2 COMPLETE (${OUT_DIR}) at $(date -Is) ==="
