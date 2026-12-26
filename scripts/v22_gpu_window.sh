#!/usr/bin/env bash
set -euo pipefail

# v2.2.0-p1 GPU Window #11A + #11B:
#   11A.1: Full r4d_selftest (expect 0 failures across all rows)
#   11A.2: CPU_TAIL_CHECK=1 (decode_share1, prefill_split_pm8) + VRAM ledger + min_p 0.005 + numastat
#   11A.3: Prefix cache 3-cycle durability & .bak fallback proof (~8.4K prompt)
#   11A.4: Vision DecodeCache + Pixtral vision_cache_ reuse + 0 [swscaler] warnings
#   11B:   8 curated 32K A/B arms (with P1K7, P2K5, P33K) + top-3 unprofiled bench --cells warm

REPO="/mnt/fast-storage/nemochonk-radiance"
MODELS="/mnt/fast-storage/NemoChonk-Flash-422B-Derisked-rad"
OUT_DIR="${V22_OUT_DIR:-$REPO/docs/v2_2_p1}"
IMG="${V22_IMG:-nemochonk-radiance:v220-p1}"
BUILD_IMG="${V22_BUILD_IMG:-nemochonk-build:v220-p1}"
CNAME="nemochonk-bench-v22p1"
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
    echo "[v22p1] cooling: max_temp=${t}C > ${target}C; sleeping 5s"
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
      echo "[v22p1] server ready after ${elapsed}s"
      LAST_READY_S="$elapsed"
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
  local hybrid="${5:-on}"
  local suffix="${6:-off}"
  local pcache_save="${7:-}"
  local pcache_line=""
  if [[ -n "$pcache_save" ]]; then
    pcache_line=$'\n    prefix-cache-save: '"$pcache_save"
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
    prefix-resume: nearest${pcache_line}
    num-speculative-tokens: ${spec_k}
    draft-coupling: "on"
    draft-depth: adaptive
    draft-depth-stop: ${depth_stop}
    draft-depth-lag: ${depth_lag}
    draft-hybrid: "${hybrid}"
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

BASE_ENV="-e GPU_MAX_HW_QUEUES=1 -e RADIANCE_DUAL_NUMA_POOL=1 -e RADIANCE_PLE_NUMA_THP=1 -e RADIANCE_CPU_TAIL=1 -e RADIANCE_CPU_TAIL_PF=2 -e RADIANCE_HOST_WAIT_SPIN_US=150 -e RADIANCE_KFD_PREFLIGHT=1 -e RADIANCE_MOVER_DEFER_BUSY=1 -e RADIANCE_MOVER_SKIP_STAGED=1 -e RADIANCE_DRY_GEN_ONLY=1 -e RADIANCE_DRY_RESET_ON_THINK_CLOSE=1 -e RADIANCE_DRY_SKIP_CONSTRAINED=1 -e RADIANCE_DRY_SKIP_THINK=1 -e RADIANCE_THINK_FREEZE_BREAKER=1 -e RADIANCE_THINK_SOFT_CLOSE_FRAC=0.70 -e RADIANCE_RECOVER_UNCLOSED_THINK_JSON=1 -e RADIANCE_SPEC_RECOVERY_V2=1 -e RADIANCE_ADAPTIVE_COST_RESCALE=1 -e RADIANCE_SPEC_QUAD_PRIOR=1 -e RADIANCE_SUFFIX_GATE_V2=1 -e RADIANCE_SAM_PROGRESSION=1 -e RADIANCE_DRAFT_RESIDENCY_MULT=3.0 -e RADIANCE_PREFILL_STAGE_MIN_ROWS=4097 -e RADIANCE_ML5_MOE_PASS_ROWS=4096 -e RADIANCE_ML5_DENSE_PASS_ROWS=4096 -e RADIANCE_ML5_SHEXP_PASS_ROWS=4096 -e RADIANCE_ML5_SHEXP_OVERLAP=1 -e RADIANCE_ARENA_HOLD_MS=50 -e RADIANCE_STAGER_MAX_FRAC=85 -e RADIANCE_MOE_SHORT_K_WIDE_N=1024 -e RADIANCE_MOE_RUN_K3584=1 -e RADIANCE_MOE_RUN_K3584_MAX_T=32 -e RADIANCE_GDP_CHUNK_SCRATCH_MAX_M=4096 -e RADIANCE_CPUTAIL_WROWS4_MAX_NG=128 -e RADIANCE_CPU_TAIL_GPU_SHARE=1 -e RADIANCE_CPU_TAIL_GPU_MIN_HOST=5 -e RADIANCE_CPUTAIL_DN_CHUNK=32"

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
        "prompt_tokens": pt, "completion_tokens": ct, "finish_reason": finish,
        "ttft_s": round(ttft or 0, 3), "gen_s": round(gen, 3),
        "prefill_tok_s": round(pt / max(0.001, ttft or 1), 1),
        "decode_tok_s": round(ct / gen, 2),
        "avg_gpu_w": avg_w, "max_temp_c": max_t, "avg_mem_busy_pct": avg_mb,
    }

_ = run_call("WARM", "Say hi.", 16, 0.2)
dec_prompt = f"NONCE-{label}-DEC-{time.time_ns()} Write a crisp technical explanation of PCIe DMA rings and L2 cache bypass on GPUs in about 220 words."
check_thermal("d1")
d1 = run_call("DEC1", dec_prompt, 256, 0.2)
d2 = run_call("DEC2", dec_prompt + " Add one paragraph about speculative decoding.", 256, 0.2)
d3 = run_call("DEC3", dec_prompt + " Contrast dual-lane overlap with sequential execution.", 256, 0.2)
check_thermal("p1k7")
p1k7 = run_call("P1K7", f"NONCE-{label}-1K7-{time.time_ns()} " + ("alpha beta gamma delta epsilon zeta eta theta " * 210) + " Summarize in one short sentence.", 32, 0.2)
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
    "p_1k7": p1k7, "p_2k5": p2k5, "p_33k": p33k,
}
json.dump(res, open(outp, "w"), indent=2)
print(f"[AB] {label}: dec_med={res['dec_med_tok_s']} avg={res['dec_avg_tok_s']} | p1k7={p1k7['prefill_tok_s']} ({p1k7['ttft_s']}s) | p2k5={p2k5['prefill_tok_s']} ({p2k5['ttft_s']}s) | p33k={p33k['prefill_tok_s']} ({p33k['ttft_s']}s) p33k_dec={p33k['decode_tok_s']} | maxT={p33k['max_temp_c']}")
PY
}

# ========================================================================= 11A.1
if [[ "${V22_SKIP_SELFTEST:-0}" != "1" ]]; then
  echo "=== [11A.1] Full r4d_selftest (at $(date -Is)) ==="
  abort_if_hot
  docker run --rm --device /dev/kfd --device /dev/dri "${GPU_GROUPS[@]}" \
    --security-opt seccomp=unconfined --ipc=host --ulimit memlock=-1:-1 \
    "$BUILD_IMG" /build/bin/r4d_selftest /build/radiance_home/kernels/libr4d.so \
    > "$OUT_DIR/11a_r4d_selftest.txt" 2>&1 \
    || { tail -n 60 "$OUT_DIR/11a_r4d_selftest.txt" >&2; echo "ABORT: r4d_selftest failed" >&2; exit 2; }
  tail -n 15 "$OUT_DIR/11a_r4d_selftest.txt"
fi

# ========================================================================= 11A.2
run_cputail_check() {
  local tag="$1" extra_env="$2" mode="$3"
  echo "=== [11A.2] CPU_TAIL_CHECK=1 (${tag}, at $(date -Is)) ==="
  wait_cool 85
  abort_if_hot
  local cfg="$OUT_DIR/11a_check_${tag}.yaml"
  write_cfg "$cfg" 3 0.85 1 on off ""
  start_srv "$cfg" "$BASE_ENV $extra_env -e RADIANCE_CPU_TAIL_CHECK=1"
  if [[ "$tag" == "decode_share1" ]] && command -v numastat >/dev/null 2>&1; then
    local pid
    pid="$(docker inspect -f '{{.State.Pid}}' "$CNAME" 2>/dev/null || true)"
    if [[ -n "$pid" ]]; then
      numastat -p "$pid" > "$OUT_DIR/11a_numastat.txt" 2>&1 || true
    fi
  fi
  python3 - "$BASE" "$MODEL_ID" "$mode" <<'PY'
import json, sys, time, urllib.request
base, model, mode = sys.argv[1], sys.argv[2], sys.argv[3]
if mode == "prefill":
    prompt = f"UNIQUE-{time.time_ns()} " + ("alpha beta gamma delta epsilon zeta eta theta " * 210) + " Summarize in one short sentence."
else:
    prompt = "Explain why 2+2=4 in two concise sentences."
body = json.dumps({
    "model": model,
    "messages": [{"role": "user", "content": prompt}],
    "max_tokens": 96, "temperature": 0.2,
}).encode()
req = urllib.request.Request(f"{base}/v1/chat/completions", data=body, headers={"Content-Type": "application/json"})
with urllib.request.urlopen(req, timeout=240) as r:
    d = json.loads(r.read().decode())
print(f"[11A.2:{mode}] usage={d['usage']} reply={repr((d['choices'][0]['message'].get('content') or '')[:120])}")
PY
  docker stop -t 15 "$CNAME" >/dev/null 2>&1 || true
  docker logs "$CNAME" 2>&1 | grep -i -E "min_p|ar instance:|already held|activation arena|lends |VRAM budget|experts |kv cache|arena:|cpu tail:|check rows|rel l2|timeout|settled|warn|error" > "$OUT_DIR/11a_cputail_check_${tag}.txt" || true
  cat "$OUT_DIR/11a_cputail_check_${tag}.txt"
  if [[ "$tag" == "decode_share1" ]]; then
    if ! grep -q "min_p 0.005" "$OUT_DIR/11a_cputail_check_${tag}.txt"; then
      echo "WARN: min_p 0.005 not found in startup log" >&2
    fi
  fi
  if grep -qiE "merge timeouts [1-9]" "$OUT_DIR/11a_cputail_check_${tag}.txt"; then
    echo "ABORT: CPU_TAIL merge timeouts > 0 in ${tag}" >&2
    cleanup
    exit 3
  fi
  cleanup
}

if [[ "${V22_SKIP_CHECK:-0}" != "1" ]]; then
  run_cputail_check "decode_share1"     "-e RADIANCE_CPU_TAIL_THREADS=23 -e RADIANCE_CPU_TAIL_PREFILL_MAX=256 -e RADIANCE_CPU_TAIL_PREFILL_MAX_EXPERT_ROWS=0" "decode"
  run_cputail_check "prefill_split_pm8" "-e RADIANCE_CPU_TAIL_THREADS=23 -e RADIANCE_CPU_TAIL_PREFILL_MAX=2048 -e RADIANCE_CPU_TAIL_PREFILL_MAX_EXPERT_ROWS=8" "prefill"
fi

# ========================================================================= 11A.3
if [[ "${V22_SKIP_PCACHE:-0}" != "1" ]]; then
  echo "=== [11A.3] Prefix Cache 3-Cycle Durability & .bak Fallback Proof (at $(date -Is)) ==="
  docker run --rm --entrypoint sh -v "$OUT_DIR:/out" "$IMG" -c "rm -f /out/pcache_test.bin /out/pcache_test.bin.bak" >/dev/null 2>&1 || true
  PC_CFG="$OUT_DIR/11a_pcache.yaml"
  write_cfg "$PC_CFG" 3 0.85 1 on off "/out/pcache_test.bin"
  PC_ENV="$BASE_ENV -e RADIANCE_CPU_TAIL_THREADS=23 -e RADIANCE_CPU_TAIL_PREFILL_MAX=256"

  pc_probe() {
    python3 - "$BASE" "$MODEL_ID" <<'PY'
import json, sys, time, urllib.request
base, model = sys.argv[1], sys.argv[2]
# Deterministic ~17K-token prompt (exceeds checkpoint-interval 16384 so linear snapshot is saved).
prompt = "PCACHE-V22-TEST: " + ("The quick brown fox jumps over the lazy dog while PCIe DMA streams tokens cleanly. " * 1000) + " Reply with one short sentence confirming receipt."
body = json.dumps({
    "model": model,
    "messages": [{"role": "user", "content": prompt}],
    "max_tokens": 32, "temperature": 0.0,
    "stream": True, "stream_options": {"include_usage": True},
}).encode()
req = urllib.request.Request(f"{base}/v1/chat/completions", data=body, headers={"Content-Type": "application/json"})
t0 = time.time(); ttft = None; usage = {}
with urllib.request.urlopen(req, timeout=300) as r:
    for raw in r:
        line = raw.decode("utf-8", "replace").strip()
        if not line.startswith("data: ") or line == "data: [DONE]":
            continue
        obj = json.loads(line[6:])
        if obj.get("usage"): usage = obj["usage"]
        if ttft is None and (obj.get("choices") or []):
            d = obj["choices"][0].get("delta") or {}
            if d.get("content") or d.get("reasoning_content"):
                ttft = time.time() - t0
print(json.dumps({"ttft_s": round(ttft or 0.0, 3), "prompt_tokens": usage.get("prompt_tokens", 0), "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)}))
PY
  }

  # Cycle 1: cold write
  wait_cool 85; abort_if_hot
  start_srv "$PC_CFG" "$PC_ENV" 180
  C1_START="$LAST_READY_S"
  C1_RES="$(pc_probe)"
  docker stop -t 60 "$CNAME" >/dev/null 2>&1 || true
  docker logs "$CNAME" > "$OUT_DIR/11a_pcache_c1.log" 2>&1 || true
  cleanup
  C1_SIZE="$(stat -c %s "$OUT_DIR/pcache_test.bin" 2>/dev/null || echo 0)"
  echo "[11A.3 c1] start=${C1_START}s probe=${C1_RES} primary_bytes=${C1_SIZE}"
  if (( C1_SIZE < 1048576 )); then
    echo "ABORT: Cycle 1 pcache_test.bin missing or < 1 MiB (${C1_SIZE})" >&2
    exit 4
  fi

  # Cycle 2: load retained primary + verify file stays on disk while serving + save rotates .bak
  wait_cool 85; abort_if_hot
  start_srv "$PC_CFG" "$PC_ENV" 180
  C2_START="$LAST_READY_S"
  C2_ALIVE_EXISTS="no"
  if [[ -f "$OUT_DIR/pcache_test.bin" ]]; then C2_ALIVE_EXISTS="yes"; fi
  C2_RES="$(pc_probe)"
  docker stop -t 60 "$CNAME" >/dev/null 2>&1 || true
  docker logs "$CNAME" > "$OUT_DIR/11a_pcache_c2.log" 2>&1 || true
  cleanup
  C2_SIZE="$(stat -c %s "$OUT_DIR/pcache_test.bin" 2>/dev/null || echo 0)"
  C2_BAK_SIZE="$(stat -c %s "$OUT_DIR/pcache_test.bin.bak" 2>/dev/null || echo 0)"
  echo "[11A.3 c2] start=${C2_START}s alive_exists=${C2_ALIVE_EXISTS} probe=${C2_RES} primary=${C2_SIZE} bak=${C2_BAK_SIZE}"
  if [[ "$C2_ALIVE_EXISTS" != "yes" ]]; then
    echo "ABORT: Cycle 2 unlinked pcache_test.bin while running" >&2
    exit 4
  fi

  # Cycle 3: corrupt last 100 bytes of primary inside container (UID 65532 owns 0600 file), confirm .bak fallback loads & hits warm
  docker run --rm --entrypoint sh -v "$OUT_DIR:/out" "$IMG" -c 'sz=$(wc -c < /out/pcache_test.bin); off=$((sz - 100)); printf "ZZZZZZZZZZZZZZZZ" | dd of=/out/pcache_test.bin bs=1 seek="$off" count=16 conv=notrunc 2>/dev/null'
  wait_cool 85; abort_if_hot
  start_srv "$PC_CFG" "$PC_ENV" 180
  C3_START="$LAST_READY_S"
  C3_RES="$(pc_probe)"
  docker stop -t 60 "$CNAME" >/dev/null 2>&1 || true
  docker logs "$CNAME" > "$OUT_DIR/11a_pcache_c3.log" 2>&1 || true
  cleanup
  echo "[11A.3 c3] start=${C3_START}s probe=${C3_RES}"
  C3_BAK_LOG="$(grep -i -E "prefix cache|\.bak|backup|fallback|corrupt|loaded" "$OUT_DIR/11a_pcache_c3.log" | head -n 20 || true)"
  echo "$C3_BAK_LOG"
  docker run --rm --entrypoint sh -v "$OUT_DIR:/out" "$IMG" -c "rm -f /out/pcache_test.bin /out/pcache_test.bin.bak" >/dev/null 2>&1 || true

  python3 - "$OUT_DIR/11a_pcache_3cycle.json" "$C1_START" "$C1_RES" "$C1_SIZE" "$C2_START" "$C2_ALIVE_EXISTS" "$C2_RES" "$C2_SIZE" "$C2_BAK_SIZE" "$C3_START" "$C3_RES" <<'PY'
import json, sys
out, c1s, c1r, c1b, c2s, c2a, c2r, c2b, c2k, c3s, c3r = sys.argv[1:]
d = {
    "cycle1": {"start_s": int(c1s), "probe": json.loads(c1r), "primary_bytes": int(c1b)},
    "cycle2": {"start_s": int(c2s), "alive_exists": c2a == "yes", "probe": json.loads(c2r), "primary_bytes": int(c2b), "bak_bytes": int(c2k)},
    "cycle3": {"start_s": int(c3s), "probe": json.loads(c3r)},
}
json.dump(d, open(out, "w"), indent=2)
PY
fi

# ========================================================================= 11A.4
if [[ "${V22_SKIP_VISION:-0}" != "1" ]]; then
  echo "=== [11A.4] Vision DecodeCache + Pixtral vision_cache_ + swscaler Clean Check (at $(date -Is)) ==="
  wait_cool 85; abort_if_hot
  VCFG="$OUT_DIR/11a_vision.yaml"
  write_cfg "$VCFG" 3 0.85 1 on off ""
  start_srv "$VCFG" "$BASE_ENV -e RADIANCE_CPU_TAIL_THREADS=23 -e RADIANCE_CPU_TAIL_PREFILL_MAX=256"
  V_RES="$(python3 - "$BASE" "$MODEL_ID" <<'PY'
import base64, io, json, struct, sys, time, urllib.request, zlib
base, model = sys.argv[1], sys.argv[2]
fmt = "png"
try:
    from PIL import Image
    im = Image.new("RGB", (256, 256))
    px = im.load()
    for y in range(256):
        for x in range(256):
            px[x, y] = (x, y, (x ^ y) & 255)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=85)
    raw = buf.getvalue()
    fmt = "jpeg"
except Exception:
    w = h = 256
    rows = []
    for y in range(h):
        row = bytearray([0])
        for x in range(w):
            row.extend((x, y, (x ^ y) & 255))
        rows.append(bytes(row))
    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xffffffff)
    raw = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(b"".join(rows))) + chunk(b"IEND", b"")
b64 = base64.b64encode(raw).decode()
url = f"data:image/{fmt};base64,{b64}"

def send(msgs):
    body = json.dumps({
        "model": model, "session_id": "v22-vision-cache-test",
        "messages": msgs, "max_tokens": 32, "temperature": 0.0,
    }).encode()
    req = urllib.request.Request(f"{base}/v1/chat/completions", data=body, headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=180) as r:
        d = json.loads(r.read().decode())
    return {"elapsed_s": round(time.time() - t0, 3), "usage": d.get("usage"), "reply": (d["choices"][0]["message"].get("content") or "")[:120]}

m1 = [{"role": "user", "content": [{"type": "text", "text": "Describe the colors in one sentence."}, {"type": "image_url", "image_url": {"url": url}}]}]
r1 = send(m1)
m2 = m1 + [{"role": "assistant", "content": r1["reply"] or "A gradient."}, {"role": "user", "content": "Now say which corner is darkest in one sentence."}]
r2 = send(m2)
# Also send a fresh session with same image to exercise DecodeCache (without vision_cache_ hit).
body3 = json.dumps({
    "model": model, "session_id": "v22-vision-cache-test-2",
    "messages": m1, "max_tokens": 32, "temperature": 0.0,
}).encode()
req3 = urllib.request.Request(f"{base}/v1/chat/completions", data=body3, headers={"Content-Type": "application/json"})
t0 = time.time()
with urllib.request.urlopen(req3, timeout=180) as r:
    d3 = json.loads(r.read().decode())
r3 = {"elapsed_s": round(time.time() - t0, 3), "usage": d3.get("usage"), "reply": (d3["choices"][0]["message"].get("content") or "")[:120]}
print(json.dumps({"format": fmt, "bytes": len(raw), "turn1": r1, "turn2_same_session": r2, "turn3_new_session": r3}))
PY
)"
  docker stop -t 15 "$CNAME" >/dev/null 2>&1 || true
  docker logs "$CNAME" > "$OUT_DIR/11a_vision.log" 2>&1 || true
  cleanup
  SWS_CNT="$(grep -c "swscaler" "$OUT_DIR/11a_vision.log" || true)"
  VC_LINES="$(grep -i "vision cache reused" "$OUT_DIR/11a_vision.log" || true)"
  echo "[11A.4] ${V_RES}"
  echo "[11A.4] swscaler_lines=${SWS_CNT}"
  echo "[11A.4] vision_cache_lines=${VC_LINES}"
  python3 - "$OUT_DIR/11a_vision_cache.json" "$V_RES" "$SWS_CNT" "$VC_LINES" <<'PY'
import json, sys
out, res, sws, vc = sys.argv[1:]
d = json.loads(res)
d["swscaler_warning_lines"] = int(sws)
d["vision_cache_log_lines"] = [ln for ln in vc.splitlines() if ln.strip()]
json.dump(d, open(out, "w"), indent=2)
PY
fi

# ========================================================================= 11B
run_ab() {
  local label="$1" spec_k="$2" depth_stop="$3" depth_lag="$4" hybrid="$5" suffix="$6" env_str="$7"
  echo "=== [11B] ${label} (K=${spec_k} stop=${depth_stop} lag=${depth_lag} hyb=${hybrid} suf=${suffix} temp=$(max_temp_c)C at $(date -Is)) ==="
  wait_cool 85
  abort_if_hot
  cleanup
  local cfg="$OUT_DIR/ab_${label}.yaml"
  write_cfg "$cfg" "$spec_k" "$depth_stop" "$depth_lag" "$hybrid" "$suffix" ""
  printf '%s\n' "$env_str" > "$OUT_DIR/ab_${label}.env"
  if ! start_srv "$cfg" "$env_str"; then
    echo "WARN: ${label} failed to start" >&2
    docker logs --tail 100 "$CNAME" > "$OUT_DIR/ab_${label}.err.txt" 2>&1 || true
    cleanup
    return 0
  fi
  docker logs "$CNAME" 2>&1 | grep -i -E "min_p|ar instance:|already held|activation arena|VRAM budget|experts |kv cache|prefill staging|arena:|cpu tail|settled|draft|lends |warn|error" > "$OUT_DIR/ab_${label}.startup.txt" || true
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
  docker stop -t 15 "$CNAME" >/dev/null 2>&1 || true
  docker logs "$CNAME" 2>&1 | grep -i -E "coded form|cpu tail:|mover:|draft depth adaptive|timeout|vision cache|warn|error" >> "$OUT_DIR/ab_${label}.startup.txt" || true
  cleanup
}

if [[ "${V22_SKIP_AB:-0}" != "1" ]]; then
  run_ab "v22_base" 3 0.85 1 on off "$BASE_ENV -e RADIANCE_CPU_TAIL_THREADS=23 -e RADIANCE_CPU_TAIL_PREFILL_MAX=256 -e RADIANCE_CPU_TAIL_PREFILL_MAX_EXPERT_ROWS=0"
  run_ab "v22_pm8"  3 0.85 1 on off "$BASE_ENV -e RADIANCE_CPU_TAIL_THREADS=23 -e RADIANCE_CPU_TAIL_PREFILL_MAX=2048 -e RADIANCE_CPU_TAIL_PREFILL_MAX_EXPERT_ROWS=8"
  run_ab "v22_pm16" 3 0.85 1 on off "$BASE_ENV -e RADIANCE_CPU_TAIL_THREADS=23 -e RADIANCE_CPU_TAIL_PREFILL_MAX=2048 -e RADIANCE_CPU_TAIL_PREFILL_MAX_EXPERT_ROWS=16"

  BEST_PM="$(python3 - "$OUT_DIR" <<'PY'
import json, os, sys
d = sys.argv[1]
cands = [("0", "v22_base"), ("8", "v22_pm8"), ("16", "v22_pm16")]
base_j = json.load(open(os.path.join(d, "ab_v22_base.json")))
best = ("0", base_j["p_1k7"]["ttft_s"] + base_j["p_2k5"]["ttft_s"])
for pm, lbl in cands[1:]:
    p = os.path.join(d, f"ab_{lbl}.json")
    if not os.path.exists(p): continue
    j = json.load(open(p))
    # Do not accept a >3% decode regression for PM selection.
    if j["dec_med_tok_s"] < base_j["dec_med_tok_s"] * 0.97:
        continue
    score = j["p_1k7"]["ttft_s"] + j["p_2k5"]["ttft_s"]
    if score < best[1]:
        best = (pm, score)
print(best[0])
PY
)"
  PM_PMAX="256"; if [[ "$BEST_PM" != "0" ]]; then PM_PMAX="2048"; fi
  echo "[11B] Selected BEST_PM=${BEST_PM} (PREFILL_MAX=${PM_PMAX})"

  run_ab "v22_t22" 3 0.85 1 on off "$BASE_ENV -e RADIANCE_CPU_TAIL_THREADS=22 -e RADIANCE_CPU_TAIL_PREFILL_MAX=${PM_PMAX} -e RADIANCE_CPU_TAIL_PREFILL_MAX_EXPERT_ROWS=${BEST_PM}"

  BEST_T="$(python3 - "$OUT_DIR" "$BEST_PM" <<'PY'
import json, os, sys
d, pm = sys.argv[1], sys.argv[2]
lbl23 = {"0": "v22_base", "8": "v22_pm8", "16": "v22_pm16"}[pm]
j23 = json.load(open(os.path.join(d, f"ab_{lbl23}.json")))
p22 = os.path.join(d, "ab_v22_t22.json")
if os.path.exists(p22):
    j22 = json.load(open(p22))
    if j22["dec_med_tok_s"] > j23["dec_med_tok_s"] * 1.005:
        print("22"); sys.exit(0)
print("23")
PY
)"
  echo "[11B] Selected BEST_T=${BEST_T}"
  BEST_ENV="$BASE_ENV -e RADIANCE_CPU_TAIL_THREADS=${BEST_T} -e RADIANCE_CPU_TAIL_PREFILL_MAX=${PM_PMAX} -e RADIANCE_CPU_TAIL_PREFILL_MAX_EXPERT_ROWS=${BEST_PM}"

  run_ab "v22_k4_s85" 4 0.85 1 on off "$BEST_ENV"

  BEST_K="$(python3 - "$OUT_DIR" "$BEST_PM" "$BEST_T" <<'PY'
import json, os, sys
d, pm, t = sys.argv[1], sys.argv[2], sys.argv[3]
lbl3 = "v22_t22" if t == "22" else {"0": "v22_base", "8": "v22_pm8", "16": "v22_pm16"}[pm]
j3 = json.load(open(os.path.join(d, f"ab_{lbl3}.json")))
pk4 = os.path.join(d, "ab_v22_k4_s85.json")
if os.path.exists(pk4):
    j4 = json.load(open(pk4))
    if j4["dec_med_tok_s"] > j3["dec_med_tok_s"]:
        print("4"); sys.exit(0)
print("3")
PY
)"
  echo "[11B] Selected BEST_K=${BEST_K}"

  run_ab "v22_hyb_off" "$BEST_K" 0.85 1 off off "$BEST_ENV"
  run_ab "v22_suf_on"  "$BEST_K" 0.85 1 on  on  "$BEST_ENV"
  run_ab "v22_lag0"    "$BEST_K" 0.85 0 on  off "$BEST_ENV"

  echo "=== [11B SUMMARY] ==="
  python3 - "$OUT_DIR" <<'PY'
import glob, json, os, re, sys
d = sys.argv[1]
print(f"{'label':<14} {'d_med':>6} {'d_avg':>6} {'p1k7':>6} {'1k7s':>5} {'p2k5':>6} {'2k5s':>5} {'p33k':>6} {'33kd':>5} {'exp':>9} {'ct_r0':>7} {'ct_r1':>7} {'dr/r':>5} {'maxT':>9}")
for p in sorted(glob.glob(os.path.join(d, "ab_*.json"))):
    j = json.load(open(p))
    sp = p.replace(".json", ".startup.txt")
    txt = open(sp).read() if os.path.exists(sp) else ""
    exp = re.search(r"experts\s+([0-9.]+ [KMGT]?iB)", txt)
    r0 = re.search(r"rank 0: cpu tail: \d+ layers, .*?([0-9.]+) us a layer", txt)
    r1 = re.search(r"rank 1: cpu tail: \d+ layers, .*?([0-9.]+) us a layer", txt)
    dr = re.findall(r"draft depth adaptive \(final\): \d+ drafting step\(s\), drafts/row ([0-9.]+)", txt)
    print(f"{j['label']:<14} {j['dec_med_tok_s']:>6.2f} {j['dec_avg_tok_s']:>6.2f} {j['p_1k7']['prefill_tok_s']:>6.1f} {j['p_1k7']['ttft_s']:>5.2f} {j['p_2k5']['prefill_tok_s']:>6.1f} {j['p_2k5']['ttft_s']:>5.2f} {j['p_33k']['prefill_tok_s']:>6.1f} {j['p_33k']['decode_tok_s']:>5.2f} {(exp.group(1) if exp else '-'):>9} {(r0.group(1) if r0 else '-'):>7} {(r1.group(1) if r1 else '-'):>7} {(dr[-1] if dr else '-'):>5} {str(j['p_33k']['max_temp_c']):>9}")
PY
fi

# ========================================================================= 11B-warm
run_warm_bench() {
  local tag="$1" spec_k="$2" depth_stop="$3" depth_lag="$4" hybrid="$5" suffix="$6" env_str="$7"
  echo "=== [11B-warm] ${tag} (K=${spec_k} lag=${depth_lag} hyb=${hybrid} suf=${suffix} temp=$(max_temp_c)C at $(date -Is)) ==="
  wait_cool 80
  abort_if_hot
  cleanup
  local cfg="$OUT_DIR/warm_${tag}.yaml"
  write_cfg "$cfg" "$spec_k" "$depth_stop" "$depth_lag" "$hybrid" "$suffix" ""
  start_srv "$cfg" "$env_str"
  python3 "$REPO/scripts/bench_nemochonk.py" --base "$BASE" --model "$MODEL_ID" --cells warm --out "$OUT_DIR/warm_${tag}.json"
  docker stop -t 15 "$CNAME" >/dev/null 2>&1 || true
  docker logs "$CNAME" 2>&1 | grep -i -E "min_p|ar instance:|already held|activation arena|VRAM budget|experts |lends |arena:|cpu tail:|draft depth adaptive|timeout|warn|error" > "$OUT_DIR/warm_${tag}.log.txt" || true
  cleanup
}

if [[ "${V22_SKIP_WARM:-0}" != "1" ]]; then
  # Pick v22_base + top K=3 arm (if distinct) + top K=4 (or #2 overall) arm.
  read -r TOP_K3 TOP_K4 < <(python3 - "$OUT_DIR" <<'PY'
import glob, json, os, re, sys
d = sys.argv[1]
items = []
for p in sorted(glob.glob(os.path.join(d, "ab_*.json"))):
    j = json.load(open(p))
    lbl = j["label"]
    cfgp = os.path.join(d, f"ab_{lbl}.yaml")
    k = 3
    if os.path.exists(cfgp):
        m = re.search(r"num-speculative-tokens:\s*(\d+)", open(cfgp).read())
        if m: k = int(m.group(1))
    items.append((lbl, j["dec_med_tok_s"], k))
k3 = [x for x in items if x[2] == 3]
k4 = [x for x in items if x[2] >= 4]
best_k3 = max(k3, key=lambda x: x[1])[0] if k3 else "v22_base"
best_k4 = max(k4, key=lambda x: x[1])[0] if k4 else ""
if not best_k4:
    rest = [x for x in sorted(items, key=lambda x: -x[1]) if x[0] not in ("v22_base", best_k3)]
    best_k4 = rest[0][0] if rest else ""
print(best_k3, best_k4)
PY
)
  echo "[11B-warm] Running warm bench on: v22_base ${TOP_K3} ${TOP_K4}"
  # Save selected params into JSON for easy lookup
  BASE_K3_ENV="$BASE_ENV -e RADIANCE_CPU_TAIL_THREADS=23 -e RADIANCE_CPU_TAIL_PREFILL_MAX=256 -e RADIANCE_CPU_TAIL_PREFILL_MAX_EXPERT_ROWS=0"
  run_warm_bench "v22_base" 3 0.85 1 on off "$BASE_K3_ENV"

  run_warm_for_label() {
    local lbl="$1"
    local cfg="$OUT_DIR/ab_${lbl}.yaml"
    local envf="$OUT_DIR/ab_${lbl}.env"
    [[ -f "$cfg" && -f "$envf" ]] || return 0
    local sk sl sh ss env_str
    sk="$(awk '/num-speculative-tokens:/{print $2}' "$cfg")"
    sl="$(awk '/draft-depth-lag:/{print $2}' "$cfg")"
    sh="$(awk -F'"' '/draft-hybrid:/{print $2}' "$cfg")"
    ss="$(awk -F'"' '/draft-suffix:/{print $2}' "$cfg")"
    env_str="$(cat "$envf")"
    run_warm_bench "$lbl" "$sk" 0.85 "$sl" "$sh" "$ss" "$env_str"
  }

  if [[ "$TOP_K3" != "v22_base" ]]; then
    run_warm_for_label "$TOP_K3"
  fi
  if [[ -n "$TOP_K4" && "$TOP_K4" != "v22_base" && "$TOP_K4" != "$TOP_K3" ]]; then
    run_warm_for_label "$TOP_K4"
  fi
fi

echo "=== WINDOW 11A+11B COMPLETE (${OUT_DIR}) at $(date -Is) ==="
