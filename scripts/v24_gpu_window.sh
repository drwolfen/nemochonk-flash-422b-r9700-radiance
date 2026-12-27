#!/usr/bin/env bash
set -euo pipefail

# v2.4.0-p1 GPU Window #13A + #13B:
#   13A.1: Full r4d_selftest on nemochonk-radiance:v240-p1
#   13A.2: CPU_TAIL_CHECK=1 at T=4, 512, 1806, 3500, 7000 + VRAM ledger vs v2.3.0
#   13A.3: Chunked GDP (PASS_ROWS=4096) + ck_split dead-zone greedy identity proof
#   13B:   12-arm controlled A/B isolation matrix (decode + Hermes 512..8K..33K prefill ladder)

REPO="/mnt/fast-storage/nemochonk-radiance"
MODELS="/mnt/fast-storage/NemoChonk-Flash-422B-Derisked-rad"
OUT_DIR="${V24_OUT_DIR:-$REPO/docs/v2_4_p1}"
IMG="${V24_IMG:-nemochonk-radiance:v240-p1}"
CNAME="nemochonk-bench-v24p1"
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
  for _ in $(seq 1 60); do
    local t
    t="$(max_temp_c)"
    if (( t <= target )); then return 0; fi
    echo "[v24p1] cooling: max_temp=${t}C > ${target}C; sleeping 5s"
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
      echo "[v24p1] server ready after ${elapsed}s"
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
  local tail_snap="${2:-on}"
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
    prefill-tail-snapshot: "${tail_snap}"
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

COMMON_ENV="-e GPU_MAX_HW_QUEUES=1 -e RADIANCE_DUAL_NUMA_POOL=1 -e RADIANCE_PLE_NUMA_THP=1 -e RADIANCE_CPU_TAIL=1 -e RADIANCE_CPU_TAIL_THREADS=23 -e RADIANCE_CPU_TAIL_PF=2 -e RADIANCE_HOST_WAIT_SPIN_US=150 -e RADIANCE_KFD_PREFLIGHT=1 -e RADIANCE_MOVER_DEFER_BUSY=1 -e RADIANCE_MOVER_SKIP_STAGED=1 -e RADIANCE_DRY_GEN_ONLY=1 -e RADIANCE_DRY_RESET_ON_THINK_CLOSE=1 -e RADIANCE_DRY_SKIP_CONSTRAINED=1 -e RADIANCE_DRY_SKIP_THINK=1 -e RADIANCE_THINK_FREEZE_BREAKER=1 -e RADIANCE_THINK_SOFT_CLOSE_FRAC=0.70 -e RADIANCE_RECOVER_UNCLOSED_THINK_JSON=1 -e RADIANCE_SPEC_RECOVERY_V2=1 -e RADIANCE_ADAPTIVE_COST_RESCALE=1 -e RADIANCE_SPEC_QUAD_PRIOR=1 -e RADIANCE_SUFFIX_GATE_V2=1 -e RADIANCE_SAM_PROGRESSION=1 -e RADIANCE_DRAFT_RESIDENCY_MULT=3.0 -e RADIANCE_ARENA_HOLD_MS=50 -e RADIANCE_STAGER_MAX_FRAC=85 -e RADIANCE_MOE_SHORT_K_WIDE_N=1024 -e RADIANCE_GDP_CHUNK_SCRATCH_MAX_M=4096 -e RADIANCE_CPUTAIL_WROWS4_MAX_NG=128 -e RADIANCE_CPU_TAIL_GPU_SHARE=1 -e RADIANCE_CPU_TAIL_GPU_MIN_HOST=5 -e RADIANCE_CPUTAIL_DN_CHUNK=32"

V23_COMPAT_ENV="${COMMON_ENV} -e RADIANCE_CPU_TAIL_BALANCE=0 -e RADIANCE_CPU_TAIL_PREFILL_MAX=4096 -e RADIANCE_CPU_TAIL_PREFILL_MAX_EXPERT_ROWS=24 -e RADIANCE_CPUTAIL_WIDE_R=1 -e RADIANCE_CPUTAIL_PF_MODE=0 -e RADIANCE_PREFILL_STAGE_MIN_ROWS=4097 -e RADIANCE_ML5_MOE_PASS_ROWS=4096 -e RADIANCE_ML5_DENSE_PASS_ROWS=4096 -e RADIANCE_ML5_SHEXP_PASS_ROWS=4096 -e RADIANCE_ML5_GDP_PASS_ROWS=32768 -e RADIANCE_ML5_SHEXP_OVERLAP=1 -e RADIANCE_ML5_EARLY_ROUTED_PREP=0 -e RADIANCE_MOE_RUN_K3584=1 -e RADIANCE_MOE_RUN_K3584_MAX_T=32 -e RADIANCE_MOE_RUN_GU_K1536=0 -e RADIANCE_GEMM_I8A8_WIDE_OPT=0 -e RADIANCE_AR_WRES_REG_MAX_N=4096 -e RADIANCE_ARENA_MIN_LEVEL=256 -e RADIANCE_MM_PLANE_MAX_ROWS=32768 -e RADIANCE_HEAT_DRAFT_MULT=1.0"

V24_BASE_ENV="${COMMON_ENV} -e RADIANCE_CPU_TAIL_BALANCE=1 -e RADIANCE_CPUTAIL_WIDE_R=1 -e RADIANCE_CPUTAIL_PF_MODE=0 -e RADIANCE_ML5_GDP_PASS_ROWS=4096 -e RADIANCE_ML5_SHEXP_OVERLAP=2 -e RADIANCE_ML5_EARLY_ROUTED_PREP=1 -e RADIANCE_MOE_RUN_K3584=1 -e RADIANCE_MOE_RUN_K3584_MAX_T=80 -e RADIANCE_MOE_RUN_GU_K1536=1 -e RADIANCE_GEMM_I8A8_WIDE_OPT=1 -e RADIANCE_AR_WRES_REG_MAX_N=8192 -e RADIANCE_ARENA_MIN_LEVEL=64 -e RADIANCE_MM_PLANE_MAX_ROWS=4096 -e RADIANCE_HEAT_DRAFT_MULT=3.0"

WIN_4K="-e RADIANCE_CPU_TAIL_PREFILL_MAX=4096 -e RADIANCE_PREFILL_STAGE_MIN_ROWS=4097 -e RADIANCE_ML5_MOE_PASS_ROWS=4096 -e RADIANCE_ML5_DENSE_PASS_ROWS=4096 -e RADIANCE_ML5_SHEXP_PASS_ROWS=4096"
WIN_8K="-e RADIANCE_CPU_TAIL_PREFILL_MAX=8192 -e RADIANCE_PREFILL_STAGE_MIN_ROWS=8193 -e RADIANCE_ML5_MOE_PASS_ROWS=8192 -e RADIANCE_ML5_DENSE_PASS_ROWS=8192 -e RADIANCE_ML5_SHEXP_PASS_ROWS=8192"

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

stop_srv_log() {
  local out_log="$1"
  docker stop -t 60 "$CNAME" >/dev/null 2>&1 || true
  docker logs "$CNAME" > "$out_log" 2>&1 || true
  cleanup
}

probe_13b() {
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
        print(f"ABORT: thermal limit ({t}C >= 108C) before {stage}", flush=True)
        sys.exit(99)
    if t >= 98:
        for i in range(6):
            print(f"[13B] {label}: pause {t}C >= 98C before {stage} ({i+1}/6)", flush=True)
            time.sleep(15)
            t = max_temp_c()
            if t >= 108: sys.exit(99)
            if t <= 88: return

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
                row.append((pw, tc))
            except Exception: pass
        if row: samples.append(row)
        time.sleep(0.5)

def run_call(prompt, max_tok, temp=0.2):
    samples.clear(); stop.clear()
    th = threading.Thread(target=sampler, daemon=True); th.start()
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
    max_t = [max(s[i][1] for s in samples) for i in range(2)] if samples else []
    avg_w = [round(sum(s[i][0] for s in samples)/max(1,len(samples)), 1) for i in range(2)] if samples else []
    return {
        "prompt_tokens": pt, "completion_tokens": ct, "finish_reason": finish,
        "ttft_s": round(ttft or 0, 3), "gen_s": round(gen, 3),
        "prefill_tok_s": round(pt / max(0.001, ttft or 1), 1),
        "decode_tok_s": round(ct / gen, 2),
        "avg_gpu_w": avg_w, "max_temp_c": max_t,
    }

_ = run_call("Say hi.", 16, 0.2)
dec_prompt = f"NONCE-{label}-DEC-{time.time_ns()} Write a crisp technical explanation of PCIe DMA rings and L2 cache bypass on GPUs in about 220 words."
check_thermal("d1")
d1 = run_call(dec_prompt, 128, 0.2)
d2 = run_call(dec_prompt + " Add one paragraph about speculative decoding.", 128, 0.2)
d3 = run_call(dec_prompt + " Contrast dual-lane overlap with sequential execution.", 128, 0.2)

unit = "alpha beta gamma delta epsilon zeta eta theta "
prefills = {}
for key, reps, mt in (
    ("p_512", 60, 32),
    ("p_1k0", 124, 32),
    ("p_1k8", 222, 32),
    ("p_3k2", 396, 32),
    ("p_4k0", 496, 32),
    ("p_6k0", 745, 32),
    ("p_8k0", 995, 32),
    ("p_33k", 4080, 64),
):
    check_thermal(key)
    prefills[key] = run_call(
        f"NONCE-{label}-{key}-{time.time_ns()} " + (unit * reps) + " Summarize in one short sentence.",
        mt, 0.2,
    )

decs = sorted([d1["decode_tok_s"], d2["decode_tok_s"], d3["decode_tok_s"]])
all_w = [d1["avg_gpu_w"], d2["avg_gpu_w"], d3["avg_gpu_w"]] + [v["avg_gpu_w"] for v in prefills.values() if v["avg_gpu_w"]]
all_t = [d1["max_temp_c"], d2["max_temp_c"], d3["max_temp_c"]] + [v["max_temp_c"] for v in prefills.values() if v["max_temp_c"]]
res = {
    "label": label,
    "dec_med_tok_s": decs[1],
    "dec_avg_tok_s": round(sum(decs)/3.0, 2),
    "d1": d1, "d2": d2, "d3": d3,
    "avg_gpu_w": [round(sum(x[i] for x in all_w)/max(1,len(all_w)), 1) for i in range(2)] if all_w else [],
    "max_temp_c": [max(x[i] for x in all_t) for i in range(2)] if all_t else [],
}
res.update(prefills)
json.dump(res, open(outp, "w"), indent=2)
ps = " ".join(f"{k}={prefills[k]['prefill_tok_s']}({prefills[k]['prompt_tokens']}t,{prefills[k]['ttft_s']}s)" for k in ("p_512","p_1k0","p_1k8","p_3k2","p_4k0","p_6k0","p_8k0","p_33k"))
print(f"[13B] {label}: dec_med={res['dec_med_tok_s']} avg={res['dec_avg_tok_s']} | {ps} | W={res['avg_gpu_w']} maxT={res['max_temp_c']}", flush=True)
PY
}

MODE="${1:-all}"

if [[ "$MODE" == "13a" || "$MODE" == "all" ]]; then
  echo "=== [13A.1] Targeted r4d_selftest on $IMG ==="
  wait_cool 80; abort_if_hot
  docker run --rm --device /dev/kfd --device /dev/dri "${GPU_GROUPS[@]}" \
    --security-opt seccomp=unconfined --ipc=host --ulimit memlock=-1:-1 \
    -e GPU_MAX_HW_QUEUES=1 \
    --entrypoint /opt/radiance/bin/r4d_selftest "$IMG" \
    --case moe_mxfp4_relu2_fp8,ar_wres_write_read_had_quant_i8g,ar_wres_write_read_had_quant_i8g_host,gemm_i8a8_nt_m16 \
    /opt/radiance/share/radiance/kernels/libr4d.so \
    2>&1 | tee "$OUT_DIR/13a_r4d_selftest_r2.txt"
  ST_RC=${PIPESTATUS[0]}
  echo "--- [13A.1] Highlighted new selftest cases (rc=$ST_RC) ---"
  grep -iE "ar_nc_coded|5632|relu2_fp8|router_sigmoid|gemm_i8a8|FAIL|passed|failure\(s\)|summary" "$OUT_DIR/13a_r4d_selftest_r2.txt" | tail -n 40 || true
  if (( ST_RC != 0 )) || grep -qE "^[[:space:]]+FAIL " "$OUT_DIR/13a_r4d_selftest_r2.txt"; then
    echo "ABORT: r4d_selftest failed (rc=$ST_RC)!" >&2
    exit 1
  fi

  echo "=== [13A.2] CPU_TAIL_CHECK=1 (WIN_8K) + VRAM Ledger ==="
  wait_cool 80; abort_if_hot
  CFG="$OUT_DIR/13a_check_8k.yaml"
  write_cfg "$CFG" "on"
  start_srv "$CFG" "$V24_BASE_ENV $WIN_8K -e RADIANCE_CPU_TAIL_CHECK=1"
  set +e
  python3 - "$BASE" "$MODEL_ID" <<'PY'
import json, sys, time, urllib.request
base, model = sys.argv[1], sys.argv[2]
unit = "alpha beta gamma delta epsilon zeta eta theta "
cases = [
    ("T4", "Say ok.", 32),
    ("T512", unit * 60 + " Reply OK.", 16),
    ("T1806", unit * 222 + " Reply OK.", 16),
    ("T3500", unit * 434 + " Reply OK.", 16),
    ("T7000", unit * 870 + " Reply OK.", 16),
]
for tag, text, mt in cases:
    prompt = f"CHECK-V24-{tag}-{time.time_ns()} " + text
    body = json.dumps({"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": mt, "temperature": 0.0}).encode()
    req = urllib.request.Request(f"{base}/v1/chat/completions", data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=360) as r:
        obj = json.loads(r.read().decode())
    u = obj.get("usage", {})
    print(f"[13A CHECK] {tag}: prompt_tokens={u.get('prompt_tokens')} completion_tokens={u.get('completion_tokens')} finish={obj['choices'][0].get('finish_reason')}", flush=True)
PY
  PY_RC=$?
  set -e
  stop_srv_log "$OUT_DIR/13a_cputail_check_8k.txt"
  echo "--- [13A.2] VRAM Ledger ---"
  grep -iE "already held|experts|decode_pool|arena|ckpt_stage|mm_plane|sdsa|mtp\.blk\.92|loaded in|ready in|load:|tail snapshot|balance" "$OUT_DIR/13a_cputail_check_8k.txt" | head -n 60 || true
  echo "--- [13A.2] CPU_TAIL_CHECK / Router / Warnings ---"
  grep -iE "check|mismatch|timeout|late wake|cpu tail:|router_sigmoid|no loaded library|fallback|rel l2|l2=" "$OUT_DIR/13a_cputail_check_8k.txt" | tail -n 60 || true
  if (( PY_RC != 0 )); then
    echo "ABORT: 13A.2 probe failed (rc=$PY_RC); see $OUT_DIR/13a_cputail_check_8k.txt" >&2
    exit "$PY_RC"
  fi

  echo "=== [13A.3] Chunked GDP (PASS_ROWS=4096) + ck_split dead-zone greedy identity proof ==="
  wait_cool 80; abort_if_hot
  CFG_ON="$OUT_DIR/13a_ckpt_on.yaml"
  write_cfg "$CFG_ON" "on"
  start_srv "$CFG_ON" "$V24_BASE_ENV $WIN_4K"
  python3 - "$BASE" "$MODEL_ID" "$OUT_DIR/13a_ckpt_proof_on.json" <<'PY'
import json, sys, time, urllib.request
base, model, outp = sys.argv[1], sys.argv[2], sys.argv[3]
block = "The quick brown fox jumps over the lazy dog while PCIe DMA transfers model weights. "
prefix = "CKPT-PROOF-V230 " + (" ".join(f"S{i:04d} {block}" for i in range(2540)))
def call(prompt, max_tok=32):
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tok,
        "temperature": 0.0,
        "reasoning_effort": "none",
    }).encode()
    req = urllib.request.Request(f"{base}/v1/chat/completions", data=body, headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=480) as r:
        obj = json.loads(r.read().decode())
    dt = time.time() - t0
    msg = obj["choices"][0]["message"]
    return {
        "dt_s": round(dt, 3),
        "usage": obj.get("usage", {}),
        "content": msg.get("content") or "",
        "reasoning": msg.get("reasoning_content") or "",
    }
cold = call(prefix + " Answer with the exact word DONE and a 12-word summary.", 32)
cont_prompt = prefix + " Answer with the exact word DONE and a 12-word summary. " + ("Extra note " * 20) + "Continue with 12 more words."
warm = call(cont_prompt, 32)
res = {"cold": cold, "warm": warm, "cont_prompt_len": len(cont_prompt)}
json.dump(res, open(outp, "w"), indent=2)
print(f"[13A CKPT ON] cold pt={cold['usage'].get('prompt_tokens')} cached={cold['usage'].get('prompt_tokens_details',{}).get('cached_tokens',0)} dt={cold['dt_s']}s")
print(f"[13A CKPT ON] warm pt={warm['usage'].get('prompt_tokens')} cached={warm['usage'].get('prompt_tokens_details',{}).get('cached_tokens',0)} dt={warm['dt_s']}s")
PY
  stop_srv_log "$OUT_DIR/13a_ckpt_on_log.txt"
  grep -iE "tail snapshot|checkpoint|ckpt|snap|cached" "$OUT_DIR/13a_ckpt_on_log.txt" | tail -n 30 || true

  wait_cool 80; abort_if_hot
  CFG_OFF="$OUT_DIR/13a_ckpt_off.yaml"
  write_cfg "$CFG_OFF" "off"
  start_srv "$CFG_OFF" "$V24_BASE_ENV $WIN_4K"
  python3 - "$BASE" "$MODEL_ID" "$OUT_DIR/13a_ckpt_proof_on.json" "$OUT_DIR/13a_ckpt_proof_ctrl.json" <<'PY'
import json, sys, time, urllib.request
base, model, onp, outp = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
on_res = json.load(open(onp))
block = "The quick brown fox jumps over the lazy dog while PCIe DMA transfers model weights. "
prefix = "CKPT-PROOF-V230 " + (" ".join(f"S{i:04d} {block}" for i in range(2540)))
cont_prompt = prefix + " Answer with the exact word DONE and a 12-word summary. " + ("Extra note " * 20) + "Continue with 12 more words."
body = json.dumps({
    "model": model,
    "messages": [{"role": "user", "content": cont_prompt}],
    "max_tokens": 32,
    "temperature": 0.0,
    "reasoning_effort": "none",
}).encode()
req = urllib.request.Request(f"{base}/v1/chat/completions", data=body, headers={"Content-Type": "application/json"})
t0 = time.time()
with urllib.request.urlopen(req, timeout=480) as r:
    obj = json.loads(r.read().decode())
msg = obj["choices"][0]["message"]
ctrl = {"dt_s": round(time.time() - t0, 3), "usage": obj.get("usage", {}), "content": msg.get("content") or "", "reasoning": msg.get("reasoning_content") or ""}
same = (ctrl["content"] == on_res["warm"]["content"]) and (ctrl["reasoning"] == on_res["warm"]["reasoning"])
json.dump({"ctrl": ctrl, "greedy_identical": same}, open(outp, "w"), indent=2)
print(f"[13A CKPT CTRL] pt={ctrl['usage'].get('prompt_tokens')} dt={ctrl['dt_s']}s | greedy_identical={same}")
if not same:
    print("  ON  content:", repr(on_res["warm"]["content"][:200]))
    print("  CTRL content:", repr(ctrl["content"][:200]))
PY
  stop_srv_log "$OUT_DIR/13a_ckpt_off_log.txt"
fi

if [[ "$MODE" == "13b" || "$MODE" == "all" ]]; then
  echo "=== [13B] 12-Arm Controlled A/B Matrix on $IMG ==="
  CFG="$OUT_DIR/13b_cfg.yaml"
  write_cfg "$CFG" "on"

  run_arm() {
    local label="$1" env_str="$2"
    wait_cool 80; abort_if_hot
    start_srv "$CFG" "$env_str"
    probe_13b "$label"
    stop_srv_log "$OUT_DIR/ab_${label}.startup.txt"
  }

  # 1-3: baseline + window selection
  run_arm "b0_v23compat" "$V23_COMPAT_ENV"
  run_arm "v24_p4k_erp1" "$V24_BASE_ENV $WIN_4K"
  run_arm "v24_p8k_erp1" "$V24_BASE_ENV $WIN_8K"

  WIN_WINDOW_NAME="$(python3 - "$OUT_DIR" <<'PY'
import json, sys
out = sys.argv[1]
def score(name):
    d = json.load(open(f"{out}/ab_{name}.json"))
    # Hermes weighted: ~64% decode, ~36% prefill (heavy on 512..1k8 + 3k2..8k + 33k)
    pf = (
        0.25 * d["p_512"]["prefill_tok_s"] +
        0.15 * d["p_1k0"]["prefill_tok_s"] +
        0.15 * d["p_1k8"]["prefill_tok_s"] +
        0.10 * d["p_3k2"]["prefill_tok_s"] +
        0.10 * d["p_4k0"]["prefill_tok_s"] +
        0.10 * d["p_6k0"]["prefill_tok_s"] +
        0.10 * d["p_8k0"]["prefill_tok_s"] +
        0.05 * d["p_33k"]["prefill_tok_s"]
    )
    return 0.64 * (d["dec_med_tok_s"] / 50.0) + 0.36 * (pf / 600.0)
s4 = score("v24_p4k_erp1")
s8 = score("v24_p8k_erp1")
print(f"p4k score={s4:.4f} vs p8k score={s8:.4f}", file=sys.stderr)
print("8k" if s8 >= s4 else "4k")
PY
)"
  echo "[13B] WIN_WINDOW=${WIN_WINDOW_NAME}"
  echo "$WIN_WINDOW_NAME" > "$OUT_DIR/win_window.txt"
  if [[ "$WIN_WINDOW_NAME" == "8k" ]]; then
    WIN_WINDOW="$WIN_8K"
    ERP1_LABEL="v24_p8k_erp1"
  else
    WIN_WINDOW="$WIN_4K"
    ERP1_LABEL="v24_p4k_erp1"
  fi

  # 4-5: early routed prep sweep (0 vs 1 vs 2)
  run_arm "erp0" "$V24_BASE_ENV $WIN_WINDOW -e RADIANCE_ML5_EARLY_ROUTED_PREP=0"
  run_arm "erp2" "$V24_BASE_ENV $WIN_WINDOW -e RADIANCE_ML5_EARLY_ROUTED_PREP=2"

  WIN_ERP="$(python3 - "$OUT_DIR" "$ERP1_LABEL" <<'PY'
import json, sys
out, erp1_label = sys.argv[1], sys.argv[2]
def score(name):
    d = json.load(open(f"{out}/ab_{name}.json"))
    pf = (
        0.25 * d["p_512"]["prefill_tok_s"] +
        0.15 * d["p_1k0"]["prefill_tok_s"] +
        0.15 * d["p_1k8"]["prefill_tok_s"] +
        0.10 * d["p_3k2"]["prefill_tok_s"] +
        0.10 * d["p_4k0"]["prefill_tok_s"] +
        0.10 * d["p_6k0"]["prefill_tok_s"] +
        0.10 * d["p_8k0"]["prefill_tok_s"] +
        0.05 * d["p_33k"]["prefill_tok_s"]
    )
    return 0.64 * (d["dec_med_tok_s"] / 50.0) + 0.36 * (pf / 600.0)
cands = [(score("erp0"), 0), (score(erp1_label), 1), (score("erp2"), 2)]
for s, e in cands:
    print(f"erp={e} score={s:.4f}", file=sys.stderr)
print(max(cands)[1])
PY
)"
  echo "[13B] WIN_ERP=${WIN_ERP}"
  echo "$WIN_ERP" > "$OUT_DIR/win_erp.txt"

  WBASE="$V24_BASE_ENV $WIN_WINDOW -e RADIANCE_ML5_EARLY_ROUTED_PREP=${WIN_ERP}"

  # 6-12: single-knob isolations
  run_arm "bal0_pm24" "$WBASE -e RADIANCE_CPU_TAIL_BALANCE=0 -e RADIANCE_CPU_TAIL_PREFILL_MAX_EXPERT_ROWS=24"
  run_arm "shexp1"    "$WBASE -e RADIANCE_ML5_SHEXP_OVERLAP=1"
  run_arm "nogu1536"  "$WBASE -e RADIANCE_MOE_RUN_GU_K1536=0"
  run_arm "nowideopt" "$WBASE -e RADIANCE_GEMM_I8A8_WIDE_OPT=0"
  run_arm "noar8192"  "$WBASE -e RADIANCE_AR_WRES_REG_MAX_N=4096"
  run_arm "fuseab1"   "$WBASE -e RADIANCE_CPU_TAIL_FUSE_AB=1"
  run_arm "mtpfp8kv"  "$WBASE -e RADIANCE_MTP_FP8_KV=1"

  echo "=== [13B SUMMARY TABLE] ==="
  python3 - "$OUT_DIR" <<'PY'
import json, sys, os
out = sys.argv[1]
labels = [
    "b0_v23compat", "v24_p4k_erp1", "v24_p8k_erp1", "erp0", "erp2",
    "bal0_pm24", "shexp1", "nogu1536", "nowideopt", "noar8192", "fuseab1", "mtpfp8kv",
]
hdr = f"{'label':14s} {'dMed':>6s} {'dAvg':>6s} {'p512':>6s} {'p1k0':>6s} {'p1k8':>6s} {'p3k2':>6s} {'p4k0':>6s} {'p6k0':>6s} {'p8k0':>6s} {'p33k':>6s} {'W0/W1':>11s} {'T0/T1':>7s}"
print(hdr)
print("-" * len(hdr))
for lb in labels:
    p = f"{out}/ab_{lb}.json"
    if not os.path.exists(p): continue
    d = json.load(open(p))
    w = d.get("avg_gpu_w", [0,0])
    t = d.get("max_temp_c", [0,0])
    print(f"{lb:14s} {d['dec_med_tok_s']:6.2f} {d['dec_avg_tok_s']:6.2f} "
          f"{d['p_512']['prefill_tok_s']:6.1f} {d['p_1k0']['prefill_tok_s']:6.1f} "
          f"{d['p_1k8']['prefill_tok_s']:6.1f} {d['p_3k2']['prefill_tok_s']:6.1f} "
          f"{d['p_4k0']['prefill_tok_s']:6.1f} {d['p_6k0']['prefill_tok_s']:6.1f} "
          f"{d['p_8k0']['prefill_tok_s']:6.1f} {d['p_33k']['prefill_tok_s']:6.1f} "
          f"{w[0]:5.1f}/{w[1]:5.1f} {t[0]:3d}/{t[1]:3d}")
PY
fi

echo "=== [v24p1 $MODE DONE at $(date -Is)] ==="
