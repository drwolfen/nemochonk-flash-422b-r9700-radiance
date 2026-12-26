#!/usr/bin/env bash
set -euo pipefail

# v2.3.0-p1 GPU Window #12A + #12B:
#   12A.1: VRAM ledger check on nemochonk-radiance:v230-p1 (ckpt_stage, total_slots, tail snapshot log)
#   12A.2: CPU_TAIL_CHECK=1 at T=1806, T=2846, T=3500 with PREFILL_MAX=4096 (PM=16 & PM=24)
#   12A.3: In-step checkpoint dead-zone & greedy identity proof (~50,939 tok prompt + +128 tok continuation)
#   12B.1: Tail-prefill A/B matrix (T=1806, 2846, 3200, 4000, P33K, warm decode 128t x 3):
#          PM=16, PM=20, PM=24, PM=32, WIDE_R=0 isolation on winner, PF_MODE=1 & 2 on winner
#   12B.2: Track 4 hesitation A/B (H0 vs H1) using verify_nemochonk_quality.py

REPO="/mnt/fast-storage/nemochonk-radiance"
MODELS="/mnt/fast-storage/NemoChonk-Flash-422B-Derisked-rad"
OUT_DIR="${V23_OUT_DIR:-$REPO/docs/v2_3_p1}"
IMG="${V23_IMG:-nemochonk-radiance:v230-p1}"
CNAME="nemochonk-bench-v23p1"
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
    echo "[v23p1] cooling: max_temp=${t}C > ${target}C; sleeping 5s"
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
      echo "[v23p1] server ready after ${elapsed}s"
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
  local pcache_save="${3:-}"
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
    prefix-resume: nearest${pcache_line}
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

BASE_ENV="-e GPU_MAX_HW_QUEUES=1 -e RADIANCE_DUAL_NUMA_POOL=1 -e RADIANCE_PLE_NUMA_THP=1 -e RADIANCE_CPU_TAIL=1 -e RADIANCE_CPU_TAIL_THREADS=23 -e RADIANCE_CPU_TAIL_PF=2 -e RADIANCE_CPU_TAIL_PREFILL_MAX=4096 -e RADIANCE_HOST_WAIT_SPIN_US=150 -e RADIANCE_KFD_PREFLIGHT=1 -e RADIANCE_MOVER_DEFER_BUSY=1 -e RADIANCE_MOVER_SKIP_STAGED=1 -e RADIANCE_DRY_GEN_ONLY=1 -e RADIANCE_DRY_RESET_ON_THINK_CLOSE=1 -e RADIANCE_DRY_SKIP_CONSTRAINED=1 -e RADIANCE_DRY_SKIP_THINK=1 -e RADIANCE_THINK_FREEZE_BREAKER=1 -e RADIANCE_THINK_SOFT_CLOSE_FRAC=0.70 -e RADIANCE_RECOVER_UNCLOSED_THINK_JSON=1 -e RADIANCE_SPEC_RECOVERY_V2=1 -e RADIANCE_ADAPTIVE_COST_RESCALE=1 -e RADIANCE_SPEC_QUAD_PRIOR=1 -e RADIANCE_SUFFIX_GATE_V2=1 -e RADIANCE_SAM_PROGRESSION=1 -e RADIANCE_DRAFT_RESIDENCY_MULT=3.0 -e RADIANCE_PREFILL_STAGE_MIN_ROWS=4097 -e RADIANCE_ML5_MOE_PASS_ROWS=4096 -e RADIANCE_ML5_DENSE_PASS_ROWS=4096 -e RADIANCE_ML5_SHEXP_PASS_ROWS=4096 -e RADIANCE_ML5_SHEXP_OVERLAP=1 -e RADIANCE_ARENA_HOLD_MS=50 -e RADIANCE_STAGER_MAX_FRAC=85 -e RADIANCE_MOE_SHORT_K_WIDE_N=1024 -e RADIANCE_MOE_RUN_K3584=1 -e RADIANCE_MOE_RUN_K3584_MAX_T=32 -e RADIANCE_GDP_CHUNK_SCRATCH_MAX_M=4096 -e RADIANCE_CPUTAIL_WROWS4_MAX_NG=128 -e RADIANCE_CPU_TAIL_GPU_SHARE=1 -e RADIANCE_CPU_TAIL_GPU_MIN_HOST=5 -e RADIANCE_CPUTAIL_DN_CHUNK=32"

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

probe_12b() {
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
            print(f"[12B] {label}: pause {t}C >= 98C before {stage} ({i+1}/6)", flush=True)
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
check_thermal("p1k8")
unit = "alpha beta gamma delta epsilon zeta eta theta "
p1k8 = run_call(f"NONCE-{label}-1K8-{time.time_ns()} " + (unit * 195) + " Summarize in one short sentence.", 32, 0.2)
check_thermal("p2k8")
p2k8 = run_call(f"NONCE-{label}-2K8-{time.time_ns()} " + (unit * 310) + " Summarize in one short sentence.", 32, 0.2)
check_thermal("p3k2")
p3k2 = run_call(f"NONCE-{label}-3K2-{time.time_ns()} " + (unit * 352) + " Summarize in one short sentence.", 32, 0.2)
check_thermal("p4k0")
p4k0 = run_call(f"NONCE-{label}-4K0-{time.time_ns()} " + (unit * 442) + " Summarize in one short sentence.", 32, 0.2)
check_thermal("p33k")
p33k = run_call(f"NONCE-{label}-33K-{time.time_ns()} " + (unit * 3800) + " Summarize in one short sentence.", 64, 0.2)
decs = sorted([d1["decode_tok_s"], d2["decode_tok_s"], d3["decode_tok_s"]])
res = {
    "label": label, "dec_med_tok_s": decs[1], "dec_avg_tok_s": round(sum(decs)/3.0, 2),
    "d1": d1, "d2": d2, "d3": d3,
    "p_1k8": p1k8, "p_2k8": p2k8, "p_3k2": p3k2, "p_4k0": p4k0, "p_33k": p33k,
}
json.dump(res, open(outp, "w"), indent=2)
print(f"[12B] {label}: dec_med={res['dec_med_tok_s']} avg={res['dec_avg_tok_s']} | p1k8={p1k8['prefill_tok_s']}({p1k8['prompt_tokens']}t,{p1k8['ttft_s']}s) p2k8={p2k8['prefill_tok_s']}({p2k8['prompt_tokens']}t,{p2k8['ttft_s']}s) p3k2={p3k2['prefill_tok_s']}({p3k2['prompt_tokens']}t,{p3k2['ttft_s']}s) p4k0={p4k0['prefill_tok_s']}({p4k0['prompt_tokens']}t,{p4k0['ttft_s']}s) | p33k={p33k['prefill_tok_s']}({p33k['ttft_s']}s) | maxT={p33k['max_temp_c']}", flush=True)
PY
}

MODE="${1:-all}"

if [[ "$MODE" == "12a" || "$MODE" == "all" ]]; then
  echo "=== [12A.1+12A.2] CPU_TAIL_CHECK=1 (PM=16 & PM=24) + VRAM Ledger ==="
  for PM in 16 24; do
    wait_cool 80; abort_if_hot
    CFG="$OUT_DIR/12a_check_pm${PM}.yaml"
    write_cfg "$CFG" "on" ""
    start_srv "$CFG" "$BASE_ENV -e RADIANCE_CPU_TAIL_CHECK=1 -e RADIANCE_CPU_TAIL_PREFILL_MAX_EXPERT_ROWS=${PM}"
    python3 - "$BASE" "$MODEL_ID" "$PM" <<'PY'
import json, sys, time, urllib.request
base, model, pm = sys.argv[1], sys.argv[2], sys.argv[3]
unit = "alpha beta gamma delta epsilon zeta eta theta "
for tag, reps in (("1806", 222), ("2846", 352), ("3500", 434)):
    prompt = f"CHECK-PM{pm}-{tag}-{time.time_ns()} " + (unit * reps) + " Reply OK."
    body = json.dumps({"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": 16, "temperature": 0.0}).encode()
    req = urllib.request.Request(f"{base}/v1/chat/completions", data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=360) as r:
        obj = json.loads(r.read().decode())
    u = obj.get("usage", {})
    print(f"[12A CHECK PM={pm}] tag={tag} prompt_tokens={u.get('prompt_tokens')} finish={obj['choices'][0].get('finish_reason')}", flush=True)
PY
    stop_srv_log "$OUT_DIR/12a_cputail_check_pm${PM}.txt"
    grep -E "tail snapshot|ckpt_stage|slot|lend|cpu tail:" "$OUT_DIR/12a_cputail_check_pm${PM}.txt" | tail -n 30 || true
  done

  echo "=== [12A.3] In-step checkpoint dead-zone & greedy identity proof ==="
  wait_cool 80; abort_if_hot
  CFG_ON="$OUT_DIR/12a_ckpt_on.yaml"
  write_cfg "$CFG_ON" "on" ""
  start_srv "$CFG_ON" "$BASE_ENV -e RADIANCE_CPU_TAIL_PREFILL_MAX_EXPERT_ROWS=16"
  python3 - "$BASE" "$MODEL_ID" "$OUT_DIR/12a_ckpt_proof_on.json" <<'PY'
import json, sys, time, urllib.request
base, model, outp = sys.argv[1], sys.argv[2], sys.argv[3]
# Build ~50,939 token prompt (~1,787 past 49,152 = 3*16384 dead zone)
block = "The quick brown fox jumps over the lazy dog while PCIe DMA transfers model weights. "
# ~16 tok/sentence; 3180 reps ~= 50,900 tok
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
print(f"[12A CKPT ON] cold pt={cold['usage'].get('prompt_tokens')} cached={cold['usage'].get('prompt_tokens_details',{}).get('cached_tokens',0)} dt={cold['dt_s']}s")
print(f"[12A CKPT ON] warm pt={warm['usage'].get('prompt_tokens')} cached={warm['usage'].get('prompt_tokens_details',{}).get('cached_tokens',0)} dt={warm['dt_s']}s")
PY
  stop_srv_log "$OUT_DIR/12a_ckpt_on_log.txt"
  grep -E "tail snapshot|checkpoint|ckpt|snap|cached" "$OUT_DIR/12a_ckpt_on_log.txt" | tail -n 30 || true

  wait_cool 80; abort_if_hot
  CFG_OFF="$OUT_DIR/12a_ckpt_off.yaml"
  write_cfg "$CFG_OFF" "off" ""
  start_srv "$CFG_OFF" "$BASE_ENV -e RADIANCE_CPU_TAIL_PREFILL_MAX_EXPERT_ROWS=16"
  python3 - "$BASE" "$MODEL_ID" "$OUT_DIR/12a_ckpt_proof_on.json" "$OUT_DIR/12a_ckpt_proof_ctrl.json" <<'PY'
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
print(f"[12A CKPT CTRL] pt={ctrl['usage'].get('prompt_tokens')} dt={ctrl['dt_s']}s | greedy_identical={same}")
if not same:
    print("  ON  content:", repr(on_res["warm"]["content"][:200]))
    print("  CTRL content:", repr(ctrl["content"][:200]))
PY
  stop_srv_log "$OUT_DIR/12a_ckpt_off_log.txt"
fi

if [[ "$MODE" == "12b" || "$MODE" == "all" ]]; then
  echo "=== [12B.1] Controlled A/B Matrix ==="
  CFG="$OUT_DIR/12b_cfg.yaml"
  write_cfg "$CFG" "on" ""
  for PM in 16 20 24 32; do
    wait_cool 80; abort_if_hot
    start_srv "$CFG" "$BASE_ENV -e RADIANCE_CPU_TAIL_PREFILL_MAX_EXPERT_ROWS=${PM} -e RADIANCE_CPUTAIL_WIDE_R=1 -e RADIANCE_CPUTAIL_PF_MODE=0"
    probe_12b "pm${PM}_wr1_pf0"
    stop_srv_log "$OUT_DIR/ab_pm${PM}_wr1_pf0.startup.txt"
  done
  # Pick winning PM by average of tail-prefill tok/s across 1k8, 2k8, 3k2, 4k0
  WIN_PM="$(python3 - "$OUT_DIR" <<'PY'
import json, sys
out = sys.argv[1]
best = None
for pm in (16, 20, 24, 32):
    d = json.load(open(f"{out}/ab_pm{pm}_wr1_pf0.json"))
    score = (d["p_1k8"]["prefill_tok_s"] + d["p_2k8"]["prefill_tok_s"] + d["p_3k2"]["prefill_tok_s"] + d["p_4k0"]["prefill_tok_s"]) / 4.0
    if best is None or score > best[0]:
        best = (score, pm)
print(best[1])
PY
)"
  echo "[12B] WIN_PM=${WIN_PM}"
  echo "$WIN_PM" > "$OUT_DIR/win_pm.txt"

  # Isolation cell: WIDE_R=0 at winning PM
  wait_cool 80; abort_if_hot
  start_srv "$CFG" "$BASE_ENV -e RADIANCE_CPU_TAIL_PREFILL_MAX_EXPERT_ROWS=${WIN_PM} -e RADIANCE_CPUTAIL_WIDE_R=0 -e RADIANCE_CPUTAIL_PF_MODE=0"
  probe_12b "pm${WIN_PM}_wr0_pf0"
  stop_srv_log "$OUT_DIR/ab_pm${WIN_PM}_wr0_pf0.startup.txt"

  # Decode prefetch A/B: PF_MODE=1 & 2 at winning PM
  for PFM in 1 2; do
    wait_cool 80; abort_if_hot
    start_srv "$CFG" "$BASE_ENV -e RADIANCE_CPU_TAIL_PREFILL_MAX_EXPERT_ROWS=${WIN_PM} -e RADIANCE_CPUTAIL_WIDE_R=1 -e RADIANCE_CPUTAIL_PF_MODE=${PFM}"
    probe_12b "pm${WIN_PM}_wr1_pf${PFM}"
    stop_srv_log "$OUT_DIR/ab_pm${WIN_PM}_wr1_pf${PFM}.startup.txt"
  done

  echo "=== [12B.2] Track 4 Hesitation A/B (H0 vs H1) ==="
  wait_cool 80; abort_if_hot
  start_srv "$CFG" "$BASE_ENV -e RADIANCE_CPU_TAIL_PREFILL_MAX_EXPERT_ROWS=${WIN_PM} -e RADIANCE_CPUTAIL_WIDE_R=1 -e RADIANCE_CPUTAIL_PF_MODE=0 -e RADIANCE_THINK_HESITATION_MAX_NGRAM_REPEAT=0 -e RADIANCE_THINK_SOFT_CLOSE_FRAC=0.70 -e RADIANCE_PEN_SKIP_THINK=0"
  python3 "$REPO/scripts/verify_nemochonk_quality.py" --base "$BASE" --model "$MODEL_ID" --reasoning-effort high --out "$OUT_DIR/ab_hes_h0.json" || true
  stop_srv_log "$OUT_DIR/ab_hes_h0.startup.txt"

  wait_cool 80; abort_if_hot
  start_srv "$CFG" "$BASE_ENV -e RADIANCE_CPU_TAIL_PREFILL_MAX_EXPERT_ROWS=${WIN_PM} -e RADIANCE_CPUTAIL_WIDE_R=1 -e RADIANCE_CPUTAIL_PF_MODE=0 -e RADIANCE_THINK_HESITATION_MAX_NGRAM_REPEAT=3 -e RADIANCE_THINK_HESITATION_MIN_TOK=384 -e RADIANCE_THINK_SOFT_CLOSE_FRAC=0.65 -e RADIANCE_PEN_SKIP_THINK=1"
  python3 "$REPO/scripts/verify_nemochonk_quality.py" --base "$BASE" --model "$MODEL_ID" --reasoning-effort high --out "$OUT_DIR/ab_hes_h1.json" || true
  stop_srv_log "$OUT_DIR/ab_hes_h1.startup.txt"
fi
echo "=== [v23p1 $MODE DONE at $(date -Is)] ==="
