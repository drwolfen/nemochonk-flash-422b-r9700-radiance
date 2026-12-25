#!/usr/bin/env bash
set -euo pipefail

# Pass 2 (v2.1.0-p2) GPU Window #10A + #10B:
#   10A.1: Full r4d_selftest (expect 0 failures across 666 rows)
#   10A.2: CPU_TAIL_CHECK=1 (share0, share1, fuse_ab1)
#   10B:   7 curated 32K A/B arms
#   10B-w: Apples-to-apples unprofiled bench_nemochonk.py --cells warm on top K=3 and top K=4 arms

REPO="/mnt/fast-storage/nemochonk-radiance"
MODELS="/mnt/fast-storage/NemoChonk-Flash-422B-Derisked-rad"
OUT_DIR="${V21_OUT_DIR:-$REPO/docs/v2_1_p2}"
IMG="${V21_IMG:-nemochonk-radiance:v210-p2}"
BUILD_IMG="${V21_BUILD_IMG:-nemochonk-build:v210-p2}"
CNAME="nemochonk-bench-v21p2"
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
    echo "[v21p2] cooling: max_temp=${t}C > ${target}C; sleeping 5s"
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
      echo "[v21p2] server ready after ${elapsed}s"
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
  local max_batch="${2:-32768}"
  local ckpt_int="${3:-16384}"
  local spec_k="${4:-3}"
  local depth_stop="${5:-0.85}"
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
    max-num-batched-tokens: ${max_batch}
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
    checkpoint-interval: ${ckpt_int}
    prefix-resume: nearest
    num-speculative-tokens: ${spec_k}
    draft-coupling: "on"
    draft-depth: adaptive
    draft-depth-stop: ${depth_stop}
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
    "p_2k5": p2k5, "p_33k": p33k,
}
json.dump(res, open(outp, "w"), indent=2)
print(f"[AB] {label}: dec_med={res['dec_med_tok_s']} avg={res['dec_avg_tok_s']} | p2k5={p2k5['prefill_tok_s']} ({p2k5['ttft_s']}s) | p33k={p33k['prefill_tok_s']} ({p33k['ttft_s']}s) p33k_dec={p33k['decode_tok_s']} | maxT={p33k['max_temp_c']}")
PY
}

run_ab() {
  local label="$1" max_batch="$2" ckpt_int="$3" spec_k="$4" depth_stop="$5" env_str="$6"
  echo "=== [10B] ${label} (batch=${max_batch} ckpt=${ckpt_int} K=${spec_k} stop=${depth_stop} temp=$(max_temp_c)C) ==="
  wait_cool 85
  abort_if_hot
  cleanup
  local cfg="$OUT_DIR/ab_${label}.yaml"
  write_cfg "$cfg" "$max_batch" "$ckpt_int" "$spec_k" "$depth_stop"
  # shellcheck disable=SC2086
  docker run -d --name "$CNAME" --network host \
    --device /dev/kfd --device /dev/dri "${GPU_GROUPS[@]}" \
    --security-opt seccomp=unconfined --ipc=host --ulimit memlock=-1:-1 --ulimit stack=67108864 \
    -v "$MODELS:/models:ro" -v "$cfg:/cfg.yaml:ro" -v "$OUT_DIR:/out" \
    $env_str "$IMG" --config /cfg.yaml >/dev/null
  if ! wait_ready; then
    echo "WARN: ${label} failed to start" >&2
    docker logs --tail 100 "$CNAME" > "$OUT_DIR/ab_${label}.err.txt" 2>&1 || true
    cleanup
    return 0
  fi
  docker logs "$CNAME" 2>&1 | grep -i -E "ar instance:|already held|activation arena|VRAM budget|experts |kv cache|prefill staging|arena:|cpu tail|settled|draft|lends |warn|error" > "$OUT_DIR/ab_${label}.startup.txt" || true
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
  docker stop -t 10 "$CNAME" >/dev/null 2>&1 || true
  docker logs "$CNAME" 2>&1 | grep -i -E "coded form|cpu tail:|mover:|draft depth adaptive|timeout|warn|error" >> "$OUT_DIR/ab_${label}.startup.txt" || true
  cleanup
}

BASE_ENV="-e RADIANCE_ML5_SHEXP_OVERLAP=1 -e RADIANCE_PREFILL_STAGE_MIN_ROWS=4097 -e RADIANCE_ML5_MOE_PASS_ROWS=4096 -e RADIANCE_STAGER_MAX_FRAC=85 -e RADIANCE_MOE_SHORT_K_WIDE_N=1024 -e RADIANCE_MOE_RUN_K3584=1 -e RADIANCE_CPUTAIL_WROWS4_MAX_NG=128 -e RADIANCE_DRAFT_RESIDENCY_MULT=3.0"

if [[ "${V21_SKIP_SELFTEST:-0}" != "1" ]]; then
  echo "=== [10A.1] Full r4d_selftest ==="
  abort_if_hot
  docker run --rm --device /dev/kfd --device /dev/dri "${GPU_GROUPS[@]}" \
    --security-opt seccomp=unconfined --ipc=host --ulimit memlock=-1:-1 \
    "$BUILD_IMG" /build/bin/r4d_selftest /build/radiance_home/kernels/libr4d.so \
    > "$OUT_DIR/10a_r4d_selftest.txt" 2>&1 \
    || { tail -n 60 "$OUT_DIR/10a_r4d_selftest.txt" >&2; echo "ABORT: full r4d_selftest failed" >&2; exit 2; }
  tail -n 15 "$OUT_DIR/10a_r4d_selftest.txt"
fi

run_cputail_check() {
  local tag="$1" extra_env="$2"
  echo "=== [10A.2] CPU_TAIL_CHECK=1 (${tag}) ==="
  wait_cool 85
  abort_if_hot
  local cfg="$OUT_DIR/10a_check_${tag}.yaml"
  write_cfg "$cfg" 32768 16384 3 0.85
  # shellcheck disable=SC2086
  docker run -d --name "$CNAME" --network host \
    --device /dev/kfd --device /dev/dri "${GPU_GROUPS[@]}" \
    --security-opt seccomp=unconfined --ipc=host --ulimit memlock=-1:-1 --ulimit stack=67108864 \
    -v "$MODELS:/models:ro" -v "$cfg:/cfg.yaml:ro" -v "$OUT_DIR:/out" \
    $BASE_ENV $extra_env -e RADIANCE_CPU_TAIL_CHECK=1 \
    "$IMG" --config /cfg.yaml >/dev/null
  wait_ready
  python3 - "$BASE" "$MODEL_ID" <<'PY'
import json, sys, urllib.request
base, model = sys.argv[1], sys.argv[2]
body = json.dumps({
    "model": model,
    "messages": [{"role": "user", "content": "Explain why 2+2=4 in two concise sentences."}],
    "max_tokens": 96, "temperature": 0.2,
}).encode()
req = urllib.request.Request(f"{base}/v1/chat/completions", data=body, headers={"Content-Type": "application/json"})
with urllib.request.urlopen(req, timeout=180) as r:
    d = json.loads(r.read().decode())
print("[10A.2] probe ok:", d["usage"])
PY
  docker stop -t 10 "$CNAME" >/dev/null 2>&1 || true
  docker logs "$CNAME" 2>&1 | grep -i -E "ar instance:|already held|activation arena|lends |VRAM budget|experts |arena:|cpu tail:|check rows|rel l2|timeout|error" > "$OUT_DIR/10a_cputail_check_${tag}.txt" || true
  cat "$OUT_DIR/10a_cputail_check_${tag}.txt"
  if grep -qiE "merge timeouts [1-9]" "$OUT_DIR/10a_cputail_check_${tag}.txt"; then
    echo "ABORT: CPU_TAIL merge timeouts > 0 in ${tag}" >&2
    cleanup
    exit 3
  fi
  cleanup
}

if [[ "${V21_SKIP_CHECK:-0}" != "1" ]]; then
  run_cputail_check "share0"   "-e RADIANCE_CPU_TAIL_GPU_SHARE=0 -e RADIANCE_CPUTAIL_DN_CHUNK=32"
  run_cputail_check "share1"   "-e RADIANCE_CPU_TAIL_GPU_SHARE=1 -e RADIANCE_CPUTAIL_DN_CHUNK=32"
  run_cputail_check "fuse_ab1" "-e RADIANCE_CPU_TAIL_GPU_SHARE=1 -e RADIANCE_CPU_TAIL_FUSE_AB=1 -e RADIANCE_CPUTAIL_DN_CHUNK=32"
fi

if [[ "${V21_SKIP_AB:-0}" != "1" ]]; then
  run_ab "p2_base"       32768 16384 3 0.85 "$BASE_ENV -e RADIANCE_CPU_TAIL_GPU_SHARE=0 -e RADIANCE_CPUTAIL_DN_CHUNK=32"
  run_ab "p2_share1"     32768 16384 3 0.85 "$BASE_ENV -e RADIANCE_CPU_TAIL_GPU_SHARE=1 -e RADIANCE_CPUTAIL_DN_CHUNK=32"
  run_ab "p2_share2"     32768 16384 3 0.85 "$BASE_ENV -e RADIANCE_CPU_TAIL_GPU_SHARE=2 -e RADIANCE_CPUTAIL_DN_CHUNK=32"
  run_ab "p2_fuse_ab1"   32768 16384 3 0.85 "$BASE_ENV -e RADIANCE_CPU_TAIL_GPU_SHARE=1 -e RADIANCE_CPU_TAIL_FUSE_AB=1 -e RADIANCE_CPUTAIL_DN_CHUNK=32"
  run_ab "p2_dn64"       32768 16384 3 0.85 "$BASE_ENV -e RADIANCE_CPU_TAIL_GPU_SHARE=1 -e RADIANCE_CPUTAIL_DN_CHUNK=64"
  run_ab "p2_k4_s85_sh1" 32768 16384 4 0.85 "$BASE_ENV -e RADIANCE_CPU_TAIL_GPU_SHARE=1 -e RADIANCE_CPUTAIL_DN_CHUNK=32"
  run_ab "p2_k4_s80_sh1" 32768 16384 4 0.80 "$BASE_ENV -e RADIANCE_CPU_TAIL_GPU_SHARE=1 -e RADIANCE_CPUTAIL_DN_CHUNK=32"

  echo "=== [10B SUMMARY] ==="
  python3 - "$OUT_DIR" <<'PY'
import glob, json, os, re, sys
d = sys.argv[1]
print(f"{'label':<18} {'d_med':>6} {'d_avg':>6} {'p2k5':>6} {'p33k':>6} {'33kd':>5} {'exp':>9} {'arena':>9} {'ct_e/L':>6} {'ct_us':>7} {'GB/s':>5} {'tok/s':>5} {'maxT':>9}")
for p in sorted(glob.glob(os.path.join(d, "ab_*.json"))):
    j = json.load(open(p))
    sp = p.replace(".json", ".startup.txt")
    txt = open(sp).read() if os.path.exists(sp) else ""
    exp = re.search(r"experts\s+([0-9.]+ [KMGT]?iB)", txt)
    ar = re.search(r"activation arena\s+([0-9.]+ [KMGT]?iB)", txt)
    ct = re.search(r"rank 0: cpu tail: \d+ layers, ([0-9.]+) experts and [0-9.]+ rows a layer, ([0-9.]+) us a layer, ([0-9.]+) GB/s", txt)
    if not ct:
        ct = re.search(r"rank 0: cpu tail: \d+ layers, ([0-9.]+) experts a layer, ([0-9.]+) us a layer", txt)
    dr = re.findall(r"draft depth adaptive \(final\): \d+ drafting step\(s\), drafts/row ([0-9.]+)", txt)
    exp_s = exp.group(1) if exp else "-"
    ar_s = ar.group(1) if ar else "-"
    ce = ct.group(1) if ct else "-"
    cu = ct.group(2) if ct else "-"
    gb = ct.group(3) if (ct and ct.lastindex and ct.lastindex >= 3) else "-"
    ds = dr[-1] if dr else "-"
    print(f"{j['label']:<18} {j['dec_med_tok_s']:>6.2f} {j['dec_avg_tok_s']:>6.2f} {j['p_2k5']['prefill_tok_s']:>6.1f} {j['p_33k']['prefill_tok_s']:>6.1f} {j['p_33k']['decode_tok_s']:>5.2f} {exp_s:>9} {ar_s:>9} {ce:>6} {cu:>7} {gb:>5} {ds:>5} {str(j['p_33k']['max_temp_c']):>9}")
PY
fi

run_warm_bench() {
  local tag="$1" spec_k="$2" depth_stop="$3" env_str="$4"
  echo "=== [10B-warm] ${tag} (K=${spec_k} stop=${depth_stop} temp=$(max_temp_c)C) ==="
  wait_cool 80
  abort_if_hot
  cleanup
  local cfg="$OUT_DIR/warm_${tag}.yaml"
  write_cfg "$cfg" 32768 16384 "$spec_k" "$depth_stop"
  # shellcheck disable=SC2086
  docker run -d --name "$CNAME" --network host \
    --device /dev/kfd --device /dev/dri "${GPU_GROUPS[@]}" \
    --security-opt seccomp=unconfined --ipc=host --ulimit memlock=-1:-1 --ulimit stack=67108864 \
    -v "$MODELS:/models:ro" -v "$cfg:/cfg.yaml:ro" -v "$OUT_DIR:/out" \
    $env_str "$IMG" --config /cfg.yaml >/dev/null
  wait_ready
  python3 "$REPO/scripts/bench_nemochonk.py" --base "$BASE" --model "$MODEL_ID" --cells warm --out "$OUT_DIR/warm_${tag}.json"
  docker stop -t 10 "$CNAME" >/dev/null 2>&1 || true
  docker logs "$CNAME" 2>&1 | grep -i -E "ar instance:|already held|activation arena|VRAM budget|experts |lends |arena:|cpu tail:|draft depth adaptive|timeout|warn|error" > "$OUT_DIR/warm_${tag}.log.txt" || true
  cleanup
}

if [[ "${V21_SKIP_WARM:-0}" != "1" ]]; then
  BEST_K3="$(python3 - "$OUT_DIR" <<'PY'
import glob, json, os, sys
best = ("p2_share1", -1.0)
for p in glob.glob(os.path.join(sys.argv[1], "ab_*.json")):
    j = json.load(open(p))
    if "k4" in j["label"]: continue
    if j["dec_med_tok_s"] > best[1]:
        best = (j["label"], j["dec_med_tok_s"])
print(best[0])
PY
)"
  BEST_K4="$(python3 - "$OUT_DIR" <<'PY'
import glob, json, os, sys
best = ("p2_k4_s85_sh1", -1.0)
for p in glob.glob(os.path.join(sys.argv[1], "ab_*.json")):
    j = json.load(open(p))
    if "k4" not in j["label"]: continue
    if j["dec_med_tok_s"] > best[1]:
        best = (j["label"], j["dec_med_tok_s"])
print(best[0])
PY
)"
  case "$BEST_K3" in
    p2_base)     K3_ENV="$BASE_ENV -e RADIANCE_CPU_TAIL_GPU_SHARE=0 -e RADIANCE_CPUTAIL_DN_CHUNK=32" ;;
    p2_share2)   K3_ENV="$BASE_ENV -e RADIANCE_CPU_TAIL_GPU_SHARE=2 -e RADIANCE_CPUTAIL_DN_CHUNK=32" ;;
    p2_fuse_ab1) K3_ENV="$BASE_ENV -e RADIANCE_CPU_TAIL_GPU_SHARE=1 -e RADIANCE_CPU_TAIL_FUSE_AB=1 -e RADIANCE_CPUTAIL_DN_CHUNK=32" ;;
    p2_dn64)     K3_ENV="$BASE_ENV -e RADIANCE_CPU_TAIL_GPU_SHARE=1 -e RADIANCE_CPUTAIL_DN_CHUNK=64" ;;
    *)           K3_ENV="$BASE_ENV -e RADIANCE_CPU_TAIL_GPU_SHARE=1 -e RADIANCE_CPUTAIL_DN_CHUNK=32" ;;
  esac
  K4_STOP="0.85"
  if [[ "$BEST_K4" == "p2_k4_s80_sh1" ]]; then K4_STOP="0.80"; fi
  run_warm_bench "$BEST_K3" 3 0.85 "$K3_ENV"
  run_warm_bench "$BEST_K4" 4 "$K4_STOP" "$BASE_ENV -e RADIANCE_CPU_TAIL_GPU_SHARE=1 -e RADIANCE_CPUTAIL_DN_CHUNK=32"
fi

echo "=== WINDOW 10A+10B COMPLETE (${OUT_DIR}) ==="
