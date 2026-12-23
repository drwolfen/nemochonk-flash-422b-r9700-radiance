#!/usr/bin/env python3
"""NemoChonk-Flash-422B (Mistral 5) benchmark suite on Dual R9700 (:8000) via sysfs telemetry."""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import glob
import io
import json
import os
import statistics
import sys
import time
import urllib.request

DEFAULT_BASE = "http://127.0.0.1:8000"
DEFAULT_MODEL = "nemochonk-flash-422b"
ALL_CELLS = ("warm", "c2", "vision", "tools", "ctx", "warm130k")


def get_temps() -> list[float]:
    """Read GPU junction temps (C) directly from sysfs (never rocm-smi/radeontop)."""
    paths = sorted(glob.glob("/sys/class/drm/card*/device/hwmon/hwmon*/temp2_input"))
    vals = []
    for p in paths:
        try:
            with open(p, "r", encoding="utf-8") as f:
                vals.append(round(int(f.read().strip()) / 1000.0, 1))
        except OSError:
            pass
    return vals


def get_vram_used_gib() -> list[float]:
    """Read VRAM used (GiB) per GPU directly from sysfs."""
    paths = sorted(glob.glob("/sys/class/drm/card*/device/mem_info_vram_used"))
    vals = []
    for p in paths:
        try:
            with open(p, "r", encoding="utf-8") as f:
                vals.append(round(int(f.read().strip()) / (1024 ** 3), 2))
        except OSError:
            pass
    return vals


def update_peak_temps(peak: list[float], cur: list[float]) -> list[float]:
    if not peak:
        return list(cur)
    return [max(a, b) for a, b in zip(peak, cur)] + cur[len(peak):]


def thermal_gate(
    peak_temps: list[float],
    cooldown_s: int = 5,
    wait_below_c: float = 98.0,
    abort_c: float = 108.0,
    max_wait_s: int = 180,
) -> list[float]:
    if cooldown_s > 0:
        time.sleep(cooldown_s)
    t0 = time.monotonic()
    while True:
        temps = get_temps()
        peak_temps[:] = update_peak_temps(peak_temps, temps)
        mx = max(temps) if temps else 0.0
        print(f"  [thermal] junction={temps} max={mx:.1f}C vram_gib={get_vram_used_gib()}", flush=True)
        if mx >= abort_c:
            raise RuntimeError(f"THERMAL ABORT: junction {mx:.1f}C >= {abort_c:.1f}C")
        if mx < wait_below_c:
            return temps
        if time.monotonic() - t0 >= max_wait_s:
            raise RuntimeError(f"THERMAL WAIT TIMEOUT: junction {mx:.1f}C still >= {wait_below_c:.1f}C")
        time.sleep(3)


def get_metrics(base: str) -> str:
    try:
        with urllib.request.urlopen(f"{base}/metrics", timeout=15) as r:
            return r.read().decode("utf-8", errors="replace")
    except Exception:
        return ""


def parse_metric(text: str, name: str, labels_substr: str | None = None) -> float | None:
    total = 0.0
    found = False
    for line in text.splitlines():
        if not line or line.startswith("#") or not line.startswith(name):
            continue
        rest = line[len(name):]
        if rest and rest[0] not in ("{", " ", "\t"):
            continue
        if labels_substr and labels_substr not in line:
            continue
        parts = line.rsplit(None, 1)
        if len(parts) == 2:
            try:
                total += float(parts[1])
                found = True
            except ValueError:
                pass
    return total if found else None


def _merge_tool_calls(acc: dict[int, dict], deltas: list[dict]) -> None:
    for d in deltas:
        idx = int(d.get("index", 0))
        entry = acc.setdefault(
            idx,
            {"id": "", "type": d.get("type") or "function", "function": {"name": "", "arguments": ""}},
        )
        if d.get("id"):
            entry["id"] = d["id"]
        if d.get("type"):
            entry["type"] = d["type"]
        fn = d.get("function") or {}
        if fn.get("name"):
            entry["function"]["name"] += fn["name"]
        if fn.get("arguments"):
            entry["function"]["arguments"] += fn["arguments"]


def stream_chat(
    base: str,
    model: str,
    messages: list[dict],
    max_tokens: int = 256,
    temperature: float = 1.0,
    top_p: float = 1.0,
    min_p: float = 0.005,
    reasoning_effort: str = "high",
    tools: list[dict] | None = None,
    tool_choice: str | dict | None = None,
    timeout: int = 1800,
) -> dict:
    """Official Mistral 5 sampling: top-level reasoning_effort + min_p, no chat_template_kwargs."""
    payload: dict = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "min_p": min_p,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if reasoning_effort:
        payload["reasoning_effort"] = reasoning_effort
    if tools is not None:
        payload["tools"] = tools
    if tool_choice is not None:
        payload["tool_choice"] = tool_choice

    req = urllib.request.Request(
        f"{base}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    first_tok_t = None
    chunks: list[str] = []
    r_chunks: list[str] = []
    tool_acc: dict[int, dict] = {}
    usage: dict = {}

    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            body = line[6:]
            if body == "[DONE]":
                break
            obj = json.loads(body)
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                # Mistral v15 may emit delta.reasoning OR delta.reasoning_content.
                rc = delta.get("reasoning_content")
                if rc is None:
                    rc = delta.get("reasoning")
                cc = delta.get("content")
                tc = delta.get("tool_calls")
                if (rc or cc or tc) and first_tok_t is None:
                    first_tok_t = time.perf_counter()
                if rc:
                    r_chunks.append(rc)
                if cc:
                    chunks.append(cc)
                if tc:
                    _merge_tool_calls(tool_acc, tc)

    t1 = time.perf_counter()
    ordered_tc = [tool_acc[k] for k in sorted(tool_acc)]
    for i, tc in enumerate(ordered_tc):
        if not tc.get("id"):
            tc["id"] = f"call_{i}"
    return {
        "total_s": t1 - t0,
        "ttft_s": (first_tok_t - t0) if first_tok_t is not None else (t1 - t0),
        "gen_s": (t1 - first_tok_t) if first_tok_t is not None else 0.0,
        "content": "".join(chunks),
        "reasoning": "".join(r_chunks),
        "tool_calls": ordered_tc,
        "usage": usage,
    }


def _mtp_delta(m_a: str, m_b: str, gen_s: float) -> dict:
    pos_stats = {}
    total_acc = 0.0
    pos0_reached = 0.0
    for pos in (0, 1, 2):
        lbl = f'position="{pos}"'
        r_a = parse_metric(m_a, "radiance:draft_position_reached_total", lbl)
        r_b = parse_metric(m_b, "radiance:draft_position_reached_total", lbl)
        a_a = parse_metric(m_a, "radiance:draft_position_accepted_total", lbl)
        a_b = parse_metric(m_b, "radiance:draft_position_accepted_total", lbl)
        reached = (r_b - r_a) if (r_a is not None and r_b is not None) else 0.0
        accepted = (a_b - a_a) if (a_a is not None and a_b is not None) else 0.0
        pct = (accepted / reached * 100.0) if reached > 0 else None
        pos_stats[f"pos{pos}"] = {
            "reached": int(reached),
            "accepted": int(accepted),
            "accept_pct": round(pct, 2) if pct is not None else None,
        }
        total_acc += accepted
        if pos == 0:
            pos0_reached = reached

    # Each verify step emits 1 bonus/target token + accepted draft tokens.
    tok_per_step = (1.0 + total_acc / pos0_reached) if pos0_reached > 0 else None
    ms_per_vt = (gen_s * 1000.0 / pos0_reached) if (pos0_reached > 0 and gen_s > 0) else None
    step_recent = parse_metric(m_b, "radiance:decode_step_seconds_recent")
    step_best = parse_metric(m_b, "radiance:decode_step_seconds_best")
    return {
        "positions": pos_stats,
        "tok_per_step": round(tok_per_step, 3) if tok_per_step is not None else None,
        "ms_per_vt": round(ms_per_vt, 2) if ms_per_vt is not None else None,
        "decode_step_ms_recent": round(step_recent * 1000.0, 2) if step_recent is not None else None,
        "decode_step_ms_best": round(step_best * 1000.0, 2) if step_best is not None else None,
    }


def bench_warm_decode(cfg: dict, peak_temps: list[float], n_gen: int = 256, trials: int = 3) -> dict:
    print(f"\n[Cell: warm_decode] 1 warmup + {trials} trials (max_tokens={n_gen})...", flush=True)
    nonce = f"nm{int(time.time() * 1000)}"
    # Warmup
    stream_chat(
        cfg["base"], cfg["model"],
        [{"role": "user", "content": f"Tag {nonce}-w: list 10 primes cleanly."}],
        max_tokens=64,
        temperature=cfg["temperature"],
        reasoning_effort=cfg["reasoning_effort"],
    )

    prompts = [
        f"Tag {nonce}-t{i}: write a concise 15-point checklist explaining Linux page cache, NUMA hugepages, PCIe DMA transfers, GPU warp scheduling, and speculative decoding verification without omitting details."
        for i in range(trials)
    ]
    trial_rows = []
    for i, prompt in enumerate(prompts):
        m_a = get_metrics(cfg["base"])
        res = stream_chat(
            cfg["base"], cfg["model"],
            [{"role": "user", "content": prompt}],
            max_tokens=n_gen,
            temperature=cfg["temperature"],
            reasoning_effort=cfg["reasoning_effort"],
        )
        m_b = get_metrics(cfg["base"])
        peak_temps[:] = update_peak_temps(peak_temps, get_temps())
        comp = int(res["usage"].get("completion_tokens", 0))
        ptok = int(res["usage"].get("prompt_tokens", 0))
        ctok = int((res["usage"].get("prompt_tokens_details") or {}).get("cached_tokens", 0))
        dec_tps = comp / max(res["gen_s"], 1e-6) if comp > 0 else 0.0
        mtp = _mtp_delta(m_a, m_b, res["gen_s"])
        row = {
            "trial": i,
            "prompt_tokens": ptok,
            "cached_tokens": ctok,
            "completion_tokens": comp,
            "ttft_s": round(res["ttft_s"], 3),
            "gen_s": round(res["gen_s"], 3),
            "decode_tok_s": round(dec_tps, 2),
            "mtp": mtp,
        }
        trial_rows.append(row)
        print(f"  trial {i}: dec={row['decode_tok_s']} tok/s ttft={row['ttft_s']}s gen={row['gen_s']}s mtp={mtp}", flush=True)

    decs = [r["decode_tok_s"] for r in trial_rows]
    ttfts = [r["ttft_s"] for r in trial_rows]
    gens = [r["gen_s"] for r in trial_rows]
    out = {
        "median_decode_tok_s": round(statistics.median(decs), 2),
        "peak_decode_tok_s": round(max(decs), 2),
        "median_ttft_s": round(statistics.median(ttfts), 3),
        "median_gen_s": round(statistics.median(gens), 3),
        "trials": trial_rows,
    }
    print(f"  summary: median={out['median_decode_tok_s']} peak={out['peak_decode_tok_s']} tok/s", flush=True)
    return out


def bench_concurrency_c2(cfg: dict, peak_temps: list[float]) -> dict:
    print("\n[Cell: concurrency_c2] 2 parallel streams (max_tokens=200)...", flush=True)
    nonce = f"c2_{int(time.time() * 1000)}"
    prompts = [
        f"Tag {nonce}-A: write 12 distinct numbered engineering tips for reliable POSIX IPC and lock-free ring buffers.",
        f"Tag {nonce}-B: write 12 distinct numbered engineering tips for Linux cgroups v2, hugepages, and page cache tuning.",
    ]
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=2) as ex:
        outs = list(ex.map(
            lambda p: stream_chat(
                cfg["base"], cfg["model"],
                [{"role": "user", "content": p}],
                max_tokens=200,
                temperature=cfg["temperature"],
                reasoning_effort=cfg["reasoning_effort"],
            ),
            prompts,
        ))
    t1 = time.perf_counter()
    peak_temps[:] = update_peak_temps(peak_temps, get_temps())
    tot_comp = sum(int(o["usage"].get("completion_tokens", 0)) for o in outs)
    res = {
        "wall_s": round(t1 - t0, 2),
        "total_completion_tokens": tot_comp,
        "aggregate_tok_s": round(tot_comp / max(t1 - t0, 1e-6), 2),
        "per_stream_tok_s": [
            round(int(o["usage"].get("completion_tokens", 0)) / max(o["gen_s"], 1e-6), 2)
            for o in outs
        ],
    }
    print(" ", res, flush=True)
    return res


def make_haystack(repeats: int, tag: str) -> tuple[str, str]:
    filler = (
        "Distributed tensor-parallel execution requires deterministic collective reductions "
        "over synchronized device queues while host page tables remain pinned in NUMA node 0. "
    )
    needle = f"NEMOCHONK-SIGMA-{tag[-4:]}"
    half = max(1, repeats // 2)
    # Nonce at byte 0 ensures true 0%-cached cold prefill across every cell.
    header = f"[BENCH_HEADER_{tag}]\n"
    body = header + (filler * half) + f"\n[SECRET_{tag}: needle code is {needle}.]\n" + (filler * (repeats - half))
    prompt = body + f"\nQuestion: What is the exact needle code for SECRET_{tag}? Reply with just the code."
    return prompt, needle


def bench_context_cell(cfg: dict, peak_temps: list[float], repeats: int, tag: str, max_tokens: int = 128) -> dict:
    print(f"\n[Cell: context repeats={repeats} tag={tag}]", flush=True)
    prompt, needle = make_haystack(repeats, tag)
    msgs = [{"role": "user", "content": prompt}]

    cold = stream_chat(
        cfg["base"], cfg["model"], msgs,
        max_tokens=max_tokens,
        temperature=cfg["temperature"],
        reasoning_effort=cfg["reasoning_effort"],
    )
    peak_temps[:] = update_peak_temps(peak_temps, get_temps())
    ptok = int(cold["usage"].get("prompt_tokens", 0))
    cold_ctok = int((cold["usage"].get("prompt_tokens_details") or {}).get("cached_tokens", 0))
    cold_comp = int(cold["usage"].get("completion_tokens", 0))
    cold_ok_content = needle in cold["content"]
    cold_ok_any = needle in (cold["content"] + "\n" + cold["reasoning"])

    warm = stream_chat(
        cfg["base"], cfg["model"], msgs,
        max_tokens=max_tokens,
        temperature=cfg["temperature"],
        reasoning_effort=cfg["reasoning_effort"],
    )
    peak_temps[:] = update_peak_temps(peak_temps, get_temps())
    warm_ptok = int(warm["usage"].get("prompt_tokens", ptok))
    warm_ctok = int((warm["usage"].get("prompt_tokens_details") or {}).get("cached_tokens", 0))
    warm_cache_pct = (100.0 * warm_ctok / warm_ptok) if warm_ptok > 0 else 0.0
    warm_ok_content = needle in warm["content"]
    warm_ok_any = needle in (warm["content"] + "\n" + warm["reasoning"])

    cold_zero_ok = cold_ctok == 0
    warm_gt99_ok = (warm_cache_pct > 99.0) if repeats >= 200 else True
    if not cold_zero_ok:
        print(f"  [ASSERT WARN] cold_cached_tokens={cold_ctok} != 0", flush=True)
    if not warm_gt99_ok:
        print(f"  [ASSERT WARN] warm_cache_pct={warm_cache_pct:.2f}% <= 99% (repeats={repeats})", flush=True)

    res = {
        "repeats": repeats,
        "needle": needle,
        "prompt_tokens": ptok,
        "cold_cached_tokens": cold_ctok,
        "cold_zero_cache_ok": cold_zero_ok,
        "cold_ttft_s": round(cold["ttft_s"], 2),
        "cold_prefill_tok_s": round(ptok / max(cold["ttft_s"], 1e-6), 1),
        "cold_decode_tok_s": round(cold_comp / max(cold["gen_s"], 1e-6), 2),
        "cold_reply": cold["content"].strip()[:80],
        "cold_ok": cold_ok_any,
        "cold_ok_content": cold_ok_content,
        "cold_ok_any": cold_ok_any,
        "warm_ttft_s": round(warm["ttft_s"], 2),
        "warm_cached_tokens": warm_ctok,
        "warm_cache_pct": round(warm_cache_pct, 2),
        "warm_cache_gt99_ok": warm_gt99_ok,
        "speedup_x": round(cold["ttft_s"] / max(warm["ttft_s"], 1e-6), 1),
        "warm_ok": warm_ok_any,
        "warm_ok_content": warm_ok_content,
        "warm_ok_any": warm_ok_any,
    }
    print(" ", res, flush=True)
    return res


def bench_warm_130k_decode(cfg: dict, peak_temps: list[float], repeats: int = 4400) -> dict:
    """Clean 100%-cached ~130K prompt followed by 256-tok decode."""
    print(f"\n[Cell: warm_130k_decode] repeats={repeats}...", flush=True)
    tag = f"W130K{int(time.time()) % 100000:05d}"
    filler = (
        "Distributed tensor-parallel execution requires deterministic collective reductions "
        "over synchronized device queues while host page tables remain pinned in NUMA node 0. "
    )
    prompt = f"[WARM130K_{tag}]\n" + (filler * repeats) + "\nTask: Write a detailed 15-point checklist for GPU kernel occupancy, KV cache paging, and NUMA DMA tuning."
    msgs = [{"role": "user", "content": prompt}]
    # Prime KV cache.
    prime = stream_chat(
        cfg["base"], cfg["model"], msgs,
        max_tokens=16,
        temperature=cfg["temperature"],
        reasoning_effort=cfg["reasoning_effort"],
    )
    peak_temps[:] = update_peak_temps(peak_temps, get_temps())
    # Measure warm 256-tok decode.
    warm = stream_chat(
        cfg["base"], cfg["model"], msgs,
        max_tokens=256,
        temperature=cfg["temperature"],
        reasoning_effort=cfg["reasoning_effort"],
    )
    peak_temps[:] = update_peak_temps(peak_temps, get_temps())
    ptok = int(warm["usage"].get("prompt_tokens", 0))
    ctok = int((warm["usage"].get("prompt_tokens_details") or {}).get("cached_tokens", 0))
    comp = int(warm["usage"].get("completion_tokens", 0))
    res = {
        "repeats": repeats,
        "prompt_tokens": ptok,
        "cached_tokens": ctok,
        "cache_pct": round((100.0 * ctok / ptok) if ptok > 0 else 0.0, 2),
        "prime_ttft_s": round(prime["ttft_s"], 2),
        "warm_ttft_s": round(warm["ttft_s"], 3),
        "completion_tokens": comp,
        "gen_s": round(warm["gen_s"], 3),
        "decode_tok_s": round(comp / max(warm["gen_s"], 1e-6), 2),
    }
    print(" ", res, flush=True)
    return res


def bench_vision(cfg: dict, peak_temps: list[float]) -> dict:
    print("\n[Cell: vision] PNG (green square) + SVG->PNG (red diamond)...", flush=True)
    from PIL import Image, ImageDraw

    # 1. Native PNG green square
    img = Image.new("RGB", (320, 320), (15, 20, 28))
    d = ImageDraw.Draw(img)
    d.rectangle([40, 40, 280, 280], fill=(35, 190, 75))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64_png = base64.b64encode(buf.getvalue()).decode("ascii")
    r_png = stream_chat(
        cfg["base"], cfg["model"],
        [{
            "role": "user",
            "content": [
                {"type": "text", "text": "What single geometric shape and color is centered in this image? Reply briefly."},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64_png}"}},
            ],
        }],
        max_tokens=128,
        temperature=cfg["temperature"],
        reasoning_effort=cfg["reasoning_effort"],
    )

    # 2. SVG -> PNG red diamond via Rsvg (fallback to PIL polygon if Rsvg unavailable)
    svg_renderer = "rsvg"
    try:
        import gi
        gi.require_version("Rsvg", "2.0")
        from gi.repository import Rsvg

        svg = (
            b'<svg xmlns="http://www.w3.org/2000/svg" width="320" height="320">'
            b'<rect width="320" height="320" fill="#101820"/>'
            b'<polygon points="160,30 290,160 160,290 30,160" fill="#e63946"/>'
            b'</svg>'
        )
        pb = Rsvg.Handle.new_from_data(svg).get_pixbuf()
        ok, png_bytes = pb.save_to_bufferv("png", [], [])
        assert ok, "Rsvg pixbuf PNG encode failed"
    except Exception:
        svg_renderer = "pil_fallback"
        d_img = Image.new("RGB", (320, 320), (16, 24, 32))
        dd = ImageDraw.Draw(d_img)
        dd.polygon([(160, 30), (290, 160), (160, 290), (30, 160)], fill=(230, 57, 70))
        dbuf = io.BytesIO()
        d_img.save(dbuf, format="PNG")
        png_bytes = dbuf.getvalue()

    b64_svg = base64.b64encode(png_bytes).decode("ascii")
    r_svg = stream_chat(
        cfg["base"], cfg["model"],
        [{
            "role": "user",
            "content": [
                {"type": "text", "text": "What color and rotated shape is in this diagram? Reply in one sentence."},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64_svg}"}},
            ],
        }],
        max_tokens=128,
        temperature=cfg["temperature"],
        reasoning_effort=cfg["reasoning_effort"],
    )
    peak_temps[:] = update_peak_temps(peak_temps, get_temps())

    png_txt = (r_png["content"] or r_png["reasoning"]).lower()
    svg_txt = (r_svg["content"] or r_svg["reasoning"]).lower()
    png_ok = ("green" in png_txt) and ("square" in png_txt or "rectangle" in png_txt)
    svg_ok = ("red" in svg_txt) and ("diamond" in svg_txt or "rhombus" in svg_txt or "square" in svg_txt)
    out = {
        "png_total_s": round(r_png["total_s"], 2),
        "png_ok": png_ok,
        "png_reply": r_png["content"].strip()[:200],
        "svg_renderer": svg_renderer,
        "svg_total_s": round(r_svg["total_s"], 2),
        "svg_ok": svg_ok,
        "svg_reply": r_svg["content"].strip()[:200],
    }
    print(" ", out, flush=True)
    return out


def bench_tools(cfg: dict, peak_temps: list[float]) -> dict:
    """Single-turn echo_probe tool call + multi-turn recall of COBALT-917."""
    print("\n[Cell: tools] echo_probe + multi-turn recall (COBALT-917)...", flush=True)
    tools = [
        {
            "type": "function",
            "function": {
                "name": "echo_probe",
                "description": "Probe a token and return its verification record.",
                "parameters": {
                    "type": "object",
                    "properties": {"token": {"type": "string", "description": "Token to probe."}},
                    "required": ["token"],
                },
            },
        }
    ]
    msgs = [
        {"role": "user", "content": "Call the echo_probe tool with token=\"COBALT-917\" and wait for its result."}
    ]
    r1 = stream_chat(
        cfg["base"], cfg["model"], msgs,
        max_tokens=256,
        temperature=cfg["temperature"],
        reasoning_effort=cfg["reasoning_effort"],
        tools=tools,
    )
    peak_temps[:] = update_peak_temps(peak_temps, get_temps())

    tcs = r1["tool_calls"]
    t1_ok = False
    call_id = "call_echo_0"
    fn_name = "echo_probe"
    fn_args = "{}"
    if tcs:
        tc0 = tcs[0]
        call_id = tc0.get("id") or call_id
        fn = tc0.get("function") or {}
        fn_name = fn.get("name") or ""
        fn_args = fn.get("arguments") or ""
        try:
            parsed = json.loads(fn_args)
        except Exception:
            parsed = {}
        t1_ok = (fn_name == "echo_probe") and ("COBALT-917" in str(parsed.get("token", "")))

    # Continue turn 2 using model's tool call if valid, else synthetic call to test recall.
    asst_tc = tcs[0] if tcs else {
        "id": call_id,
        "type": "function",
        "function": {"name": "echo_probe", "arguments": json.dumps({"token": "COBALT-917"})},
    }
    msgs.append({"role": "assistant", "content": r1["content"] or None, "tool_calls": [asst_tc]})
    msgs.append({
        "role": "tool",
        "tool_call_id": asst_tc.get("id") or call_id,
        "name": (asst_tc.get("function") or {}).get("name") or "echo_probe",
        "content": json.dumps({"status": "ok", "verified_token": "COBALT-917"}),
    })
    msgs.append({"role": "user", "content": "What exact verified token did echo_probe return? Reply with just the token."})
    r2 = stream_chat(
        cfg["base"], cfg["model"], msgs,
        max_tokens=128,
        temperature=cfg["temperature"],
        reasoning_effort=cfg["reasoning_effort"],
        tools=tools,
    )
    peak_temps[:] = update_peak_temps(peak_temps, get_temps())
    t2_ok = "COBALT-917" in (r2["content"] + "\n" + r2["reasoning"])
    out = {
        "single_turn_ok": t1_ok,
        "turn1_total_s": round(r1["total_s"], 2),
        "turn1_tool_name": fn_name,
        "turn1_tool_args": fn_args[:160],
        "multi_turn_recall_ok": t2_ok,
        "turn2_total_s": round(r2["total_s"], 2),
        "turn2_reply": r2["content"].strip()[:120],
    }
    print(" ", out, flush=True)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="NemoChonk-Flash-422B benchmark suite")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--base", default=DEFAULT_BASE)
    ap.add_argument("--out", default="/mnt/fast-storage/nemochonk-radiance/scratch/bench_nemochonk.json")
    ap.add_argument("--repeats", default="40,320,750,1300,2600,5000")
    ap.add_argument("--cooldown", type=int, default=5)
    ap.add_argument("--cells", default=",".join(ALL_CELLS), help=f"Comma-separated subset of: {','.join(ALL_CELLS)}")
    ap.add_argument("--reasoning-effort", default="high")
    ap.add_argument("--temp", type=float, default=1.0, help="Sampling temperature override (default: 1.0)")
    ap.add_argument("--warm130k-repeats", type=int, default=4400)
    ap.add_argument("--strict", action="store_true", help="Exit non-zero if context cache assertions fail")
    args = ap.parse_args()

    selected = [c.strip() for c in args.cells.split(",") if c.strip()]
    unknown = [c for c in selected if c not in ALL_CELLS]
    if unknown:
        ap.error(f"Unknown cell(s): {unknown}. Valid: {ALL_CELLS}")

    cfg = {
        "base": args.base.rstrip("/"),
        "model": args.model,
        "temperature": args.temp,
        "top_p": 1.0,
        "min_p": 0.005,
        "reasoning_effort": args.reasoning_effort,
    }

    temps_start = get_temps()
    peak_temps = list(temps_start)
    results: dict = {
        "config": cfg,
        "temps_start": temps_start,
        "vram_used_gib_start": get_vram_used_gib(),
    }
    print(f"Start junction temps: {temps_start} | VRAM GiB: {results['vram_used_gib_start']}", flush=True)

    first = True
    def gate():
        nonlocal first
        if first:
            first = False
            thermal_gate(peak_temps, cooldown_s=0)
        else:
            thermal_gate(peak_temps, cooldown_s=args.cooldown)

    if "warm" in selected:
        gate()
        results["warm_decode"] = bench_warm_decode(cfg, peak_temps, n_gen=256, trials=3)
    if "c2" in selected:
        gate()
        results["concurrency_c2"] = bench_concurrency_c2(cfg, peak_temps)
    if "vision" in selected:
        gate()
        results["vision"] = bench_vision(cfg, peak_temps)
    if "tools" in selected:
        gate()
        results["tools"] = bench_tools(cfg, peak_temps)
    if "ctx" in selected:
        results["context"] = []
        ts = int(time.time()) % 100000
        for idx, rep in enumerate(int(x.strip()) for x in args.repeats.split(",") if x.strip()):
            gate()
            results["context"].append(
                bench_context_cell(cfg, peak_temps, rep, f"NC{ts:05d}C{idx:02d}K{rep % 100:02d}")
            )
    if "warm130k" in selected:
        gate()
        results["warm_130k_decode"] = bench_warm_130k_decode(cfg, peak_temps, repeats=args.warm130k_repeats)

    results["temps_peak"] = peak_temps
    results["temps_end"] = get_temps()
    results["vram_used_gib"] = get_vram_used_gib()

    out_dir = os.path.dirname(args.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved benchmark JSON to {args.out}", flush=True)

    if args.strict and "context" in results:
        for row in results["context"]:
            if not row["cold_zero_cache_ok"] or not row["warm_cache_gt99_ok"]:
                print(f"STRICT FAIL on context repeats={row['repeats']}", file=sys.stderr)
                return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
