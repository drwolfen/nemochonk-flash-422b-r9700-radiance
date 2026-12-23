#!/usr/bin/env python3
"""Hermes 3x sampler stress check: DRY + presence_penalty + tools GBNF + thinking_budget soft-close."""
import argparse
import http.client
import json
import sys
import time
import urllib.parse


def post_chat(base: str, payload: dict, timeout: float = 300.0) -> tuple[int, dict, float]:
    p = urllib.parse.urlsplit(base)
    conn = http.client.HTTPConnection(p.netloc, timeout=timeout)
    body = json.dumps(payload).encode("utf-8")
    t0 = time.monotonic()
    try:
        conn.request("POST", "/v1/chat/completions", body=body, headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        raw = resp.read()
        dt = time.monotonic() - t0
        data = json.loads(raw.decode("utf-8")) if raw else {}
        return resp.status, data, dt
    finally:
        conn.close()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="nemochonk-flash-422b-derisked")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    tools = [{
        "type": "function",
        "function": {
            "name": "write_patch",
            "description": "Write a unified diff patch to a file path.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                    "line": {"type": "integer"},
                },
                "required": ["path", "content", "line"],
            },
        },
    }]

    tests = [
        {
            "name": "dry_pres_tool_path_preservation",
            "payload": {
                "model": args.model,
                "messages": [
                    {"role": "user", "content": (
                        "Call write_patch with exact path "
                        "'/mnt/fast-storage/nemochonk-radiance/core/runtime/cputail_state.h', "
                        "line 42, and content 'static constexpr int kCtMaxPools = 16;'. "
                        "Preserve the exact repeated directory segments and spelling."
                    )}
                ],
                "tools": tools,
                "tool_choice": "auto",
                "temperature": 1.0,
                "top_p": 1.0,
                "min_p": 0.005,
                "presence_penalty": 0.35,
                "dry_multiplier": 0.5,
                "dry_base": 1.75,
                "dry_allowed_length": 4,
                "max_tokens": 1024,
                "reasoning_effort": "high",
            },
        },
        {
            "name": "dry_pres_think_soft_close_budget",
            "payload": {
                "model": args.model,
                "messages": [
                    {"role": "user", "content": (
                        "Explain in detail how AVX-512F permutexvar_ps accelerates OCP-MXFP4 "
                        "dequantization on dual Skylake-SP Xeon 8160 CPUs, including register "
                        "layout and memory bandwidth bounds. Conclude with a 3-bullet summary."
                    )}
                ],
                "temperature": 1.0,
                "top_p": 1.0,
                "min_p": 0.005,
                "presence_penalty": 0.35,
                "dry_multiplier": 0.5,
                "dry_base": 1.75,
                "dry_allowed_length": 4,
                "thinking_token_budget": 512,
                "max_tokens": 1024,
                "reasoning_effort": "high",
            },
        },
        {
            "name": "dry_pres_json_structured_response",
            "payload": {
                "model": args.model,
                "messages": [
                    {"role": "user", "content": (
                        "Return ONLY a valid JSON object with keys 'status' ('ok'), "
                        "'paths' (list containing '/opt/radiance/bin/radiance' and "
                        "'/opt/radiance/share/radiance'), and 'summary' (one sentence)."
                    )}
                ],
                "temperature": 1.0,
                "top_p": 1.0,
                "min_p": 0.005,
                "presence_penalty": 0.35,
                "dry_multiplier": 0.5,
                "dry_base": 1.75,
                "dry_allowed_length": 4,
                "max_tokens": 1024,
                "reasoning_effort": "high",
            },
        },
    ]

    results = []
    passed = 0
    for t in tests:
        status, data, dt = post_chat(args.base, t["payload"])
        ok = False
        detail = {}
        if status == 200 and data.get("choices"):
            msg = data["choices"][0].get("message", {})
            content = msg.get("content") or ""
            reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
            tcs = msg.get("tool_calls") or []
            usage = data.get("usage") or {}
            detail = {
                "status": status,
                "dt_s": round(dt, 3),
                "completion_tokens": usage.get("completion_tokens", 0),
                "content_len": len(content),
                "reasoning_len": len(reasoning),
                "n_tool_calls": len(tcs),
                "finish_reason": data["choices"][0].get("finish_reason"),
                "content_preview": content[:240],
            }
            if t["name"] == "dry_pres_tool_path_preservation":
                if tcs:
                    fn = tcs[0].get("function", {})
                    arg_s = fn.get("arguments", "")
                    detail["tool_name"] = fn.get("name")
                    detail["tool_args"] = arg_s
                    ok = (
                        fn.get("name") == "write_patch"
                        and "/mnt/fast-storage/nemochonk-radiance/core/runtime/cputail_state.h" in arg_s
                        and "kCtMaxPools = 16" in arg_s
                    )
            elif t["name"] == "dry_pres_think_soft_close_budget":
                ok = len(content.strip()) > 40 and data["choices"][0].get("finish_reason") in ("stop", "length")
            elif t["name"] == "dry_pres_json_structured_response":
                s = content.strip()
                if s.startswith("```"):
                    lines = s.splitlines()
                    if len(lines) >= 3 and lines[-1].strip().startswith("```"):
                        s = "\n".join(lines[1:-1]).strip()
                try:
                    obj = json.loads(s)
                    detail["parsed_json"] = obj
                    ok = (
                        obj.get("status") == "ok"
                        and "/opt/radiance/bin/radiance" in (obj.get("paths") or [])
                    )
                except Exception as exc:
                    detail["json_error"] = str(exc)
        else:
            detail = {"status": status, "dt_s": round(dt, 3), "raw": data}
        if ok:
            passed += 1
        results.append({"name": t["name"], "ok": ok, **detail})
        print(f"[hermes_stress] {t['name']}: {'PASS' if ok else 'FAIL'} ({dt:.2f}s)")

    out = {"passed": passed, "total": len(tests), "tests": results}
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    return 0 if passed == len(tests) else 1


if __name__ == "__main__":
    sys.exit(main())
