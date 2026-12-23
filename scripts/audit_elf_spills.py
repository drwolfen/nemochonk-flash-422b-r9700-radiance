#!/usr/bin/env python3
"""Audit .hip_fatbin AMDGPU ELF metadata for VGPR/SGPR/scratch spills inside a Docker build image."""
import argparse
import json
import os
import re
import shlex
import struct
import subprocess
import sys
import tempfile

TARGET_LIBS = ("libr4d.so", "libgeneric.so", "spechub.so", "glm.so")


def extract_amdgpu_elfs(fb_bytes: bytes) -> list[bytes]:
    """Extract all uncompressed ELF64 EM_AMDGPU (0xE0) images from .hip_fatbin."""
    elfs = []
    pos = 0
    magic = b"\x7fELF"
    while True:
        idx = fb_bytes.find(magic, pos)
        if idx < 0:
            break
        if idx + 64 <= len(fb_bytes):
            ei_class, ei_data = fb_bytes[idx + 4], fb_bytes[idx + 5]
            if ei_class == 2 and ei_data == 1:  # ELF64 LE
                (e_machine,) = struct.unpack_from("<H", fb_bytes, idx + 18)
                if e_machine == 0xE0:  # EM_AMDGPU
                    e_phoff, e_shoff = struct.unpack_from("<QQ", fb_bytes, idx + 32)
                    e_phentsize, e_phnum, e_shentsize, e_shnum = struct.unpack_from(
                        "<HHHH", fb_bytes, idx + 54
                    )
                    end = max(
                        64,
                        e_phoff + e_phnum * e_phentsize if e_phnum else 0,
                        e_shoff + e_shnum * e_shentsize if e_shnum else 0,
                    )
                    if e_shoff and e_shentsize >= 64 and idx + e_shoff + e_shnum * e_shentsize <= len(fb_bytes):
                        for i in range(e_shnum):
                            (sh_type,) = struct.unpack_from("<I", fb_bytes, idx + e_shoff + i * e_shentsize + 4)
                            if sh_type != 8:  # != SHT_NOBITS
                                sh_off, sh_size = struct.unpack_from(
                                    "<QQ", fb_bytes, idx + e_shoff + i * e_shentsize + 24
                                )
                                end = max(end, sh_off + sh_size)
                    elfs.append(fb_bytes[idx:idx + end])
                    pos = idx + end
                    continue
        pos = idx + 4
    return elfs


def parse_readobj_notes(notes: str) -> list[dict]:
    kernels = []
    cur: dict = {}
    for line in notes.splitlines():
        s = line.strip()
        m_name = re.match(r"^\.name:\s+(.+)$", s)
        if m_name:
            if cur:
                kernels.append(cur)
            cur = {"name": m_name.group(1).strip()}
        elif cur:
            for field in (
                ".sgpr_count",
                ".vgpr_count",
                ".agpr_count",
                ".sgpr_spill_count",
                ".vgpr_spill_count",
                ".private_segment_fixed_size",
                ".group_segment_fixed_size",
            ):
                if s.startswith(field + ":"):
                    cur[field] = int(s.split(":", 1)[1].strip(), 0)
    if cur:
        kernels.append(cur)
    return kernels


def dump_fatbins_from_image(image: str, tmp: str, search_roots: list[str]) -> dict[str, str]:
    """Locate target .so libs inside the Docker image and dump their .hip_fatbin sections into tmp."""
    roots_q = " ".join(shlex.quote(r) for r in search_roots)
    libs_q = " ".join(shlex.quote(lb) for lb in TARGET_LIBS)
    script = f"""
set -euo pipefail
OBJCOPY=""
for c in /opt/rocm-repeatable/lib/llvm/bin/llvm-objcopy /opt/rocm/lib/llvm/bin/llvm-objcopy "$(command -v llvm-objcopy || true)"; do
  if [ -n "$c" ] && [ -x "$c" ]; then OBJCOPY="$c"; break; fi
done
if [ -z "$OBJCOPY" ]; then
  echo "ERROR: llvm-objcopy not found in image" >&2
  exit 127
fi
for lib in {libs_q}; do
  found=""
  for root in {roots_q}; do
    if [ -d "$root" ]; then
      cand="$(find "$root" -type f -name "$lib" 2>/dev/null | head -n 1 || true)"
      if [ -n "$cand" ]; then found="$cand"; break; fi
    fi
  done
  if [ -z "$found" ]; then
    echo "MISSING:$lib"
    continue
  fi
  "$OBJCOPY" --dump-section=.hip_fatbin={shlex.quote(tmp)}/"$lib".hipfb "$found" /dev/null
  echo "DUMPED:$lib:$found"
done
"""
    res = subprocess.run(
        [
            "docker", "run", "--rm",
            "--user", f"{os.getuid()}:{os.getgid()}",
            "--entrypoint", "/bin/bash",
            "-v", f"{tmp}:{tmp}",
            image, "-lc", script,
        ],
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        raise RuntimeError(f"Failed dumping .hip_fatbin from image {image}:\n{res.stderr}\n{res.stdout}")

    found_map: dict[str, str] = {}
    for line in res.stdout.splitlines():
        if line.startswith("DUMPED:"):
            _, lib, path = line.split(":", 2)
            found_map[lib] = path
        elif line.startswith("MISSING:"):
            _, lib = line.split(":", 1)
            print(f"WARNING: {lib} not found in image {image}", file=sys.stderr)
    return found_map


def read_elf_notes_in_image(image: str, tmp: str, co_paths: list[str]) -> str:
    paths_q = " ".join(shlex.quote(p) for p in co_paths)
    script = f"""
set -euo pipefail
READOBJ=""
for c in /opt/rocm-repeatable/lib/llvm/bin/llvm-readobj /opt/rocm/lib/llvm/bin/llvm-readobj "$(command -v llvm-readobj || true)"; do
  if [ -n "$c" ] && [ -x "$c" ]; then READOBJ="$c"; break; fi
done
if [ -z "$READOBJ" ]; then
  echo "ERROR: llvm-readobj not found in image" >&2
  exit 127
fi
"$READOBJ" --notes {paths_q}
"""
    res = subprocess.run(
        [
            "docker", "run", "--rm",
            "--user", f"{os.getuid()}:{os.getgid()}",
            "--entrypoint", "/bin/bash",
            "-v", f"{tmp}:{tmp}",
            image, "-lc", script,
        ],
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        raise RuntimeError(f"llvm-readobj failed in image {image}:\n{res.stderr}")
    return res.stdout


def audit_image(image: str, arch: str, search_roots: list[str]) -> dict:
    report: dict = {"image": image, "arch": arch, "libraries": {}}
    with tempfile.TemporaryDirectory() as tmp:
        found = dump_fatbins_from_image(image, tmp, search_roots)
        for lib in TARGET_LIBS:
            if lib not in found:
                continue
            fb_path = os.path.join(tmp, f"{lib}.hipfb")
            with open(fb_path, "rb") as f:
                fb_bytes = f.read()
            elfs = extract_amdgpu_elfs(fb_bytes)
            if not elfs:
                raise RuntimeError(f"No AMDGPU ELF images found in .hip_fatbin of {lib} ({found[lib]})")
            co_paths = []
            for i, raw in enumerate(elfs):
                p = os.path.join(tmp, f"{lib}.co_{i}.elf")
                with open(p, "wb") as f:
                    f.write(raw)
                co_paths.append(p)
            notes = read_elf_notes_in_image(image, tmp, co_paths)
            kernels = parse_readobj_notes(notes)
            spills = {}
            for k in kernels:
                ss = int(k.get(".sgpr_spill_count", 0))
                vs = int(k.get(".vgpr_spill_count", 0))
                ps = int(k.get(".private_segment_fixed_size", 0))
                if ss > 0 or vs > 0 or ps > 0:
                    spills[k["name"]] = {
                        "sgpr_spill": ss,
                        "vgpr_spill": vs,
                        "priv": ps,
                        "sgpr": int(k.get(".sgpr_count", 0)),
                        "vgpr": int(k.get(".vgpr_count", 0)),
                    }
            report["libraries"][lib] = {
                "path": found[lib],
                "code_objects": len(elfs),
                "kernel_count": len(kernels),
                "spill_count": len(spills),
                "spills": spills,
            }
            print(f"{lib}: {len(elfs)} {arch} code object(s), {len(kernels)} kernels, {len(spills)} with spill/scratch")
            for kname, info in list(sorted(spills.items()))[:30]:
                print(
                    f"  SPILL: sgpr_spill={info['sgpr_spill']} vgpr_spill={info['vgpr_spill']} "
                    f"priv={info['priv']} (sgpr={info['sgpr']}, vgpr={info['vgpr']}) :: {kname}"
                )
            if len(spills) > 30:
                print(f"  ... ({len(spills) - 30} more)")
    return report


def diff_reports(baseline: dict, current: dict) -> list[str]:
    regressions = []
    base_libs = baseline.get("libraries", {})
    cur_libs = current.get("libraries", {})
    for lib in TARGET_LIBS:
        if lib not in cur_libs:
            continue
        b_spills = (base_libs.get(lib) or {}).get("spills", {})
        c_spills = cur_libs[lib].get("spills", {})
        for kname, c_info in sorted(c_spills.items()):
            b_info = b_spills.get(kname)
            if b_info is None:
                regressions.append(
                    f"NEW {lib} :: {kname} "
                    f"(sgpr_spill={c_info['sgpr_spill']}, vgpr_spill={c_info['vgpr_spill']}, priv={c_info['priv']})"
                )
            else:
                deltas = []
                for fld in ("sgpr_spill", "vgpr_spill", "priv"):
                    if c_info[fld] > b_info.get(fld, 0):
                        deltas.append(f"{fld}:{b_info.get(fld, 0)}->{c_info[fld]}")
                if deltas:
                    regressions.append(f"INC {lib} :: {kname} ({', '.join(deltas)})")
    return regressions


def main() -> int:
    ap = argparse.ArgumentParser(description="Audit AMDGPU .hip_fatbin spills directly from a Docker image")
    ap.add_argument("image", nargs="?", default="nemochonk-build:latest", help="Docker image (e.g. nemochonk-build:<tag>)")
    ap.add_argument("--arch", default="gfx1201")
    ap.add_argument("--search-root", action="append", default=None, help="Root path(s) inside container to search for kernel .so files")
    ap.add_argument("--dump-json", default=None, help="Write full spill report JSON to path")
    ap.add_argument("--diff", default=None, help="Compare against baseline JSON; exit non-zero on new/increased spills")
    args = ap.parse_args()

    search_roots = args.search_root or ["/stage/opt/radiance", "/opt/radiance", "/build", "/workspace"]
    report = audit_image(args.image, args.arch, search_roots)

    if args.dump_json:
        out_dir = os.path.dirname(args.dump_json)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(args.dump_json, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, sort_keys=True)
        print(f"Saved spill JSON to {args.dump_json}")

    if args.diff:
        with open(args.diff, "r", encoding="utf-8") as f:
            baseline = json.load(f)
        regs = diff_reports(baseline, report)
        if regs:
            print(f"\nREGRESSIONS vs {args.diff}: {len(regs)}")
            for r in regs:
                print(" ", r)
            return 1
        print(f"\nDIFF OK vs {args.diff}: 0 new or increased spills.")
        return 0

    total_spills = sum(v["spill_count"] for v in report["libraries"].values())
    if not report["libraries"]:
        print(f"ERROR: no target kernel libraries found in {args.image}", file=sys.stderr)
        return 2
    return 1 if total_spills > 0 else 0


if __name__ == "__main__":
    sys.exit(main())
