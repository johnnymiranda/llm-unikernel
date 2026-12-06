#!/usr/bin/env python3
"""Test kernel/asm.c on the host.

1. Differential: a generated corpus of single instructions, every operand
   form the dialect has, assembled by our assembler and by NASM, byte for byte.
2. Programs: tests/asm/*.s assembled by both. NASM gets the same source with
   the guest windows as section vstarts, so labels, data references, ABI
   calls, and branches are checked too. The bytes must also match the
   checked-in tests/asm/*.hex (rewrite with --update).
3. Errors: tests/asm/errors.txt, source that must fail with a given message.
4. The forbidden-encoding scan, on crafted bytes.

Needs build/host/asmc (make asm-test builds it) and nasm.
"""

import argparse
import os
import re
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ASMC = os.path.join(ROOT, "build", "host", "asmc")
TESTS = os.path.join(ROOT, "tests", "asm")
ABI = ["putpixel", "fillrect", "getkey", "vsync", "ticks", "rand", "fb_width", "fb_height",
       "halt_guest", "map_w", "map_h", "map_cell", "spawn_x", "spawn_y", "spawn_ang",
       "door_open", "sprite_n", "sprite_x", "sprite_y", "sprite_rgb",
       "sprite_hit", "player_at"]
TRAMP_BASE = 0x40300000

R64 = ["rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi",
       "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15"]
R32 = ["eax", "ecx", "edx", "ebx", "esp", "ebp", "esi", "edi",
       "r8d", "r9d", "r10d", "r11d", "r12d", "r13d", "r14d", "r15d"]
R8 = ["al", "cl", "dl", "bl", "spl", "bpl", "sil", "dil",
      "r8b", "r9b", "r10b", "r11b", "r12b", "r13b", "r14b", "r15b"]
MEMS = ["[rax]", "[rbx+8]", "[rbp]", "[rsp]", "[r12]", "[r13]", "[r13+0x100]",
        "[rsp+rax*8]", "[rbx+r12*4+0x40]", "[rcx*4+0x10]", "[0x40100000]", "[rcx-8]",
        "[rdi+r15]", "[r8+rdx*8-0x1000]", "[rsp+0x7f]", "[rbp-0x80]", "[r11+0x12345]",
        "[rsp+0x80]", "[r12+r13*2]"]
IMMS = [0, 1, -1, 127, 128, -128, -129, 255, 0x7fffffff, -0x80000000]
SIZES = [("qword", R64), ("dword", R32), ("byte", R8)]


def corpus():
    out = []
    some = ["rax", "rcx", "rsp", "rbp", "r8", "r12", "r13", "r15"]
    idx = {r: i for i, r in enumerate(R64)}
    for size, regs in SIZES:
        pick = [regs[idx[r]] for r in some]
        for d in pick:
            for s in pick:
                out.append(f"mov {d}, {s}")
        for r in pick:
            for m in MEMS:
                out.append(f"mov {r}, {m}")
                out.append(f"mov {m}, {r}")
        for m in MEMS[:6]:
            for v in IMMS:
                if size == "byte" and not -128 <= v <= 255:
                    continue
                out.append(f"mov {size} {m}, {v}")
        for op in ["add", "or", "and", "sub", "xor", "cmp", "test"]:
            for d in pick[:4]:
                out.append(f"{op} {d}, {pick[-1]}")
                out.append(f"{op} {pick[-1]}, {d}")
                out.append(f"{op} {d}, {MEMS[1]}")
                out.append(f"{op} {MEMS[7]}, {d}")
                for v in IMMS:
                    if size == "byte" and not -128 <= v <= 255:
                        continue
                    out.append(f"{op} {d}, {v}")
            for m in MEMS[:5]:
                out.append(f"{op} {size} {m}, 5")
                if size != "byte":
                    out.append(f"{op} {size} {m}, 1000")
        for op in ["inc", "dec", "not", "neg", "div", "idiv"]:
            for r in regs:
                out.append(f"{op} {r}")
            for m in MEMS[:5]:
                out.append(f"{op} {size} {m}")
        for op in ["shl", "shr", "sar"]:
            for r in pick:
                for c in [1, 5, 31]:
                    out.append(f"{op} {r}, {c}")
            out.append(f"{op} {size} {MEMS[2]}, 3")
            out.append(f"{op} {size} {MEMS[3]}, 1")
    for v in IMMS + [0x80000000, 0xffffffff, 0x123456789, -0x80000001, 0x7fffffffffffffff]:
        for r in ["rax", "rbx", "r9", "r15"]:
            out.append(f"mov {r}, {v}")
    for v in [0, -1, 0x7fffffff, 0xffffffff]:
        out.append(f"mov r10d, {v}")
        out.append(f"mov esi, {v}")
    for v in [0, 1, 127, 255, -128]:
        out.append(f"mov sil, {v}")
        out.append(f"mov r11b, {v}")
    for d in ["rax", "rdx", "r9", "r14"]:
        for s in ["rbx", "r12", "[rax+8]", "[r13]"]:
            out.append(f"imul {d}, {s}")
            out.append(f"imul {d}, {s}, 3")
            out.append(f"imul {d}, {s}, 1000")
        out.append(f"imul {d}, 7")
        out.append(f"imul {d}, -300")
    for d in ["eax", "r11d"]:
        out.append(f"imul {d}, ecx")
        out.append(f"imul {d}, ebx, 10")
    for d in ["rax", "r9", "esi", "r12d"]:
        for s in ["bl", "sil", "r10b", "byte [rax]", "byte [r13+5]"]:
            out.append(f"movzx {d}, {s}")
            out.append(f"movsx {d}, {s}")
    for d in ["rax", "r9"]:
        for s in ["ebx", "r12d", "dword [rax]", "dword [rsp+4]"]:
            out.append(f"movsxd {d}, {s}")
    for r in R64:
        out.append(f"lea {r}, [rbx+r9*2+16]")
        out.append(f"push {r}")
        out.append(f"pop {r}")
    for m in MEMS:
        out.append(f"lea rax, {m}")
    for v in [0, 5, -5, 127, 128, 0x7fffffff]:
        out.append(f"push {v}")
    for r in ["rax", "r12", "rsp"]:
        out.append(f"jmp {r}")
        out.append(f"call {r}")
    out += ["jmp qword [rax]", "call qword [rbx+8]", "call qword [rsp]",
            "ret", "nop", "cqo", "cdq", "sal rax, 2", "cmp al, 'a'", "mov rax, 'z'"]
    return out


def to_nasm_line(line):
    m = re.match(r"\s*movsx\s+(r\w+),\s*(dword\b.*|e\w+|r\d+d)\s*$", line)
    if m:
        return f"movsxd {m.group(1)}, {m.group(2)}"
    return line


def run(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


def asmc(path, *flags):
    r = run([ASMC, *flags, path])
    out = {"lines": {}, "code": "", "data": "", "entry": None, "err": None}
    if r.returncode != 0:
        out["err"] = r.stderr.strip()
        return out
    for row in r.stdout.splitlines():
        parts = row.split(" ")
        if parts[0] == "line":
            out["lines"][int(parts[1])] = parts[2] if len(parts) > 2 else ""
        elif parts[0] in ("code", "data"):
            out[parts[0]] = parts[1] if len(parts) > 1 else ""
        elif parts[0] == "entry":
            out["entry"] = int(parts[1], 16)
    return out


def nasm_bytes(src, tmp, name):
    asm = os.path.join(tmp, name + ".asm")
    binp = os.path.join(tmp, name + ".bin")
    with open(asm, "w") as f:
        f.write(src)
    r = run(["nasm", "-f", "bin", "-w-all", "-o", binp, asm])
    if r.returncode != 0:
        return None, r.stderr.strip()
    with open(binp, "rb") as f:
        return f.read().hex(), None


def test_corpus(tmp):
    lines = corpus()
    src = os.path.join(tmp, "corpus.s")
    with open(src, "w") as f:
        f.write("start:\n" + "\n".join(lines) + "\n")
    ours = asmc(src)
    if ours["err"]:
        print(f"corpus: our assembler failed: {ours['err']}")
        return 1
    # One NASM file, one instruction per numbered label, so a single run gives
    # every instruction's bytes: each sits between consecutive labels.
    body = ["BITS 64"]
    for i, line in enumerate(lines):
        body.append(f"L{i}: {to_nasm_line(line)}")
    body.append(f"L{len(lines)}:")
    body.append("lens:")
    for i in range(len(lines)):
        body.append(f"dd L{i+1} - L{i}")
    theirs, err = nasm_bytes("\n".join(body) + "\n", tmp, "corpus")
    if err:
        print(f"corpus: nasm failed: {err}")
        return 1
    raw = bytes.fromhex(theirs)
    n = len(lines)
    lens = [int.from_bytes(raw[len(raw) - 4 * n + 4 * i:len(raw) - 4 * n + 4 * i + 4], "little")
            for i in range(n)]
    pos = 0
    bad = 0
    for i, line in enumerate(lines):
        want = raw[pos:pos + lens[i]].hex()
        pos += lens[i]
        got = ours["lines"].get(i + 2, "")
        if got != want:
            bad += 1
            if bad <= 25:
                print(f"corpus: {line!r}: ours {got} nasm {want}")
    print(f"corpus: {n - bad}/{n} instructions match nasm")
    return 1 if bad else 0


def to_nasm_program(text):
    out = ["BITS 64",
           "section .text vstart=0x40000000",
           "section .data follows=.text vstart=0x40100000 align=1"]
    cur = None
    pending = []
    for raw in text.splitlines():
        line = raw.split(";", 1)[0].rstrip()
        labels = []
        while True:
            m = re.match(r"\s*([A-Za-z_.][\w.]*):(.*)$", line)
            if not m:
                break
            labels.append(m.group(1))
            line = m.group(2)
        body = line.strip()
        if not body:
            pending += labels
            continue
        labels = pending + labels
        pending = []
        word = body.split()[0].lower()
        if len(body.split()) > 1 and body.split()[1].lower() == "equ":
            out.append(body)
            continue
        sect = ".data" if word in ("db", "dw", "dd", "dq", "resb", "resq") else ".text"
        if sect != cur:
            out.append(f"section {sect}")
            cur = sect
        for lab in labels:
            out.append(f"{lab}:")
        m = re.match(r"(resb|resq)\s+(.*)$", body, re.I)
        if m:
            body = f"times {m.group(2)} {'db' if m.group(1).lower() == 'resb' else 'dq'} 0"
        m = re.match(r"(call)\s+([A-Za-z_]\w*)\s*$", body, re.I)
        if m and m.group(2) in ABI:
            body = f"call {TRAMP_BASE + 8 * ABI.index(m.group(2)):#x}"
        m = re.match(r"(j[a-z]+)\s+([A-Za-z_.][\w.]*)\s*$", body, re.I)
        if m and m.group(2).lower() not in R64:
            body = f"{m.group(1)} strict near {m.group(2)}"
        out.append(to_nasm_line(body))
    if pending:
        if cur != ".text":
            out.append("section .text")
        out += [f"{lab}:" for lab in pending]
    return "\n".join(out) + "\n"


# guest/ray_*.s are generations. They assemble together, in this order,
# which is the order kernel/guest.c links under the name `ray`.
RAY_PARTS = ["ray_column", "ray_door", "ray_shot", "ray_sprite"]


def linked_ray_source():
    parts = []
    for name in RAY_PARTS:
        with open(os.path.join(ROOT, "guest", name + ".s")) as f:
            text = f.read()
        if text and not text.endswith("\n"):
            text += "\n"
        parts.append(text)
    return "".join(parts)


def test_programs(tmp, update):
    bad = 0
    # tests/asm/*.s, plus the kernel's built-in guest listings as guest-*.
    # The ray generations are one linked program, not three standalone ones.
    progs = [(f[:-2], os.path.join(TESTS, f)) for f in os.listdir(TESTS) if f.endswith(".s")]
    gdir = os.path.join(ROOT, "guest")
    for f in os.listdir(gdir):
        if not f.endswith(".s") or f[:-2] in RAY_PARTS:
            continue
        progs.append(("guest-" + f[:-2], os.path.join(gdir, f)))
    ray_path = os.path.join(tmp, "ray.s")
    with open(ray_path, "w") as f:
        f.write(linked_ray_source())
    progs.append(("guest-ray", ray_path))
    for name, path in sorted(progs):
        ours = asmc(path, "--scan")
        if ours["err"]:
            print(f"{name}: our assembler failed: {ours['err']}")
            bad += 1
            continue
        with open(path) as f:
            text = f.read()
        theirs, err = nasm_bytes(to_nasm_program(text), tmp, name)
        if err:
            print(f"{name}: nasm failed: {err}")
            bad += 1
            continue
        mine = ours["code"] + ours["data"]
        if mine != theirs:
            print(f"{name}: differs from nasm\n  ours {mine}\n  nasm {theirs}")
            bad += 1
            continue
        golden = os.path.join(TESTS, name + ".hex")
        record = f"code {ours['code']}\ndata {ours['data']}\nentry {ours['entry']:#x}\n"
        if not update and not os.path.exists(golden):
            print(f"{name}: no {os.path.relpath(golden, ROOT)}; run scripts/asm_test.py --update")
            bad += 1
            continue
        if update:
            with open(golden, "w") as f:
                f.write(record)
            print(f"{name}: wrote {os.path.relpath(golden, ROOT)}")
        else:
            with open(golden) as f:
                if f.read() != record:
                    print(f"{name}: differs from {os.path.relpath(golden, ROOT)}")
                    bad += 1
                    continue
        print(f"{name}: ok, {len(ours['code']) // 2} code bytes, {len(ours['data']) // 2} data "
              f"bytes, matches nasm and golden")
    return 1 if bad else 0


def test_errors(tmp):
    bad = 0
    count = 0
    with open(os.path.join(TESTS, "errors.txt")) as f:
        cases = [l.rstrip("\n") for l in f if l.strip() and not l.startswith("#")]
    for case in cases:
        src, want = case.split(" ==> ")
        path = os.path.join(tmp, "err.s")
        with open(path, "w") as f:
            f.write("start:\n" + src.replace("\\n", "\n") + "\n")
        out = asmc(path, "--scan")
        count += 1
        if not out["err"] or want not in out["err"]:
            print(f"errors: {src!r}: want {want!r}, got {out['err']!r}")
            bad += 1
    print(f"errors: {count - bad}/{count} rejected with the expected message")
    return 1 if bad else 0


def test_scan():
    cases = {"cd80": True, "f4": True, "0f05": True, "0f01d0": True, "fa": True, "48cf": True,
             "0f22d8": True, "0f30": True, "ec": True, "0f0b": True, "cc": True,
             "4889d8": False, "e800000000": False, "c3": False, "0f8400000000": False}
    bad = 0
    for hx, forbidden in cases.items():
        r = run([ASMC, "--scan-hex", hx])
        got = r.returncode != 0
        if got != forbidden:
            print(f"scan: {hx}: expected {'rejected' if forbidden else 'accepted'}")
            bad += 1
    print(f"scan: {len(cases) - bad}/{len(cases)} byte patterns classified")
    return 1 if bad else 0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--update", action="store_true", help="rewrite tests/asm/*.hex")
    args = p.parse_args()
    if not os.path.exists(ASMC):
        raise SystemExit(f"missing {ASMC}; run make asm-test")
    with tempfile.TemporaryDirectory() as tmp:
        fails = test_corpus(tmp) + test_programs(tmp, args.update) + test_errors(tmp) + test_scan()
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
