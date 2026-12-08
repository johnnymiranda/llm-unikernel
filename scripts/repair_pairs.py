#!/usr/bin/env python3
"""Harvest repair pairs from the real sandbox (docs/TRAINING.md, source 4).

Take the short closed-loop games, break one line at a time,
send each broken listing to the kernel with `load` and the original line as
its scripted `;patch`, and run `repair user`. The kernel runs it in ring 3,
records the fault (vector, CR2, line), applies the patch, reruns, and prints
a `repair-pair {json}` line. Pairs are written to training/out/ (gitignored).

    python3 scripts/repair_pairs.py [--out training/out/repair_pairs.jsonl]

Needs build/llm-unikernel.iso and qemu-system-x86_64; uses KVM when it can.
"""

import argparse
import json
import os
import re
import socket
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ISO = os.path.join(ROOT, "build", "llm-unikernel.iso")
SEEDS = [
    ("tap", os.path.join(ROOT, "training", "seeds", "tap.s")),
    ("swing", os.path.join(ROOT, "training", "seeds", "swing.s")),
]

# One-line breakages of `mov REG, IMM`. Seeds never touch r15, which the
# sandbox zeroes at entry, so [r15] is a null dereference and r15 a zero
# divisor. Each mutation names the failure it is meant to produce.
MUTATIONS = [
    ("null", lambda reg, imm: f"mov {reg}, [r15]"),
    ("divzero", lambda reg, imm: "div r15"),
    ("codewrite", lambda reg, imm: f"mov qword [start], {reg}"),
    ("nolabel", lambda reg, imm: f"mov {reg}, [{reg}_value]"),
    ("badreg", lambda reg, imm: f"mov {reg}, ax"),
]

MOV_IMM = re.compile(r"^(\s*)mov\s+(r[a-z0-9]+),\s*([^\[\],]+?)\s*(;.*)?$")


def _with_patch(lines, idx, new_text):
    broken = list(lines)
    broken[idx] = new_text
    body = "\n".join(l for l in broken if not l.startswith(";patch"))
    return body.rstrip("\n") + f"\n;patch {idx + 1}: {lines[idx].strip()}\n"


def label_mutations(lines):
    """A duplicated `frame` and a data label renamed to the ABI name `ticks`."""
    for i, line in enumerate(lines):
        if line.startswith("wide:"):
            yield "reserved", i + 1, _with_patch(lines, i, "ticks: dq 0")
            break
    for i, line in enumerate(lines):
        if line.strip() == "mark:":
            yield "duplabel", i + 1, _with_patch(lines, i, "frame:")
            break


def mov_sites(lines, per_seed):
    """Divisor setups first, then other mov immediates. Not a rectangle's opening."""
    movs = [i for i, line in enumerate(lines) if MOV_IMM.match(line)]
    first = [i for i in movs if re.search(r"\bmov\s+r13\s*,", lines[i], re.I)]
    rest = [i for i in movs if i not in first]
    return (first + rest)[:per_seed]


def hygiene_rows(name, text):
    """Training pairs for the two label faults and for a nonzero divisor.

    The held-out line `mov r13, 9` is not a target. The prompt matches the
    kernel's assemble and divide wording so the replacement is one line.
    """
    lines = text.split("\n")
    rows = []
    for kind, line_no, listing in label_mutations(lines):
        original = lines[line_no - 1].strip()
        broken = listing.split("\n")[line_no - 1].strip()
        if kind == "reserved":
            why = "label name is a register, keyword, or ABI name: 'ticks'"
        else:
            why = "label defined twice: 'frame'"
        prompt = (
            "program did not assemble.\n"
            f"line {line_no}: {broken}\n"
            f"{why}\n"
            f"emit a replacement for line {line_no}, nothing else."
        )
        rows.append({
            "kind": "repair",
            "prompt": prompt,
            "repair": original,
            "source": "repair",
            "seed": name,
            "mutation": kind,
        })
    for i, line in enumerate(lines):
        match = re.match(r"\s*mov\s+r13\s*,\s*([0-9]+)\s*$", line)
        if not match or match.group(1) == "9":
            continue
        prompt = (
            "program failed.\n"
            f"line {i + 1}: div r13\n"
            "vector DE\n"
            "the divisor is zero, or the quotient does not fit.\n"
            f"emit a replacement for line {i + 1}, nothing else."
        )
        rows.append({
            "kind": "repair",
            "prompt": prompt,
            "repair": line.strip(),
            "source": "repair",
            "seed": name,
            "mutation": "divzero",
            "copies": 4,
        })
        break
    return rows


def game_error_rows():
    """One-line repairs for the assemble faults holdout games keep hitting.

    Each repair text is unique. `mov r13, 9` is the held-out divisor and
    is not a target. `wide` is the screen slot in the older seeds; the
    replacement names a label that the listing defined.
    """
    faults = [
        (4, "mov 40, rax", "cannot move into an immediate", "mov rax, 40", "immov"),
        (6, "mov 12, rdi", "cannot move into an immediate", "mov rdi, 12", "immov"),
        (8, "mov [span], rax",
         "operand size is unknown; write byte, dword, or qword before '['",
         "mov qword [span], rax", "size"),
        (9, "add [ball_y], rax",
         "operand size is unknown; write byte, dword, or qword before '['",
         "add qword [ball_y], rax", "size"),
        (11, "call fillrect, rax", "too many operands", "call fillrect", "calln"),
        (12, "call getkey, rdi", "too many operands", "call getkey", "calln"),
        (7, "mov rax, [missing]", "unknown label 'missing'", "mov rax, [span]", "nolabel"),
        (14, "mov rdx, [wide]", "unknown label 'wide'", "mov rdx, [span]", "nolabel"),
        (4, "div r13", "the divisor is zero, or the quotient does not fit.",
         "mov r13, 3", "divzero"),
        (5, "div r13", "the divisor is zero, or the quotient does not fit.",
         "mov r13, 11", "divzero"),
    ]
    rows = []
    for line_no, broken, why, repair, kind in faults:
        if kind == "divzero":
            prompt = (
                "program failed.\n"
                f"line {line_no}: {broken}\n"
                "vector DE\n"
                f"{why}\n"
                f"emit a replacement for line {line_no}, nothing else."
            )
        else:
            prompt = (
                "program did not assemble.\n"
                f"line {line_no}: {broken}\n"
                f"{why}\n"
                f"emit a replacement for line {line_no}, nothing else."
            )
        rows.append({
            "kind": "repair",
            "prompt": prompt,
            "repair": repair,
            "source": "repair",
            "seed": "game",
            "mutation": kind,
            "copies": 3,
        })
    return rows


def dialect_error_rows():
    """One-line repairs for the dialect faults from the round-10 gate.

    The broken line is what the assembler rejected. The repair is one
    instruction in the dialect. `mov r13, 9` is the held-out divisor and
    is not a target. Each repair text is unique.
    """
    reg16 = "register not in the dialect (64-, 32-, and 8-bit general registers only):"
    size = "operand size is unknown; write byte, dword, or qword before '['"
    regval = "register or keyword where a value was expected:"
    abi = "ABI name can only be the target of call:"
    faults = [
        (4, "mov dx, 40", f"{reg16} 'dx'", "mov edx, 40", "reg16"),
        (5, "mov DX, 18", f"{reg16} 'DX'", "mov edx, 18", "reg16"),
        (6, "mov Dx, 7", f"{reg16} 'Dx'", "mov rdx, 7", "reg16"),
        (7, "mov ax, 64", f"{reg16} 'ax'", "mov eax, 64", "reg16"),
        (8, "mov bx, 12", f"{reg16} 'bx'", "mov ebx, 12", "reg16"),
        (9, "mov cx, 90", f"{reg16} 'cx'", "mov ecx, 90", "reg16"),
        (10, "mov si, 16", f"{reg16} 'si'", "mov esi, 16", "reg16"),
        (11, "mov di, 24", f"{reg16} 'di'", "mov edi, 24", "reg16"),
        (12, "mov r8w, 4", f"{reg16} 'r8w'", "mov r8d, 4", "reg16"),
        (13, "mov r13w, 6", f"{reg16} 'r13w'", "mov r13d, 6", "reg16"),
        (14, "add dx, 2", f"{reg16} 'dx'", "add edx, 2", "reg16"),
        (15, "add word [span], 1", "16-bit operands are not in the dialect",
         "add qword [span], 1", "reg16"),
        (8, "mov [span], 4", size, "mov qword [span], 4", "size"),
        (9, "mov [bat_y], 280", size, "mov qword [bat_y], 280", "size"),
        (10, "add [dot_x], 6", size, "add qword [dot_x], 6", "size"),
        (11, "sub [tile_y], 2", size, "sub qword [tile_y], 2", "size"),
        (12, "cmp [pips], 1", size, "cmp qword [pips], 1", "size"),
        (13, "inc [pips]", size, "inc qword [pips]", "size"),
        (6, "mov rax, 3.5", "bad number", "mov rax, 3", "badnum"),
        (7, "mov rax, 2.0", "bad number", "mov rax, 2", "badnum"),
        (8, "mov rdi, 12px", "bad number", "mov rdi, 12", "badnum"),
        (9, "mov rsi, 8.25", "bad number", "mov rsi, 8", "badnum"),
        (10, "mov r8, 0xGG", "bad number", "mov r8, 0x101218", "badnum"),
        (11, "mov rcx, 1e2", "bad number", "mov rcx, 100", "badnum"),
        (20, "jmp quit", "unknown label 'quit'", "jmp frame", "nolabel"),
        (21, "jmp field", "unknown label 'field'", "jmp frame_end", "nolabel"),
        (14, "mov r8, field", "unknown label 'field'", "mov r8, 0x181410", "nolabel"),
        (15, "mov rdx, [quit]", "unknown label 'quit'", "mov rbx, [span]", "nolabel"),
        (16, "mov rax, quit", "unknown label 'quit'", "mov rax, 0", "nolabel"),
        (9, "mov rax, 4+r13", f"{regval} 'r13'", "mov rax, r13", "regval"),
        (10, "mov rdi, r13+8", f"{regval} 'r13'", "mov rdi, r13", "regval"),
        (11, "add rsi, 2+r13", f"{regval} 'r13'", "add rsi, r13", "regval"),
        (12, "mov qword [span], 1+r13", f"{regval} 'r13'", "mov qword [span], 1", "regval"),
        (18, "mov [left], [right]", "mov cannot take two memory operands",
         "mov rax, [right]", "twomem"),
        (19, "mov [bat_y], [dot_y]", "mov cannot take two memory operands",
         "mov rax, [dot_y]", "twomem"),
        (22, "add [dot_x], [vx]", "two memory operands", "mov rax, [vx]", "twomem"),
        (4, "mov rax, fb_width", f"{abi} 'fb_width'", "call fb_width", "abicall"),
        (5, "mov rdx, fb_height", f"{abi} 'fb_height'", "call fb_height", "abicall"),
        (30, "cmp rax, 'up'", "bad character constant", "cmp rax, 'a'", "char"),
        (31, "cmp rax, 'down'", "bad character constant", "cmp rax, 'z'", "char"),
        (32, "cmp rax, ''", "bad character constant", "cmp rax, 'o'", "char"),
        (33, 'cmp rax, "w"', "bad character constant", "cmp rax, 'e'", "char"),
        (34, "cmp rax, 'quit'", "bad character constant", "cmp rax, 'p'", "char"),
        (35, "jne not_cross", "unknown label 'not_cross'", "jne draw", "nolabel"),
        (36, "jmp not_cross", "unknown label 'not_cross'", "jmp keys", "nolabel"),
        (37, "call halt_guest", "the picture did not change", "jmp draw", "still"),
        (38, "jne no_cross", "unknown label 'no_cross'", "jne move", "nolabel"),
        (39, "jmp cross", "unknown label 'cross'", "jmp hit", "nolabel"),
        (40, "jne not_hit", "unknown label 'not_hit'", "jne y_hi", "nolabel"),
        (41, "cmp rax, 'flap'", "bad character constant", "cmp rax, 'f'", "char"),
        (42, "cmp rax, 'mark'", "bad character constant", "cmp rax, 'm'", "char"),
        (43, "cmp rax, 'lift'", "bad character constant", "cmp rax, 'l'", "char"),
    ]
    rows = []
    seen = set()
    for line_no, broken, why, repair, kind in faults:
        if repair in seen:
            raise RuntimeError(f"duplicate dialect repair {repair}")
        seen.add(repair)
        head = "program failed." if kind == "still" else "program did not assemble."
        prompt = (
            f"{head}\n"
            f"line {line_no}: {broken}\n"
            f"{why}\n"
            f"emit a replacement for line {line_no}, nothing else."
        )
        rows.append({
            "kind": "repair",
            "prompt": prompt,
            "repair": repair,
            "source": "repair",
            "seed": "dialect",
            "mutation": kind,
            "copies": 2,
        })
    return rows


def mutants(name, text, per_seed):
    del name
    lines = text.split("\n")
    yield from label_mutations(lines)
    sites = mov_sites(lines, per_seed)
    for i in sites:
        m = MOV_IMM.match(lines[i])
        indent, reg, imm = m.group(1), m.group(2), m.group(3)
        for kind, make in MUTATIONS:
            broken = list(lines)
            broken[i] = indent + make(reg, imm)
            body = "\n".join(l for l in broken if not l.startswith(";patch"))
            yield kind, i + 1, body.rstrip("\n") + f"\n;patch {i + 1}: {lines[i].strip()}\n"


class Kernel:
    def __init__(self, tmp):
        self.ser_path = os.path.join(tmp, "ser.sock")
        accel = "kvm" if os.access("/dev/kvm", os.W_OK) else "tcg"
        self.proc = subprocess.Popen(
            ["qemu-system-x86_64", "-machine", f"q35,accel={accel}", "-cpu", "qemu64",
             "-m", "1024M", "-cdrom", ISO, "-display", "none", "-nic", "none", "-no-reboot",
             "-chardev", f"socket,id=ser,path={self.ser_path},server=on,wait=on",
             "-serial", "chardev:ser"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for _ in range(200):
            try:
                self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                self.sock.connect(self.ser_path)
                break
            except OSError:
                time.sleep(0.05)
        self.read_until("llm-unikernel> ", 60)

    def read_until(self, needle, timeout):
        data = b""
        end = time.time() + timeout
        want = needle.encode()
        while want not in data:
            self.sock.settimeout(max(0.1, end - time.time()))
            try:
                chunk = self.sock.recv(65536)
            except socket.timeout:
                if time.time() > end:
                    raise TimeoutError(data[-400:])
                continue
            if not chunk:
                raise EOFError(data[-400:])
            data += chunk
        return data.decode(errors="replace")

    def repair(self, listing):
        self.sock.sendall(b"load\r")
        for line in listing.split("\n"):
            self.sock.sendall(line.encode() + b"\r")
        self.sock.sendall(b".end\r")
        self.read_until("llm-unikernel> ", 10)
        self.sock.sendall(b"repair user\r")
        return self.read_until("llm-unikernel> ", 60)

    def close(self):
        self.proc.kill()
        self.proc.wait()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=os.path.join(ROOT, "training", "out", "repair_pairs.jsonl"))
    p.add_argument("--per-seed", type=int, default=6, help="mov-immediate lines broken per seed")
    args = p.parse_args()
    if not os.path.exists(ISO):
        raise SystemExit(f"missing {ISO}; run make iso")
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    counts = {}
    total = fixed = 0
    with tempfile.TemporaryDirectory() as tmp, open(args.out, "w") as out:
        k = Kernel(tmp)
        try:
            for seed, path in SEEDS:
                with open(path) as f:
                    text = f.read()
                for kind, line, listing in mutants(seed, text, args.per_seed):
                    log = k.repair(listing)
                    pairs = [json.loads(l.split("repair-pair ", 1)[1])
                             for l in log.splitlines() if l.startswith("repair-pair ")]
                    vec = pairs[0]["fault"]["vector"] if pairs else "none"
                    counts[(kind, vec)] = counts.get((kind, vec), 0) + 1
                    for pair in pairs:
                        pair["seed"] = seed
                        pair["mutation"] = kind
                        out.write(json.dumps(pair) + "\n")
                        total += 1
                        fixed += pair["fixed"]
        finally:
            k.close()
    for (kind, vec), n in sorted(counts.items()):
        print(f"{kind:10s} -> {vec:8s} {n}")
    print(f"{total} pairs, {fixed} fixed, written to {os.path.relpath(args.out, ROOT)}")
    return 0 if total else 1


if __name__ == "__main__":
    sys.exit(main())
