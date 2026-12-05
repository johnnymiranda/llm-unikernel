#!/usr/bin/env python3
"""Training data and evaluation for the model writing its own tools.

build: every training sample is a conversation the kernel itself produced.
  For a task from training/tool_tasks.py, the reference listing goes through
  the kernel's real define_tool (with examples) and call_tool, and the
  kernel's own replies become the tool turns. A sample enters the set only
  if the sandbox accepted the tool and returned the reference answer. The
  system prompt is the kernel's (`agentprompt`), byte for byte.

    python3 scripts/agent_data.py build --iso build/llm-unikernel.iso --n 400

eval: ask the agent (a model ISO) to write each held-out tool, then test
  what it defined with hidden cases through toolcall. Reports, per task,
  whether a tool was defined, whether it is correct, and whether the reply
  states the right result.

    python3 scripts/agent_data.py eval --iso build/llm-unikernel-model.iso
"""

import argparse
import json
import os
import random
import re
import socket
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "training"))
import tool_tasks as T  # noqa: E402

OUT = os.path.join(ROOT, "training", "out")


class VM:
    def __init__(self, iso, mem="4096M"):
        self.sock_path = os.path.join(ROOT, "build", f"agentdata-{os.getpid()}.sock")
        if os.path.exists(self.sock_path):
            os.remove(self.sock_path)
        accel = "kvm" if os.access("/dev/kvm", os.W_OK) else "tcg"
        self.proc = subprocess.Popen(
            ["qemu-system-x86_64", "-machine", f"q35,accel={accel}",
             "-cpu", "host" if accel == "kvm" else "max", "-m", mem, "-cdrom", iso,
             "-display", "none", "-nic", "none", "-no-reboot", "-monitor", "none",
             "-chardev", f"socket,id=s,path={self.sock_path},server=on,wait=on",
             "-serial", "chardev:s"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.s = None
        for _ in range(600):
            try:
                self.s = socket.socket(socket.AF_UNIX)
                self.s.connect(self.sock_path)
                break
            except OSError:
                self.s = None
                time.sleep(0.05)
        if not self.s:
            raise SystemExit("no serial socket")
        self.log = []
        self.until("llm-unikernel> ", 180)

    def until(self, needle, timeout):
        data, end = b"", time.time() + timeout
        while needle.encode() not in data:
            self.s.settimeout(max(0.1, end - time.time()))
            try:
                chunk = self.s.recv(65536)
            except socket.timeout:
                if time.time() > end:
                    raise TimeoutError(data.decode(errors="replace")[-1500:])
                continue
            if not chunk:
                raise EOFError(data.decode(errors="replace")[-1500:])
            data += chunk
        text = data.decode(errors="replace").replace("\r", "")
        self.log.append(text)
        return text

    def cmd(self, line, needle="llm-unikernel> ", timeout=60):
        self.s.sendall(line.encode() + b"\r")
        return self.until(needle, timeout)

    def toolcall(self, call):
        """The result text of one tool call, as the model would get it."""
        out = self.cmd("toolcall " + json.dumps(call))
        lines = out.split("\n")
        i = next(k for k, l in enumerate(lines) if l.startswith("tool>"))
        res = []
        for l in lines[i + 1:]:
            if l.startswith("llm-unikernel>"):
                break
            res.append(l[7:] if l.startswith("       ") else l)
        return "\n".join(res).strip()

    def close(self):
        self.proc.kill()
        self.proc.wait()


def system_prompt(vm):
    out = vm.cmd("agentprompt")
    return out.split("agentprompt-begin\n", 1)[1].split("\nagentprompt-end", 1)[0]


def args_text(a, b, c, fam):
    used = 3 if any(x in T.TASKS[fam][0] for x in (" c", "c,", "and c", "to c")) else (
        2 if " b" in T.TASKS[fam][0] or "b)" in T.TASKS[fam][0] else 1)
    parts = [f"a={a}", f"b={b}", f"c={c}"][:used]
    return ", ".join(parts), used


FLIP = {"jge": "jl", "jl": "jge", "jle": "jg", "jg": "jle", "je": "jne", "jne": "je",
        "ja": "jbe", "jbe": "ja", "jb": "jae", "jae": "jb"}
ARITH = {"add": "sub", "sub": "add", "imul": "add", "shl": "shr", "shr": "shl", "sar": "shl"}
REGS = [("rsi", "rdx"), ("rdi", "rsi"), ("rdx", "rdi")]


def mutate(listing, rng):
    """A plausible wrong first attempt: one realistic mistake in an otherwise
    correct listing (a flipped jump, the wrong operation, the wrong
    register, a dropped instruction, a typo, a missing halt_guest)."""
    lines = listing.rstrip("\n").split("\n")
    body = [i for i, l in enumerate(lines) if l.startswith("    ")]
    kind = rng.choice(["flip", "arith", "reg", "drop", "typo", "nohalt"])
    for i in rng.sample(body, len(body)):
        op = lines[i].split()[0]
        if kind == "flip" and op in FLIP:
            lines[i] = lines[i].replace(op, FLIP[op], 1)
        elif kind == "arith" and op in ARITH:
            lines[i] = lines[i].replace(op, ARITH[op], 1)
        elif kind == "reg" and op not in ("call",) and "," in lines[i]:
            x, y = rng.choice(REGS)
            if x in lines[i]:
                lines[i] = lines[i].replace(x, y)
            elif y in lines[i]:
                lines[i] = lines[i].replace(y, x)
            else:
                continue
        elif kind == "drop" and op != "call" and len(body) > 2:
            del lines[i]
        elif kind == "typo" and op not in ("call",):
            lines[i] = lines[i].replace(op, op[:-1] if len(op) > 2 else op + "x", 1)
        elif kind == "nohalt" and op == "call":
            del lines[i]
        else:
            continue
        return "\n".join(lines) + "\n"
    return None


def build(a):
    rng = random.Random(a.seed)
    fams = [f for f in T.TASKS if f not in T.HOLDOUT]
    vm = VM(a.iso)
    sysp = system_prompt(vm)
    os.makedirs(OUT, exist_ok=True)
    kept = rejected = repaired = 0
    with open(a.out, "w") as f:
        for i in range(a.n):
            fam = fams[i % len(fams)]
            desc, ref, listing = T.TASKS[fam]
            name = fam if rng.random() < 0.6 else rng.choice(["my_", "calc_", "get_"]) + fam
            x, y, z = T.args_for(fam, rng)
            atext, used = args_text(x, y, z, fam)
            ex = []
            for _ in range(2):
                p, q, r = T.args_for(fam, rng)
                ex.append([p, q, r, ref(p, q, r)])
            if rng.random() < a.repair_frac:
                p, q, r = T.args_for(fam, rng)
                ex.append([p, q, r, ref(p, q, r)])
            define = {"name": "define_tool", "arguments": {
                "name": name, "description": desc, "listing": listing, "examples": ex}}
            # Some samples start with a wrong attempt; the kernel's real error
            # text is the tool turn, and the next turn is the fix. This is the
            # part the model has to learn to stop resubmitting the same listing.
            first = []
            if len(ex) == 3:
                for _ in range(8):
                    bad = mutate(listing, rng)
                    if bad is None or bad == listing:
                        continue
                    wrong = {"name": "define_tool", "arguments": dict(define["arguments"], listing=bad)}
                    r0 = vm.toolcall(wrong)
                    if r0.startswith("error"):
                        first = [{"role": "assistant", "tool_call": wrong}, {"role": "tool", "content": r0}]
                        break
                    vm.toolcall({"name": "delete_tool", "arguments": {"name": name}})
            r1 = vm.toolcall(define)
            if not r1.startswith("defined"):
                rejected += 1
                print(f"rejected {fam}: {r1[:200]}", file=sys.stderr)
                continue
            call = {"name": "call_tool", "arguments": {"name": name, "a": x, "b": y, "c": z}}
            r2 = vm.toolcall(call)
            want = ref(x, y, z)
            if r2 != f"result: {want}":
                rejected += 1
                print(f"rejected {fam} call: {r2[:200]} want {want}", file=sys.stderr)
                vm.toolcall({"name": "delete_tool", "arguments": {"name": name}})
                continue
            vm.toolcall({"name": "delete_tool", "arguments": {"name": name}})
            user = rng.choice(T.PHRASINGS).format(name=name, desc=desc, args=atext)
            final = rng.choice([f"{name} returned {want}.", f"The tool returned {want}.",
                                f"{name}({atext}) = {want}."])
            f.write(json.dumps({"system": sysp, "family": fam, "turns": [
                {"role": "user", "content": user}] + first + [
                {"role": "assistant", "tool_call": define},
                {"role": "tool", "content": r1},
                {"role": "assistant", "tool_call": call},
                {"role": "tool", "content": r2},
                {"role": "assistant", "content": final},
            ]}) + "\n")
            kept += 1
            repaired += bool(first)
            if kept % 50 == 0:
                print(f"{kept} samples", file=sys.stderr)
    vm.close()
    print(f"build: {kept} samples kept ({repaired} start with a wrong attempt the kernel "
          f"rejected), {rejected} rejected by the sandbox, written to "
          f"{os.path.relpath(a.out, ROOT)}")


def evaluate(a, families=None, log_path=None):
    rng = random.Random(a.seed + 1)
    vm = VM(a.iso)
    vm.cmd(f"temp {a.temp}")
    rows = []
    for fam in families or T.HOLDOUT:
        for k in range(a.per):
            desc, ref, _ = T.TASKS[fam]
            name = f"{fam}{k}"
            x, y, z = T.args_for(fam, rng)
            atext, used = args_text(x, y, z, fam)
            want = ref(x, y, z)
            prompt = T.PHRASINGS[k % len(T.PHRASINGS)].format(name=name, desc=desc, args=atext)
            vm.cmd("agent", "you> ", 300)
            out = vm.cmd(prompt, "you> ", 900)
            vm.cmd("/exit", "llm-unikernel> ", 60)
            tools = vm.toolcall({"name": "list_tools", "arguments": {}})
            defined = re.search(rf"^{re.escape(name)}\(a, b, c\)", tools, re.M) is not None
            correct = False
            if defined:
                correct = True
                for _ in range(5):
                    p, q, r = T.args_for(fam, rng)
                    res = vm.toolcall({"name": "call_tool", "arguments": {"name": name, "a": p, "b": q, "c": r}})
                    if res != f"result: {ref(p, q, r)}":
                        correct = False
                        break
                vm.toolcall({"name": "delete_tool", "arguments": {"name": name}})
            last = out.rsplit("tool>", 1)[-1]
            reported = str(want) in last.split("\n", 2)[-1] if "tool>" in out else str(want) in out
            rows.append((fam, defined, correct, reported))
            print(f"{fam:9s} defined={int(defined)} correct={int(correct)} reported={int(reported)}",
                  flush=True)
    vm.close()
    if log_path:
        with open(log_path, "a") as f:
            f.write("".join(vm.log))
    n = len(rows)
    print(f"{'practice' if families else 'eval'}: {n} tasks  defined {sum(r[1] for r in rows)}/{n}  correct "
          f"{sum(r[2] for r in rows)}/{n}  reported the right result {sum(r[3] for r in rows)}/{n}")


def practice(a):
    """The agent attempts training-family tasks; the kernel logs each verified
    success as agent-sample. Never held-out families."""
    fams = [f for f in T.TASKS if f not in T.HOLDOUT]
    random.Random(a.seed).shuffle(fams)
    evaluate(a, fams[:a.families], a.log)


def family_of(name):
    """The task family a practice tool name belongs to (practice names tools
    `<family><k>`, build adds my_/calc_/get_ prefixes), or None."""
    base = re.sub(r"\d+$", "", name)
    for p in ("my_", "calc_", "get_"):
        if base.startswith(p) and base[len(p):] in T.TASKS:
            base = base[len(p):]
    return base if base in T.TASKS else None


def verify_sample(vm, row, rng):
    """Re-check a logged success against the reference. The kernel logs a turn
    when the tool passed the model's own examples, and those can be too weak
    (a squaring tool passes [-1 -> 1, 0 -> 0] for "a cubed"), so the last
    listing the model defined must also pass hidden cases from the reference
    before the turn is trained on. Returns why it was rejected, or None."""
    defines = [t["tool_call"] for t in row.get("turns", [])
               if t.get("role") == "assistant" and isinstance(t.get("tool_call"), dict)
               and t["tool_call"].get("name") == "define_tool"]
    if not defines:
        return "no define_tool"
    args = defines[-1].get("arguments", {})
    fam = family_of(str(args.get("name", "")))
    if not fam:
        return "unknown family"
    if fam in T.HOLDOUT:
        return "held-out family"
    ref = T.TASKS[fam][1]
    name = "verify_tool"
    r = vm.toolcall({"name": "define_tool", "arguments": dict(args, name=name)})
    if not r.startswith("defined"):
        return "does not define: " + r[:80]
    bad = None
    for _ in range(8):
        p, q, z = T.args_for(fam, rng)
        got = vm.toolcall({"name": "call_tool", "arguments": {"name": name, "a": p, "b": q, "c": z}})
        if got != f"result: {ref(p, q, z)}":
            bad = f"{fam}({p}, {q}, {z}) gave {got!r}, want {ref(p, q, z)}"
            break
    vm.toolcall({"name": "delete_tool", "arguments": {"name": name}})
    return bad


def harvest(a):
    """agent-sample lines from logs -> training rows, with the kernel's own
    system prompt. Each sample is re-verified against the reference with
    hidden cases (verify_sample); one that touches a held-out family is
    dropped, so the eval stays held out."""
    vm = VM(a.iso)
    sysp = system_prompt(vm)
    rng = random.Random(a.seed)
    kept = dropped = wrong = 0
    with open(a.out, "w") as out:
        for path in a.logs:
            for line in open(path, errors="replace"):
                if not line.startswith("agent-sample "):
                    continue
                try:
                    row = json.loads(line[len("agent-sample "):])
                except json.JSONDecodeError:
                    dropped += 1
                    continue
                text = json.dumps(row).lower()
                if any(h in text for h in T.HOLDOUT):
                    dropped += 1
                    continue
                why = verify_sample(vm, row, rng)
                if why:
                    wrong += 1
                    print(f"rejected: {why}", file=sys.stderr)
                    continue
                row["system"] = sysp
                out.write(json.dumps(row) + "\n")
                kept += 1
    vm.close()
    print(f"harvest: {kept} of the model's own successes kept, {wrong} failed the hidden "
          f"cases, {dropped} dropped, written to {os.path.relpath(a.out, ROOT)}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="mode", required=True)
    b = sub.add_parser("build")
    b.add_argument("--iso", default=os.path.join(ROOT, "build", "llm-unikernel.iso"))
    b.add_argument("--n", type=int, default=400)
    b.add_argument("--seed", type=int, default=1)
    b.add_argument("--repair-frac", type=float, default=0.5)
    b.add_argument("--out", default=os.path.join(OUT, "agent_sft.jsonl"))
    e = sub.add_parser("eval")
    e.add_argument("--iso", default=os.path.join(ROOT, "build", "llm-unikernel-model.iso"))
    e.add_argument("--per", type=int, default=2)
    e.add_argument("--temp", type=int, default=0)
    e.add_argument("--seed", type=int, default=1)
    p = sub.add_parser("practice")
    p.add_argument("--iso", default=os.path.join(ROOT, "build", "llm-unikernel-model.iso"))
    p.add_argument("--per", type=int, default=2)
    p.add_argument("--families", type=int, default=12)
    p.add_argument("--temp", type=int, default=700)
    p.add_argument("--seed", type=int, default=2)
    p.add_argument("--log", default=os.path.join(OUT, "practice.log"))
    h = sub.add_parser("harvest")
    h.add_argument("--iso", default=os.path.join(ROOT, "build", "llm-unikernel.iso"))
    h.add_argument("--out", default=os.path.join(OUT, "agent_harvest.jsonl"))
    h.add_argument("--seed", type=int, default=3)
    h.add_argument("logs", nargs="+")
    a = ap.parse_args()
    {"build": build, "eval": evaluate, "practice": practice, "harvest": harvest}[a.mode](a)


if __name__ == "__main__":
    main()
