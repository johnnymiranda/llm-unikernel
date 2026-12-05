#!/usr/bin/env python3
"""The host half of the model editing its own kernel.

The model, in `agent` mode, reads the kernel's embedded source and calls
propose_patch. The kernel only checks that the patch would apply and prints
it on serial as `kernel-patch {json}`. This script:

  1. builds the model ISO from this checkout and boots it under QEMU,
  2. gives the agent a task (or, with --scripted, proposes patches itself),
  3. on each kernel-patch: stops the VM, applies the patch on a local branch,
     and runs the gates: make iso efi-img asm-test, scripts/boot_test.py,
     make test-llm,
  4. if every gate passes, commits it on the branch and boots the patched
     kernel; otherwise reverts it,
  5. tells the model the outcome by saving it as a note (remember), so the
     next conversation knows.

Nothing is pushed and nothing touches main: the result is a local branch
`selfpatch/<time>` to review.

    python3 scripts/selfpatch.py --model-bin /path/model.bin --task "..." [--rounds 3]
    python3 scripts/selfpatch.py --model-bin build/model.bin --scripted   # loop self-test
"""

import argparse
import json
import os
import socket
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BUILD = os.path.join(ROOT, "build")
ISO = os.path.join(BUILD, "llm-unikernel-model.iso")

# --scripted: what the model would propose. The first passes every gate; the
# second breaks the link and must be reverted.
SCRIPTED = [
    {"path": "kernel/main.c", "find": "help lists the commands.",
     "replace": "help lists the commands (a line the model patched).",
     "reason": "say on the boot screen that the model patched it"},
    {"path": "kernel/main.c", "find": "void kernel_main(const struct boot_info *info) {",
     "replace": "void kernel_main_renamed(const struct boot_info *info) {",
     "reason": "a patch that cannot link, to prove the gates revert it"},
]


def log(msg):
    print(f"selfpatch: {msg}", flush=True)


def run(cmd, timeout=1800):
    r = subprocess.run(cmd, cwd=ROOT, shell=True, capture_output=True, text=True, timeout=timeout)
    return r.returncode, (r.stdout + r.stderr)


class VM:
    def __init__(self):
        self.sock_path = os.path.join(BUILD, "selfpatch.sock")
        if os.path.exists(self.sock_path):
            os.remove(self.sock_path)
        accel = "kvm" if os.access("/dev/kvm", os.W_OK) else "tcg"
        self.proc = subprocess.Popen(
            ["qemu-system-x86_64", "-machine", f"q35,accel={accel}",
             "-cpu", "host" if accel == "kvm" else "max", "-m", "4096M", "-cdrom", ISO,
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
            raise SystemExit("selfpatch: no serial socket")
        self.boot_text = self.until(["llm-unikernel> "], 180)[1]

    def until(self, needles, timeout):
        data, end = b"", time.time() + timeout
        while True:
            text = data.decode(errors="replace")
            for n in needles:
                if n in text:
                    return n, text
            self.s.settimeout(max(0.1, end - time.time()))
            try:
                chunk = self.s.recv(65536)
            except socket.timeout:
                if time.time() > end:
                    return None, text
                continue
            if not chunk:
                return None, text
            data += chunk

    def send(self, line):
        self.s.sendall(line.encode() + b"\r")

    def close(self):
        self.proc.kill()
        self.proc.wait()


def find_patch(text):
    for line in text.splitlines():
        if line.startswith("kernel-patch "):
            return json.loads(line[len("kernel-patch "):])
    return None


def apply(patch):
    path = os.path.join(ROOT, patch["path"])
    with open(path) as f:
        src = f.read()
    if src.count(patch["find"]) != 1:
        return f"find occurs {src.count(patch['find'])} times in {patch['path']} on the host"
    with open(path, "w") as f:
        f.write(src.replace(patch["find"], patch["replace"]))
    return None


GATES = [
    ("build", "make iso efi-img"),
    ("assembler", "make asm-test"),
    ("boot", "BOOT_TEST_PONG_SECONDS=2 python3 scripts/boot_test.py --firmware bios --profile qemu"),
    ("model engine", "make test-llm"),
]


def gates():
    for name, cmd in GATES:
        code, out = run(cmd)
        if code != 0:
            lines = [l for l in out.splitlines() if l.strip()]
            # The model needs the error, not the end of a long command line.
            errs = [l for l in lines if any(k in l for k in ("error", "undefined reference",
                                                             "FAIL", "missing", "timed out"))]
            tail = "\n".join(errs[-4:] if errs else lines[-4:])[-600:]
            return name, tail
    return None, ""


def build_iso(model_bin):
    code, out = run(f"make iso-model MODEL_BIN={model_bin} MODEL_GGUF=")
    if code != 0:
        raise SystemExit("selfpatch: the model ISO does not build:\n" + out[-2000:])


def note_json(text):
    return json.dumps({"name": "remember", "arguments": {"note": text[:190]}})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-bin", required=True)
    ap.add_argument("--task", default="Read your own kernel source and propose one small, safe "
                    "improvement to it with propose_patch.")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--scripted", action="store_true", help="propose SCRIPTED patches instead of the model")
    a = ap.parse_args()

    code, branch_out = run("git rev-parse --abbrev-ref HEAD")
    base = branch_out.strip()
    branch = time.strftime("selfpatch/%Y%m%d-%H%M%S")
    code, out = run(f"git checkout -q -b {branch}")
    if code != 0:
        raise SystemExit("selfpatch: needs a clean git checkout:\n" + out)
    log(f"on branch {branch} (from {base}); nothing is pushed")

    notes = []
    results = []
    for rnd in range(1, a.rounds + 1):
        build_iso(a.model_bin)
        vm = VM()
        if rnd > 1 and "a line the model patched" in vm.boot_text:
            log("the booted kernel shows the patched line")
        for n in notes:
            vm.send("toolcall " + note_json(n))
            vm.until(["llm-unikernel> "], 30)
        notes = []
        if a.scripted:
            if rnd > len(SCRIPTED):
                vm.close()
                break
            vm.send("toolcall " + json.dumps({"name": "propose_patch", "arguments": SCRIPTED[rnd - 1]}))
            _, text = vm.until(["llm-unikernel> "], 30)
        else:
            vm.send("agent")
            vm.until(["you> "], 300)
            vm.send(a.task)
            _, text = vm.until(["kernel-patch ", "[stopped after"], 1800)
            if "kernel-patch " in text:
                _, more = vm.until(["you> "], 600)
                text += more
        vm.close()
        patch = find_patch(text)
        if not patch:
            log(f"round {rnd}: the model proposed no patch")
            results.append((rnd, "none", ""))
            break
        log(f"round {rnd}: patch {patch['id']} to {patch['path']}: {patch['reason']}")
        err = apply(patch)
        if err:
            notes.append(f"kernel patch to {patch['path']} ({patch['reason']}) did not apply: {err}")
            results.append((rnd, "did not apply", err))
            continue
        failed, tail = gates()
        if failed:
            run(f"git checkout -- {patch['path']}")
            log(f"round {rnd}: the {failed} gate failed; reverted")
            notes.append(f"kernel patch to {patch['path']} ({patch['reason']}) failed the {failed} "
                         f"tests and was reverted. last output: {tail[-120:]}")
            results.append((rnd, f"failed {failed}", tail))
        else:
            msg = f"selfpatch {patch['id']}: {patch['reason']}"
            run(f"git commit -q -am {json.dumps(msg)}")
            _, sha = run("git rev-parse --short HEAD")
            log(f"round {rnd}: every gate passed; committed {sha.strip()} and booting it")
            notes.append(f"kernel patch to {patch['path']} ({patch['reason']}) passed every test and "
                         f"you are running it now (commit {sha.strip()}).")
            results.append((rnd, "applied", sha.strip()))

    # One last boot so the model's notes about the final round are saved and
    # the running kernel is the branch head.
    patched = False
    if notes:
        build_iso(a.model_bin)
        vm = VM()
        for n in notes:
            vm.send("toolcall " + note_json(n))
            vm.until(["llm-unikernel> "], 30)
        patched = "a line the model patched" in vm.boot_text
        vm.close()
        if a.scripted:
            log("final kernel shows the patched line" if patched else "final kernel lacks the patched line")
    log(f"done on branch {branch}:")
    for rnd, what, detail in results:
        log(f"  round {rnd}: {what} {detail.splitlines()[0] if detail else ''}")
    run(f"git checkout -q {base}")
    log(f"back on {base}; review with: git log {base}..{branch}")
    if a.scripted:
        want = [r[1] for r in results]
        ok = want[:2] == ["applied", "failed build"] and patched
        sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
