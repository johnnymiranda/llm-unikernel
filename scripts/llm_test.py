#!/usr/bin/env python3
"""The model engine inside the kernel, against the same engine on the host.

Packs a random tiny Qwen3-shaped model (tools/pack_model.py --synthetic),
boots the kernel with it as module "model" under QEMU, runs `llmtest`
(greedy decoding from fixed token ids, printing every token and its logit),
and requires the same tokens and logits as build/host/llm_host. It then
opens `chat` long enough to see `you>`, and runs `llbench` (fixed prompt,
temperature 0, seed 1). The greedy token ids must match the host. The
timing lines are printed, not asserted: rates depend on the machine.

That proves the kernel side: SSE/AVX enabled, the module bound, the KV
cache allocated, and the engine's arithmetic unchanged by the freestanding
build. The engine itself is checked against llama.cpp on the real model
(docs/DESIGN.md).

Needs build/llm-unikernel-tiny.iso (make test-llm builds it) and build/host/llm_host.
Under TCG it uses -cpu max, which has AVX2 and FMA.
"""

import os
import socket
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BUILD = os.path.join(ROOT, "build")
TINY = os.environ.get("LLM_TEST_BIN", os.path.join(BUILD, "tiny.bin"))
ISO = os.environ.get("LLM_TEST_ISO", os.path.join(BUILD, "llm-unikernel-tiny.iso"))
IDS = "1,2,3,256,257,40,41,42"
STEPS = 24


def main():
    host = os.path.join(BUILD, "host", "llm_host")
    want = subprocess.run([host, TINY, "llmtest", str(STEPS), IDS],
                          capture_output=True, text=True, check=True).stdout.strip()
    want_bench = subprocess.run([host, TINY, "llbench"],
                                capture_output=True, text=True, check=True).stdout.strip()
    accel = os.environ.get("BOOT_TEST_ACCEL") or ("kvm" if os.access("/dev/kvm", os.W_OK) else "tcg")
    cpu = "host" if accel == "kvm" else "max"
    sock_path = os.path.join(BUILD, "llm-test.sock")
    if os.path.exists(sock_path):
        os.remove(sock_path)
    proc = subprocess.Popen(
        ["qemu-system-x86_64", "-machine", f"q35,accel={accel}", "-cpu", cpu, "-m", "1024M",
         "-cdrom", ISO, "-display", "none", "-nic", "none", "-no-reboot", "-monitor", "none",
         "-chardev", f"socket,id=s,path={sock_path},server=on,wait=on", "-serial", "chardev:s"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        s = None
        for _ in range(600):
            try:
                s = socket.socket(socket.AF_UNIX)
                s.connect(sock_path)
                break
            except OSError:
                s = None
                time.sleep(0.05)
        if s is None:
            raise SystemExit("llm-test: no serial socket")
        t_boot = time.time()

        def until(needle, timeout):
            data, end = b"", time.time() + timeout
            while needle.encode() not in data:
                s.settimeout(max(0.1, end - time.time()))
                try:
                    chunk = s.recv(65536)
                except socket.timeout:
                    if time.time() > end:
                        raise SystemExit(f"llm-test: timed out waiting for {needle!r}:\n"
                                         + data.decode(errors="replace")[-2000:])
                    continue
                if not chunk:
                    raise SystemExit("llm-test: serial closed")
                data += chunk
            return data.decode(errors="replace")

        boot = until("llm-unikernel> ", 120)
        shell_s = time.time() - t_boot
        line = [l for l in boot.splitlines() if l.startswith("model ")]
        if not line or "not loaded" in line[0]:
            raise SystemExit(f"llm-test: model did not load:\n{boot}")
        s.sendall(b"chat\r")
        until("you> ", 30)
        you_s = time.time() - t_boot
        s.sendall(b"/exit\r")
        until("llm-unikernel> ", 30)
        t0 = time.time()
        s.sendall(f"llmtest {STEPS} {IDS}\r".encode())
        out = until("llm-unikernel> ", 600)
        # The first llmtest line is the shell echoing the command.
        got = [l.strip() for l in out.splitlines() if l.startswith("llmtest ") and ":" in l][0]
        if got != want:
            raise SystemExit(f"llm-test: kernel and host differ\n  kernel {got}\n  host   {want}")
        s.sendall(b"llbench\r")
        bout = until("llm-unikernel> ", 180)
        metrics = [l.strip() for l in bout.splitlines() if l.startswith("llbench shell_cs ")]
        tokens = [l.strip() for l in bout.splitlines() if l.startswith("llbench tokens ")]
        if not metrics or not tokens:
            raise SystemExit(f"llm-test: llbench produced no result:\n{bout}")
        if tokens[0] != want_bench:
            raise SystemExit(f"llm-test: llbench tokens differ\n  kernel {tokens[0]}\n  host   {want_bench}")
        want_q4 = subprocess.run([host, TINY, "q4llmtest", str(STEPS), IDS],
                                 capture_output=True, text=True, check=True).stdout.strip()
        s.sendall(b"quant 4\r")
        until("llm-unikernel> ", 60)
        s.sendall(f"llmtest {STEPS} {IDS}\r".encode())
        qout = until("llm-unikernel> ", 600)
        qgot = [l.strip() for l in qout.splitlines() if l.startswith("llmtest ") and ":" in l]
        if not qgot or qgot[0] != want_q4:
            raise SystemExit("llm-test: quant 4 tokens differ\n  kernel "
                             + (qgot[0] if qgot else "<none>") + "\n  host   " + want_q4)
        want_q2 = subprocess.run([host, TINY, "q2llmtest", str(STEPS), IDS],
                                 capture_output=True, text=True, check=True).stdout.strip()
        s.sendall(b"quant 2\r")
        until("llm-unikernel> ", 60)
        s.sendall(f"llmtest {STEPS} {IDS}\r".encode())
        q2out = until("llm-unikernel> ", 600)
        q2got = [l.strip() for l in q2out.splitlines() if l.startswith("llmtest ") and ":" in l]
        if not q2got or q2got[0] != want_q2:
            raise SystemExit("llm-test: quant 2 tokens differ\n  kernel "
                             + (q2got[0] if q2got else "<none>") + "\n  host   " + want_q2)
        print(f"llm-test [{accel}, -cpu {cpu}]: {line[0].strip()}")
        print(f"llm-test: {STEPS} greedy tokens and logits identical to the host build "
              f"({time.time() - t0:.1f} s)")
        print("llm-test: quant 4 tokens identical to the host 4-bit path")
        print("llm-test: quant 2 tokens identical to the host 2-bit path")
        print(f"llm-test: boot shell {shell_s:.3f}s you {you_s:.3f}s")
        print(f"llm-test: {metrics[0]}")
    finally:
        proc.kill()
        proc.wait()


if __name__ == "__main__":
    main()
