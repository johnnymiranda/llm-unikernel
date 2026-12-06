#!/usr/bin/env python3
"""The model engine inside the kernel, against the same engine on the host.

Packs a random tiny Qwen3-shaped model (tools/pack_model.py --synthetic),
boots the kernel with it as module "model" under QEMU, runs `llmtest`
(greedy decoding from fixed token ids, printing every token and its logit),
and requires the same tokens and logits as build/host/llm_host. That proves
the kernel side: SSE/AVX enabled, the module bound, the KV cache allocated,
and the engine's arithmetic unchanged by the freestanding build. The
engine itself is checked against llama.cpp on the real model (docs/DESIGN.md).

Needs build/llm-unikernel-tiny.iso and build/host/llm_host. A fresh tree has
neither. `make llm_test` builds the host binary and the tiny ISO, then runs
this script. `make test-llm` also runs the host prefill check.
Under TCG it uses -cpu max, which has AVX2 and FMA.
"""

import os
import socket
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BUILD = os.path.join(ROOT, "build")
TINY = os.path.join(BUILD, "tiny.bin")
ISO = os.path.join(BUILD, "llm-unikernel-tiny.iso")
IDS = "1,2,3,256,257,40,41,42"
STEPS = 24


def main():
    host = os.path.join(BUILD, "host", "llm_host")
    missing = [path for path in (host, TINY, ISO) if not os.path.exists(path)]
    if missing:
        raise SystemExit("missing " + ", ".join(missing) + "; run make llm_test")
    want = subprocess.run([host, TINY, "llmtest", str(STEPS), IDS],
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
        line = [l for l in boot.splitlines() if l.startswith("model ")]
        if not line or "not loaded" in line[0]:
            raise SystemExit(f"llm-test: model did not load:\n{boot}")
        t0 = time.time()
        s.sendall(f"llmtest {STEPS} {IDS}\r".encode())
        out = until("llm-unikernel> ", 600)
        # The first llmtest line is the shell echoing the command.
        got = [l.strip() for l in out.splitlines() if l.startswith("llmtest ") and ":" in l][0]
        if got != want:
            raise SystemExit(f"llm-test: kernel and host differ\n  kernel {got}\n  host   {want}")
        print(f"llm-test [{accel}, -cpu {cpu}]: {line[0].strip()}")
        print(f"llm-test: {STEPS} greedy tokens and logits identical to the host build "
              f"({time.time() - t0:.1f} s)")
    finally:
        proc.kill()
        proc.wait()


if __name__ == "__main__":
    main()
