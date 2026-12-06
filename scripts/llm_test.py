#!/usr/bin/env python3
"""The model engine inside the kernel, against the same engine on the host.

Boots the kernel with a packed model as module "model" under QEMU, runs
`llmtest` (greedy decoding from fixed token ids, printing every token and
its logit), and requires the same tokens and logits as build/host/llm_host.
That proves the kernel side: SSE/AVX enabled, the module bound, the KV cache
allocated, and the engine's arithmetic unchanged by the freestanding build.

`make test-llm` does this twice: the default tiny shape (q_dim = 2*dim, the
0.6B relationship) and `--shape 1.7b` (q_dim = dim, 16/8 heads). A local
1.7B boot is the same script with the packed image and an 8G guest; see
the README. CI does not download weights.

Under TCG it uses -cpu max, which has AVX2 and FMA. A real 1.7B decode wants
KVM; TCG will not finish it in a useful time.
"""

import argparse
import os
import socket
import subprocess
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BUILD = os.path.join(ROOT, "build")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--bin", default=os.path.join(BUILD, "tiny.bin"))
    p.add_argument("--iso", default=os.path.join(BUILD, "llm-unikernel-tiny.iso"))
    p.add_argument("--mem", default="1024M")
    p.add_argument("--steps", type=int, default=24)
    p.add_argument("--ids", default="1,2,3,256,257,40,41,42")
    p.add_argument("--boot-timeout", type=int, default=120)
    p.add_argument("--timeout", type=int, default=600)
    p.add_argument("--expect", action="append", default=[],
                   help="substring the model line must contain (repeatable)")
    a = p.parse_args()
    host = os.path.join(BUILD, "host", "llm_host")
    want = subprocess.run([host, a.bin, "llmtest", str(a.steps), a.ids],
                          capture_output=True, text=True, check=True).stdout.strip()
    accel = os.environ.get("BOOT_TEST_ACCEL") or ("kvm" if os.access("/dev/kvm", os.W_OK) else "tcg")
    cpu = "host" if accel == "kvm" else "max"
    sock_path = os.path.join(BUILD, "llm-test.sock")
    if os.path.exists(sock_path):
        os.remove(sock_path)
    proc = subprocess.Popen(
        ["qemu-system-x86_64", "-machine", f"q35,accel={accel}", "-cpu", cpu, "-m", a.mem,
         "-cdrom", a.iso, "-display", "none", "-nic", "none", "-no-reboot", "-monitor", "none",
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

        boot = until("llm-unikernel> ", a.boot_timeout)
        line = [l.strip() for l in boot.splitlines() if l.startswith("model ")]
        if not line or "not loaded" in line[0]:
            raise SystemExit(f"llm-test: model did not load:\n{boot}")
        for needle in a.expect:
            if needle not in line[0]:
                raise SystemExit(f"llm-test: model line missing {needle!r}:\n{line[0]}")
        t0 = time.time()
        s.sendall(f"llmtest {a.steps} {a.ids}\r".encode())
        out = until("llm-unikernel> ", a.timeout)
        # The first llmtest line is the shell echoing the command.
        got = [l.strip() for l in out.splitlines() if l.startswith("llmtest ") and ":" in l][0]
        if got != want:
            raise SystemExit(f"llm-test: kernel and host differ\n  kernel {got}\n  host   {want}")
        print(f"llm-test [{accel}, -cpu {cpu}]: {line[0].strip()}")
        print(f"llm-test: {a.steps} greedy tokens and logits identical to the host build "
              f"({time.time() - t0:.1f} s)")
    finally:
        proc.kill()
        proc.wait()


if __name__ == "__main__":
    main()
