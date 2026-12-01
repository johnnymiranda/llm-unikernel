#!/usr/bin/env python3
"""Boot doomkern in QEMU and check the serial console, the keyboard, and the framebuffer."""

import argparse
import os
import shutil
import socket
import struct
import subprocess
import sys
import time
import zlib

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BUILD = os.path.join(ROOT, "build")
ISO = os.path.join(BUILD, "doomkern.iso")
OVMF_CODE = "/usr/share/OVMF/OVMF_CODE_4M.fd"
OVMF_VARS_SRC = "/usr/share/OVMF/OVMF_VARS_4M.fd"


def wait_for(sock, needle, timeout):
    data = b""
    end = time.time() + timeout
    while time.time() < end:
        sock.settimeout(max(0.1, end - time.time()))
        try:
            chunk = sock.recv(4096)
        except socket.timeout:
            continue
        if not chunk:
            raise TimeoutError(f"serial closed before {needle!r}; have {data!r}")
        data += chunk
        if needle.encode() in data:
            return data
    tail = data[-400:]
    raise TimeoutError(f"timed out waiting for {needle!r}; have {tail!r}")


def mon_cmd(sock, cmd):
    sock.sendall(cmd.encode() + b"\n")
    # The human monitor echoes the command and ends at the next prompt.
    return wait_for(sock, "(qemu)", 10)


def read_ppm(path):
    with open(path, "rb") as f:
        magic = f.readline().strip()
        if magic != b"P6":
            raise SystemExit(f"screendump is {magic!r}, expected P6")
        line = f.readline()
        while line.startswith(b"#"):
            line = f.readline()
        w, h = (int(x) for x in line.split())
        maxv = int(f.readline())
        if maxv != 255:
            raise SystemExit(f"unexpected ppm max {maxv}")
        raw = f.read()
    if len(raw) < w * h * 3:
        raise SystemExit(f"short ppm: {len(raw)} for {w}x{h}")
    return w, h, raw[: w * h * 3]


def write_png(path, w, h, rgb):
    def chunk(tag, payload):
        return (
            struct.pack(">I", len(payload))
            + tag
            + payload
            + struct.pack(">I", zlib.crc32(tag + payload) & 0xFFFFFFFF)
        )

    rows = b"".join(b"\x00" + rgb[y * w * 3 : (y + 1) * w * 3] for y in range(h))
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(rows, 9)) + chunk(b"IEND", b"")
    with open(path, "wb") as f:
        f.write(png)


def boot(firmware):
    os.makedirs(BUILD, exist_ok=True)
    serial_path = os.path.join(BUILD, f"serial-{firmware}.sock")
    mon_path = os.path.join(BUILD, f"mon-{firmware}.sock")
    ppm_path = os.path.join(BUILD, f"boot-{firmware}.ppm")
    png_path = os.path.join(BUILD, f"boot-{firmware}.png")
    log_path = os.path.join(BUILD, f"serial-{firmware}.log")
    for path in (serial_path, mon_path, ppm_path):
        if os.path.exists(path):
            os.remove(path)

    cmd = [
        "qemu-system-x86_64",
        "-machine", "pc",
        "-cpu", "qemu64",
        "-m", "512M",
        "-smp", "2",
        "-vga", "std",
        "-nic", "none",
        "-boot", "order=d",
        "-no-reboot",
        "-display", "none",
        "-cdrom", ISO,
        "-chardev", f"socket,id=ser,path={serial_path},server=on,wait=on",
        "-serial", "chardev:ser",
        "-monitor", f"unix:{mon_path},server,nowait",
    ]
    if firmware == "uefi":
        if not os.path.exists(OVMF_CODE):
            raise SystemExit(f"missing {OVMF_CODE}")
        vars_path = os.path.join(BUILD, f"ovmf-vars-{firmware}.fd")
        shutil.copy(OVMF_VARS_SRC, vars_path)
        cmd.extend([
            "-drive", f"if=pflash,format=raw,readonly=on,file={OVMF_CODE}",
            "-drive", f"if=pflash,format=raw,file={vars_path}",
        ])

    err_path = os.path.join(BUILD, f"qemu-{firmware}.log")
    err_file = open(err_path, "w")
    proc = subprocess.Popen(cmd, stdout=err_file, stderr=subprocess.STDOUT)
    try:
        ser = None
        deadline = time.time() + 10
        while time.time() < deadline:
            if os.path.exists(serial_path):
                try:
                    ser = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                    ser.connect(serial_path)
                    break
                except OSError:
                    ser.close()
                    ser = None
            if proc.poll() is not None:
                err_file.flush()
                raise SystemExit(f"qemu exited early ({proc.returncode}); see {err_path}")
            time.sleep(0.05)
        if ser is None:
            raise SystemExit("serial socket never came up")

        banner = wait_for(ser, "doomkern> ", 40 if firmware == "uefi" else 20)
        ser.sendall(b"status\r")
        after_status = wait_for(ser, "doomkern> ", 10)
        text = (banner + after_status).decode(errors="replace")

        mon = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        mon.connect(mon_path)
        wait_for(mon, "(qemu)", 5)
        for key in ("h", "e", "l", "p", "ret"):
            mon_cmd(mon, f"sendkey {key}")
            time.sleep(0.03)
        after_help = wait_for(ser, "show this list", 10)
        text += after_help.decode(errors="replace")
        # Drain until the prompt returns so the framebuffer includes the help text.
        try:
            text += wait_for(ser, "doomkern> ", 5).decode(errors="replace")
        except TimeoutError:
            pass

        mon_cmd(mon, f"screendump {ppm_path}")
        time.sleep(0.2)
        mon.sendall(b"quit\n")
        proc.wait(timeout=10)

        with open(log_path, "w") as f:
            f.write(text)

        required = [
            "long mode",
            "efer.lma=1",
            "cr0.pg=1",
            "cr4.pae=1",
            "framebuffer",
            "multiboot2",
            "timer      pit irq0 is running",
            "doomkern> ",
            "ps/2",
            "show this list",
            "pulse the 8042",
        ]
        missing = [s for s in required if s not in text]
        if firmware == "bios" and "1024 x 768 x 32" not in text:
            missing.append("1024 x 768 x 32")
        if " x 32" not in text:
            missing.append("32bpp framebuffer")
        if missing:
            raise SystemExit("serial log missing: " + ", ".join(missing) + "\n" + text)

        if not os.path.exists(ppm_path):
            raise SystemExit("screendump did not produce a ppm")
        w, h, rgb = read_ppm(ppm_path)
        # The console is not a flat color. Sample a stride of pixels.
        sample = rgb[::97]
        if max(sample) == min(sample):
            raise SystemExit(f"framebuffer looks blank ({w}x{h})")
        write_png(png_path, w, h, rgb)
        print(f"{firmware}: ok  fb {w}x{h}  log {log_path}  png {png_path}")
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)
        err_file.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--firmware", choices=("bios", "uefi"), default="bios")
    args = p.parse_args()
    if not os.path.exists(ISO):
        raise SystemExit(f"missing {ISO}; run make iso")
    boot(args.firmware)


if __name__ == "__main__":
    try:
        main()
    except TimeoutError as exc:
        print(exc, file=sys.stderr)
        sys.exit(1)
