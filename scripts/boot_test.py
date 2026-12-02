#!/usr/bin/env python3
"""Boot llm-unikernel in QEMU and check the serial console, the keyboard, and the framebuffer."""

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
ISO = os.path.join(BUILD, "llm-unikernel.iso")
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


# Proxmox's x86-64-v2-AES CPU type is not a QEMU model name. qemu-server
# builds it from qemu64 plus these flags.
PVE_V2_AES = "qemu64,+aes,+popcnt,+pni,+sse4.1,+sse4.2,+ssse3"
PROFILES = ("qemu", "pve-i440fx", "pve-q35")


def kvm_usable():
    return os.access("/dev/kvm", os.R_OK | os.W_OK)


def pick_accel():
    """BOOT_TEST_ACCEL=tcg forces the emulator, which is what CI runners
    without /dev/kvm get. Otherwise KVM when it is writable."""
    want = os.environ.get("BOOT_TEST_ACCEL", "")
    if want:
        return want
    return "kvm" if kvm_usable() else "tcg"


def tail(path, lines):
    try:
        with open(path, errors="replace") as f:
            return "".join(f.readlines()[-lines:])
    except OSError:
        return ""


def check_el_torito():
    """The ISO must carry both a BIOS and a UEFI El Torito boot entry."""
    out = subprocess.run(
        ["xorriso", "-indev", ISO, "-report_el_torito", "plain"],
        capture_output=True, text=True,
    ).stdout
    platforms = [line.split()[6] for line in out.splitlines()
                 if line.startswith("El Torito boot img :") and len(line.split()) > 6]
    for want in ("BIOS", "UEFI"):
        if want not in platforms:
            raise SystemExit(f"ISO has no {want} El Torito entry:\n{out}")


def machine_args(profile, tag):
    """QEMU flags for a profile. pve-* mimic what qemu-server starts for a
    VM with ostype other, the CD-ROM on ide2, VGA std, and a blank scsi0
    ahead of the CD in the boot order."""
    accel = pick_accel()
    if profile == "qemu":
        return [
            "-machine", f"pc,accel={accel}", "-cpu", "qemu64", "-m", "512M", "-smp", "2",
            "-boot", "order=d", "-cdrom", ISO,
        ]
    machine = "pc" if profile == "pve-i440fx" else "q35"
    blank = os.path.join(BUILD, f"blank-{tag}.qcow2")
    if os.path.exists(blank):
        os.remove(blank)
    subprocess.run(["qemu-img", "create", "-q", "-f", "qcow2", blank, "1G"], check=True)
    return [
        "-machine", f"{machine},accel={accel}",
        "-cpu", PVE_V2_AES,
        "-m", "2048M", "-smp", "1",
        "-boot", "menu=on,strict=on,reboot-timeout=1000",
        "-device", "usb-ehci,id=ehci",
        "-device", "usb-tablet,bus=ehci.0",
        "-device", "virtio-balloon-pci",
        "-device", "virtio-scsi-pci,id=scsihw0",
        "-drive", f"file={blank},if=none,id=drive-scsi0,format=qcow2",
        "-device", "scsi-hd,bus=scsihw0.0,drive=drive-scsi0,bootindex=100",
        # ide2 = secondary channel, master. On q35 this is the ICH9 AHCI port.
        "-drive", f"file={ISO},if=none,id=drive-ide2,media=cdrom,readonly=on",
        "-device", "ide-cd,bus=ide.1,drive=drive-ide2,bootindex=101"
        + (",unit=0" if machine == "pc" else ""),
    ]


def boot(firmware, profile="qemu"):
    os.makedirs(BUILD, exist_ok=True)
    tag = firmware if profile == "qemu" else f"{firmware}-{profile}"
    serial_path = os.path.join(BUILD, f"serial-{tag}.sock")
    mon_path = os.path.join(BUILD, f"mon-{tag}.sock")
    ppm_path = os.path.join(BUILD, f"boot-{tag}.ppm")
    png_path = os.path.join(BUILD, f"boot-{tag}.png")
    log_path = os.path.join(BUILD, f"serial-{tag}.log")
    for path in (serial_path, mon_path, ppm_path):
        if os.path.exists(path):
            os.remove(path)

    cmd = ["qemu-system-x86_64"] + machine_args(profile, tag) + [
        "-vga", "std",
        "-nic", "none",
        "-no-reboot",
        "-display", "none",
        "-chardev", f"socket,id=ser,path={serial_path},server=on,wait=on",
        "-serial", "chardev:ser",
        "-monitor", f"unix:{mon_path},server,nowait",
    ]
    if firmware == "uefi":
        if not os.path.exists(OVMF_CODE):
            raise SystemExit(f"missing {OVMF_CODE}")
        # Blank vars: no enrolled keys, so Secure Boot is off. That matches a
        # Proxmox efidisk created with pre-enrolled-keys=0.
        vars_path = os.path.join(BUILD, f"ovmf-vars-{tag}.fd")
        shutil.copy(OVMF_VARS_SRC, vars_path)
        cmd.extend([
            "-drive", f"if=pflash,format=raw,readonly=on,file={OVMF_CODE}",
            "-drive", f"if=pflash,format=raw,file={vars_path}",
        ])

    err_path = os.path.join(BUILD, f"qemu-{tag}.log")
    trace_path = os.path.join(BUILD, f"trace-{tag}.log")
    # Exceptions, resets, and guest errors. A triple fault shows up here as a
    # CPU Reset right after the last exception, and -no-reboot then exits.
    cmd.extend(["-d", "int,cpu_reset,guest_errors", "-D", trace_path])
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

        # QEMU creates the monitor socket only after the serial client connects.
        mon = None
        deadline = time.time() + 10
        while mon is None and time.time() < deadline:
            try:
                mon = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                mon.connect(mon_path)
            except OSError:
                mon.close()
                mon = None
                time.sleep(0.02)
        if mon is None:
            raise SystemExit("monitor socket never came up")
        wait_for(mon, "(qemu)", 5)

        try:
            # Press a key while the kernel is still booting, before IRQ1 is
            # unmasked. A scancode left in the 8042 across the PIC remap must
            # not leave the keyboard dead.
            banner = wait_for(ser, "llm-unikernel: long mode", 90)
            mon_cmd(mon, "sendkey x")
            if b"llm-unikernel> " not in banner:
                banner += wait_for(ser, "llm-unikernel> ", 90)
        except TimeoutError as exc:
            time.sleep(0.5)
            err_file.flush()
            raise TimeoutError(
                f"{tag} ({pick_accel()}): {exc}\n"
                f"--- {err_path}\n{tail(err_path, 20)}"
                f"--- {trace_path} (tail)\n{tail(trace_path, 80)}"
            ) from None
        # Enter on the PS/2 keyboard flushes the early key (or an empty line)
        # and proves IRQ1 still fires.
        mon_cmd(mon, "sendkey ret")
        try:
            banner += wait_for(ser, "llm-unikernel> ", 10)
        except TimeoutError as exc:
            raise TimeoutError(f"{tag}: ps/2 dead after a key pressed during boot: {exc}") from None
        ser.sendall(b"status\r")
        after_status = wait_for(ser, "llm-unikernel> ", 10)
        text = (banner + after_status).decode(errors="replace")

        for key in ("h", "e", "l", "p", "ret"):
            mon_cmd(mon, f"sendkey {key}")
            time.sleep(0.03)
        after_help = wait_for(ser, "show this list", 10)
        text += after_help.decode(errors="replace")
        # Drain until the prompt returns so the framebuffer includes the help text.
        try:
            text += wait_for(ser, "llm-unikernel> ", 5).decode(errors="replace")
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
            "llm-unikernel> ",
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
        print(f"{tag}: ok  fb {w}x{h}  log {log_path}  png {png_path}")
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)
        err_file.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--firmware", choices=("bios", "uefi"), default="bios")
    p.add_argument("--profile", choices=PROFILES + ("all",), default="all")
    args = p.parse_args()
    if not os.path.exists(ISO):
        raise SystemExit(f"missing {ISO}; run make iso")
    check_el_torito()
    profiles = PROFILES if args.profile == "all" else (args.profile,)
    for profile in profiles:
        boot(args.firmware, profile)


if __name__ == "__main__":
    try:
        main()
    except TimeoutError as exc:
        print(exc, file=sys.stderr)
        sys.exit(1)
