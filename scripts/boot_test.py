#!/usr/bin/env python3
"""Boot llm-unikernel in QEMU and check the serial console, the keyboard, and the framebuffer."""

import argparse
import json
import os
import re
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
# --firmware uefi-native boots this disk image (make efi-img) instead of the
# ISO: OVMF runs the stub at \EFI\BOOT\BOOTX64.EFI, no GRUB.
DISK = None
EFI_IMG = os.path.join(BUILD, "llm-unikernel-efi.img")
# Serial lines that bracket the module load, per boot path.
LOAD_NEEDLES = ("grub: loading", "grub: module loaded")
LOADER = "grub"
OVMF_CODE = "/usr/share/OVMF/OVMF_CODE_4M.fd"
OVMF_VARS_SRC = "/usr/share/OVMF/OVMF_VARS_4M.fd"

# --module-mib changes these: a bigger VM, a longer boot, and extra lines the
# serial log must contain.
MEM_OVERRIDE = None
BOOT_TIMEOUT = 90
MODULE_MIB = 0
EXTRA_REQUIRED = []

TEST_MODULE_NAME = "llm-unikernel-test"
TEST_MODULE_MAGIC = b"LLMUKPG\0"
TEST_MODULE_PAGE = 4096
# GRUB prints these when it cannot load the kernel or a module. Fail at once
# instead of waiting out the boot timeout.
GRUB_FAILURES = (b"error: ", b"out of memory")


def drain_after_failure(sock, data, seconds=2.0):
    """After a GRUB error shows up, keep reading briefly so the report has the
    whole message, not the first few bytes of it."""
    end = time.time() + seconds
    while time.time() < end and b"\n" not in data[data.rfind(b"error"):]:
        sock.settimeout(max(0.1, end - time.time()))
        try:
            chunk = sock.recv(4096)
        except socket.timeout:
            continue
        if not chunk:
            break
        data += chunk
    return data


def wait_for(sock, needle, timeout, fail=()):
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
        for bad in fail:
            if bad in data:
                data = drain_after_failure(sock, data)
                raise TimeoutError(f"saw {bad!r} while waiting for {needle!r}; have {data[-600:]!r}")
        if needle.encode() in data:
            return data
    tail = data[-400:]
    raise TimeoutError(f"timed out waiting for {needle!r}; have {tail!r}")


def wait_seq(sock, needles, timeout, fail=()):
    """Wait for each needle in order on one buffer, so a needle that arrives in
    the same chunk as the previous one is not lost. Returns the bytes and the
    seconds from the call to each needle."""
    data = b""
    pos = 0
    start = time.time()
    end = start + timeout
    times = {}
    for needle in needles:
        want = needle.encode()
        while data.find(want, pos) < 0:
            if time.time() >= end:
                raise TimeoutError(f"timed out waiting for {needle!r}; have {data[-600:]!r}")
            sock.settimeout(max(0.1, end - time.time()))
            try:
                chunk = sock.recv(4096)
            except socket.timeout:
                continue
            if not chunk:
                raise TimeoutError(f"serial closed before {needle!r}; have {data[-600:]!r}")
            data += chunk
            for bad in fail:
                if bad in data:
                    data = drain_after_failure(sock, data)
                    raise TimeoutError(f"saw {bad!r} while waiting for {needle!r}; have {data[-600:]!r}")
        pos = data.find(want, pos) + len(want)
        times[needle] = time.time() - start
    return data, times


def write_test_module(path, mib):
    """MiB of pages, each starting with magic, page index, page count."""
    pages = mib * 1024 * 1024 // TEST_MODULE_PAGE
    pad = b"\0" * (TEST_MODULE_PAGE - 24)
    with open(path, "wb") as f:
        for p in range(pages):
            f.write(TEST_MODULE_MAGIC + struct.pack("<QQ", p, pages) + pad)


def build_module_img(mib):
    """The native EFI disk image with \\boot\\test.mod, which the stub
    loads as the same named module GRUB's module2 line would."""
    for path in (os.path.join(BUILD, "BOOTX64.EFI"), os.path.join(BUILD, "llm-unikernel.elf")):
        if not os.path.exists(path):
            raise SystemExit(f"missing {path}; run make efi-img")
    work = os.path.join(BUILD, f"mod-{mib}")
    if os.path.exists(work):
        shutil.rmtree(work)
    os.makedirs(work)
    mod = os.path.join(work, "test.mod")
    write_test_module(mod, mib)
    img = os.path.join(BUILD, f"llm-unikernel-efi-mod-{mib}.img")
    subprocess.run(["sh", os.path.join(ROOT, "scripts", "mkefiimg.sh"), img,
                    os.path.join(BUILD, "BOOTX64.EFI"), os.path.join(BUILD, "llm-unikernel.elf"),
                    "", mod], check=True, stdout=subprocess.DEVNULL)
    return img


def build_module_iso(mib):
    """A copy of the phase-1 ISO with a module2 line and GRUB on COM1, so a
    GRUB error shows up in the serial log."""
    elf = os.path.join(BUILD, "llm-unikernel.elf")
    if not os.path.exists(elf):
        raise SystemExit(f"missing {elf}; run make iso")
    work = os.path.join(BUILD, f"mod-{mib}")
    isodir = os.path.join(work, "isodir")
    if os.path.exists(work):
        shutil.rmtree(work)
    os.makedirs(os.path.join(isodir, "boot", "grub"))
    shutil.copy(elf, os.path.join(isodir, "boot", "llm-unikernel.elf"))
    write_test_module(os.path.join(isodir, "boot", "test.mod"), mib)
    with open(os.path.join(isodir, "boot", "grub", "grub.cfg"), "w") as f:
        f.write(
            "set timeout=0\n"
            "set default=0\n"
            "serial --unit=0 --speed=115200\n"
            "terminal_output --append serial\n"
            "insmod all_video\n"
            "set gfxpayload=1024x768x32\n"
            "\n"
            'menuentry "llm-unikernel module test" {\n'
            "    multiboot2 /boot/llm-unikernel.elf\n"
            f'    echo "grub: loading {mib} MiB module"\n'
            f"    module2 /boot/test.mod {TEST_MODULE_NAME}\n"
            '    echo "grub: module loaded"\n'
            "    boot\n"
            "}\n"
        )
    iso = os.path.join(BUILD, f"llm-unikernel-mod-{mib}.iso")
    subprocess.run(["grub-mkrescue", "-o", iso, isodir], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return iso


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

# kernel/console.c geometry and include/console.h. The blinking cursor is a
# gold bar over the bottom 3 pixel rows of one cell. The guest rectangle is
# still the old amber; it is a program color, not the console.
CON_ORIGIN_X, CON_ORIGIN_Y, CELL_W, CELL_H = 20, 44, 8, 16
CURSOR = bytes((0xE4, 0xC1, 0x5A))
RECT = bytes((0xF0, 0xA2, 0x02))
# include/console.h GUEST_PANEL_W, COL_RED, COL_FG. The listing occupies the
# right strip while a guest runs. Fractions below are measured on the view.
PANEL_W = 384
PANEL_RED = bytes((0xB4, 0x32, 0x28))
PANEL_FG = bytes((0xC4, 0xB4, 0x9A))
# kernel/world.h WORLD_WALL / WORLD_DOOR_COLOR / WORLD_SPRITE / WORLD_DOWN,
# guest/ray_column.s CEIL and FLOOR.
RAY_WALL = bytes((0x6A, 0x3A, 0x28))
RAY_CEIL = bytes((0x16, 0x12, 0x10))
RAY_FLOOR = bytes((0x3C, 0x2A, 0x22))
RAY_DOOR = bytes((0x8C, 0x5A, 0x32))
RAY_SPRITE = bytes((0xA8, 0x48, 0x38))
RAY_DOWN = bytes((0x6E, 0x8C, 0x74))


def cursor_bars(w, h, rgb):
    """Cells that carry a full cursor bar. Only the live cursor may, and it
    blinks, so more than one means a bar was left behind when output moved."""
    found = []
    for r in range((h - CON_ORIGIN_Y - 8) // CELL_H):
        for c in range((w - CON_ORIGIN_X * 2) // CELL_W):
            x = CON_ORIGIN_X + c * CELL_W
            y = CON_ORIGIN_Y + r * CELL_H
            if all(rgb[((y + yy) * w + x) * 3:((y + yy) * w + x + CELL_W) * 3] == CURSOR * CELL_W
                   for yy in range(CELL_H - 3, CELL_H)):
                found.append((r, c))
    return found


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
            "-machine", f"pc,accel={accel}", "-cpu", "qemu64", "-m", MEM_OVERRIDE or "512M", "-smp", "2",
        ] + (["-drive", f"file={DISK},format=raw,if=ide,index=0"] if DISK
             else ["-boot", "order=d", "-cdrom", ISO])
    machine = "pc" if profile == "pve-i440fx" else "q35"
    blank = os.path.join(BUILD, f"blank-{tag}.qcow2")
    if os.path.exists(blank):
        os.remove(blank)
    subprocess.run(["qemu-img", "create", "-q", "-f", "qcow2", blank, "1G"], check=True)
    return [
        "-machine", f"{machine},accel={accel}",
        "-cpu", PVE_V2_AES,
        "-m", MEM_OVERRIDE or "2048M", "-smp", "1",
        "-boot", "menu=on,strict=on,reboot-timeout=1000",
        "-device", "usb-ehci,id=ehci",
        "-device", "usb-tablet,bus=ehci.0",
        "-device", "virtio-balloon-pci",
        "-device", "virtio-scsi-pci,id=scsihw0",
        "-drive", f"file={blank},if=none,id=drive-scsi0,format=qcow2",
        "-device", "scsi-hd,bus=scsihw0.0,drive=drive-scsi0,bootindex=100",
        # ide2 = secondary channel, master. On q35 this is the ICH9 AHCI port.
        "-drive", (f"file={DISK},if=none,id=drive-ide2,format=raw" if DISK else
                   f"file={ISO},if=none,id=drive-ide2,media=cdrom,readonly=on"),
        "-device", ("ide-hd" if DISK else "ide-cd") + ",bus=ide.1,drive=drive-ide2,bootindex=101"
        + (",unit=0" if machine == "pc" else ""),
    ]


PADDLE = bytes((0x7D, 0xCE, 0xA0))
# BOOT_TEST_PONG_SECONDS=60 is the roadmap's full run; CI uses less.
PONG_SECONDS = float(os.environ.get("BOOT_TEST_PONG_SECONDS", "6"))


def screendump(mon, path):
    if os.path.exists(path):
        os.remove(path)
    mon_cmd(mon, f"screendump {path}")
    for _ in range(50):
        if os.path.exists(path) and os.path.getsize(path) > 0:
            break
        time.sleep(0.02)
    time.sleep(0.1)
    return read_ppm(path)


def paddle_top(w, h, rgb, x=36):
    for y in range(h):
        i = (y * w + x) * 3
        if rgb[i:i + 3] == PADDLE:
            return y
    return None


def paddle_shot(mon, ppm):
    """A screendump can land between pong erasing and redrawing a paddle;
    take another until the paddle is in it."""
    for _ in range(10):
        w, h, rgb = screendump(mon, ppm)
        y = paddle_top(w, h, rgb)
        if y is not None:
            return w, h, rgb, y
        time.sleep(0.013)
    return w, h, rgb, None


def color_count(rgb, color):
    n = 0
    for i in range(0, len(rgb), 3):
        if rgb[i:i + 3] == color:
            n += 1
    return n


def tap_keys(mon, key, n=1, gap=0.04):
    for _ in range(n):
        mon_cmd(mon, f"sendkey {key}")
        if gap:
            time.sleep(gap)


def fullest_shot(mon, ppm, color, tries=6):
    """A column frame paints the wall across the sprite and draws the sprite
    last. One dump can land in that gap and count a short sprite. Keep the
    dump with the most pixels of `color`."""
    best = None
    best_n = -1
    for _ in range(tries):
        w, h, rgb = screendump(mon, ppm)
        n = color_count(rgb, color)
        if n > best_n:
            best = (w, h, rgb)
            best_n = n
    return best


# Each guest breaks one sandbox rule and must die with exactly this report:
# the exit, then regexes over the report lines (vector, error code, CR2,
# and the source line the fault maps back to).
BAD_GUESTS = [
    ("bad_wx", "fault", [r"vector PF  err 0x7 .*cr2 0x40000000", r"line 4: mov byte \[start\], 0x90"]),
    ("bad_nx", "fault", [r"vector PF  err 0x15 .*cr2 0x40100000"]),
    ("bad_kernel", "fault", [r"vector PF  err 0x5 .*cr2 0x100000\b", r"line 4: mov rax, \[rbx\]"]),
    ("bad_fb", "fault", [r"vector PF  err 0x7 .*cr2 0x80000000", r"line 5: mov dword \[rbx\]"]),
    ("bad_div", "fault", [r"vector DE  err 0x0", r"line 6: div rcx"]),
    ("bad_loop", "timeout", [r"line [56]: (inc rcx|jmp spin)"]),
    ("bad_stack", "fault", [r"vector PF  err 0x6 .*cr2 0x401ffff8", r"line [56]: (push rax|call recurse)"]),
]


def repair_pairs(text):
    return [json.loads(l.split("repair-pair ", 1)[1]) for l in text.splitlines()
            if l.startswith("repair-pair ")]


# A seed broken in one line; its ;patch restores the line. Sent with load.
LOADED = """; rect with a null dereference where an argument should be
start:
    mov rdi, 40
    mov rsi, [r15]
    mov rdx, 80
    mov rcx, 24
    mov r8, 0xF0A202
    call fillrect
    call halt_guest
;patch : mov rsi, 40
"""


def repair_checks(ser, mon, tag):
    """Phase 5: the repair loop with scripted patches. Each applied patch is
    a repair pair on serial, marked fixed only when the next run is clean."""
    ser.sendall(b"repair bad_wx\r")
    out = wait_for(ser, "llm-unikernel> ", 30).decode(errors="replace")
    pairs = repair_pairs(out)
    if "bad_wx: halts clean after 2 patches" not in out or len(pairs) != 2:
        raise SystemExit(f"{tag}: repair bad_wx:\n{out}")
    p1, p2 = pairs
    if not (p1["fault"]["vector"] == "PF" and p1["fault"]["line"] == 4 and not p1["fixed"]
            and p2["fault"]["vector"] == "ASM" and p2["fixed"]
            and p2["repair"] == "mov byte [rsp-8], 0x90"
            and "only the data window at 0x40100000" in p1["repair_prompt"]
            and "unknown label 'scratch'" in p2["repair_prompt"]):
        raise SystemExit(f"{tag}: repair bad_wx pairs wrong: {pairs}")

    ser.sendall(b"repair bad_stubborn\r")
    out = wait_for(ser, "llm-unikernel> ", 60).decode(errors="replace")
    pairs = repair_pairs(out)
    if ("bad_stubborn: still failing after 6 rounds" not in out or "round 6" not in out
            or "round 7" in out or len(pairs) != 5 or any(p["fixed"] for p in pairs)):
        raise SystemExit(f"{tag}: repair bad_stubborn did not stop at the cap:\n{out}")

    ser.sendall(b"load\r")
    for line in LOADED.splitlines():
        ser.sendall(line.encode() + b"\r")
    ser.sendall(b".end\r")
    loaded = wait_for(ser, "llm-unikernel> ", 10).decode(errors="replace")
    if "loaded     10 lines as program user" not in loaded:
        raise SystemExit(f"{tag}: load:\n{loaded}")
    ser.sendall(b"repair user\r")
    out = wait_for(ser, "llm-unikernel> ", 30).decode(errors="replace")
    pairs = repair_pairs(out)
    if (len(pairs) != 1 or not pairs[0]["fixed"] or pairs[0]["fault"]["cr2"] != "0x0"
            or pairs[0]["fault"]["line"] != 4 or pairs[0]["repair"] != "mov rsi, 40"
            or "that address is null" not in pairs[0]["repair_prompt"]):
        raise SystemExit(f"{tag}: repair of a loaded listing:\n{out}")
    return "  repair: 2 rounds, cap at 6, loaded listing fixed"


def listing(*lines):
    """A listing as a JSON string body: lines joined with a literal \\n."""
    return "\\n".join(lines)


# Self-written tools, driven without the model through `toolcall`: each
# call, then a regex the printed result must match.
TOOL_CALLS = [
    ('{"name": "define_tool", "arguments": {"name": "add3", "description": "a + b + c", '
     '"listing": "' + listing("start:", "    mov rax, rdi", "    add rax, rsi", "    add rax, rdx",
                              "    mov rdi, rax", "    call halt_guest") + '"}}',
     r"defined add3 \(\d+ bytes of code\)\. test run with a=b=c=0 returned 0"),
    ('{"name": "call_tool", "arguments": {"name": "add3", "a": 1, "b": 2, "c": 39}}', r"result: 42"),
    ('{"name": "call", "arguments": {"name": "add3", "a": 40, "b": 2}}', r"result: 42"),
    ('{"name": "add3", "arguments": {"a": "-5", "b": 2}}', r"result: -3"),
    ('{"name": "define_tool", "arguments": {"name": "broken", "description": "x", '
     '"listing": "' + listing("start:", "    jmp nowhere") + '"}}',
     r"(?s)error: the tool was not defined.*line 2: jmp nowhere.*unknown label 'nowhere'"),
    ('{"name": "define_tool", "arguments": {"name": "spin", "description": "x", '
     '"listing": "' + listing("start:", "    jmp start") + '"}}',
     r"(?s)error: the tool was not defined.*never reached halt_guest.*call define_tool again"),
    ('{"name": "define_tool", "arguments": {"name": "null", "description": "x", '
     '"listing": "' + listing("start:", "    mov rax, [rdi]", "    call halt_guest") + '"}}',
     r"(?s)error: the tool was not defined.*vector PF  cr2 0x0.*that address is null"),
    ('{"name": "define_tool", "arguments": {"name": "add3", "description": "a * b + c", '
     '"listing": "' + listing("start:", "    mov rax, rdi", "    imul rax, rsi", "    add rax, rdx",
                              "    mov rdi, rax", "    call halt_guest") + '"}}', r"defined add3"),
    ('{"name": "add3", "arguments": {"a": 6, "b": 7, "c": 0}}', r"result: 42"),
    ('{"name": "define_tool", "arguments": {"name": "sub", "description": "a - b", "listing": "'
     + listing("start:", "    mov rax, rdi", "    add rax, rsi", "    mov rdi, rax", "    call halt_guest")
     + '", "examples": [[5, 3, 0, 2]]}}', r"example a=5, b=3, c=0 should give 2 but gave 8"),
    ('{"name": "define_tool", "arguments": {"name": "sub", "description": "a - b", "listing": "'
     + listing("start:", "    mov rax, rdi", "    sub rax, rsi", "    mov rdi, rax", "    call halt_guest")
     + '", "examples": [[5, 3, 0, 2], [0, 7, 0, -7]]}}', r"defined sub .*; 2 examples passed"),
    ('{"name": "list_tools", "arguments": {}}', r"add3\(a, b, c\): a \* b \+ c"),
    ('{"name": "show_tool", "arguments": {"name": "add3"}}', r"imul rax, rsi"),
    ('{"name": "delete_tool", "arguments": {"name": "add3"}}', r"deleted add3"),
    ('{"name": "add3", "arguments": {}}', r"error: no tool named add3"),
    ('{"name": define_tool}', r"error: a tool call is"),
    ('{"name": "remember", "arguments": {"note": "John likes assembly"}}', r"saved as note 1"),
    ('{"name": "remember", "arguments": {"note": "add3 multiplies now"}}', r"saved as note 2"),
    ('{"name": "forget", "arguments": {"n": 1}}', r"forgot note 1"),
    ('{"name": "forget", "arguments": {"n": 5}}', r"error: n must be a note number"),
    ('{"name": "set_instructions", "arguments": {"text": "Always answer in one sentence."}}',
     r"instructions replaced"),
    ('{"name": "list_source", "arguments": {}}', r"kernel/tools\.c \d+"),
    ('{"name": "read_source", "arguments": {"path": "kernel/main.c", "line": 1, "count": 3}}',
     r"1  #include \"bootinfo.h\""),
    ('{"name": "propose_patch", "arguments": {"path": "kernel/main.c", "find": "#include", '
     '"replace": "x", "reason": "t"}}', r"error: find occurs \d+ times in kernel/main.c"),
    ('{"name": "propose_patch", "arguments": {"path": "kernel/main.c", "find": '
     '"ring-3 sandbox, repair loop", "replace": "ring-3 sandbox and repair loop", "reason": "test"}}',
     r"(?s)kernel-patch \{\"id\": 1, \"path\": \"kernel/main.c\".*proposed patch 1"),
]


def tool_checks(ser, tag):
    for call, want in TOOL_CALLS:
        ser.sendall(b"toolcall " + call.encode() + b"\r")
        out = wait_for(ser, "llm-unikernel> ", 20).decode(errors="replace").replace("\r", "")
        if not re.search(want, out):
            raise SystemExit(f"{tag}: toolcall {call[:60]}... want {want!r}:\n{out}")
    return f"  tools: {len(TOOL_CALLS)} calls ok"


def view_w(w):
    return w - PANEL_W if w > PANEL_W + 320 else w


def color_frac_view(rgb, w, h, color):
    vw = view_w(w)
    n = 0
    for y in range(h):
        base = y * w * 3
        for x in range(vw):
            i = base + x * 3
            if rgb[i:i + 3] == color:
                n += 1
    return n / (vw * h)


def row_frac_view(rgb, w, y, color):
    vw = view_w(w)
    base = y * w * 3
    n = 0
    for x in range(vw):
        i = base + x * 3
        if rgb[i:i + 3] == color:
            n += 1
    return n / vw


def assert_listing(tag, rgb, w, h, where):
    """The right strip is the assembled listing: a red rule and bone text."""
    if w <= PANEL_W + 320:
        return
    x0 = w - PANEL_W
    red = bone = 0
    for y in range(h):
        base = y * w * 3
        for x in range(x0, w):
            px = rgb[base + x * 3:base + x * 3 + 3]
            if px == PANEL_RED:
                red += 1
            elif px == PANEL_FG:
                bone += 1
    if red < 40 or bone < 200:
        raise SystemExit(f"{tag}: {where} listing panel red {red} bone {bone}")


def color_frac(rgb, color):
    n = 0
    for i in range(0, len(rgb), 3):
        if rgb[i:i + 3] == color:
            n += 1
    return n / (len(rgb) // 3)


def row_frac(rgb, w, y, color):
    base = y * w * 3
    n = 0
    for x in range(w):
        i = base + x * 3
        if rgb[i:i + 3] == color:
            n += 1
    return n / w


def guest_checks(ser, mon, tag):
    """Phase 4: run guests in ring 3 from the shell. rect must leave its
    rectangle on screen; pong must answer the keyboard, run without a fault,
    and quit cleanly."""
    ppm = os.path.join(BUILD, f"guest-{tag}.ppm")
    ser.sendall(b"run rect\r")
    wait_for(ser, "guest-exit: press a key", 20)
    w, h, rgb = screendump(mon, ppm)
    amber = sum(1 for y in range(40, 64) for x in range(40, 120)
                if rgb[(y * w + x) * 3:(y * w + x) * 3 + 3] == RECT)
    assert_listing(tag, rgb, w, h, "rect")
    if amber != 80 * 24:
        raise SystemExit(f"{tag}: rect drew {amber} amber pixels in its 80x24 box, want 1920")
    write_png(os.path.join(BUILD, f"guest-rect-{tag}.png"), w, h, rgb)
    mon_cmd(mon, "sendkey spc")
    out = wait_for(ser, "llm-unikernel> ", 10).decode(errors="replace")
    if "rect: halted after" not in out:
        raise SystemExit(f"{tag}: rect did not halt cleanly:\n{out}")

    # runframes caps a guest at N vsyncs. One vsync, then the frame limit,
    # must win over the halt that would have been the next instruction.
    ser.sendall(b"load\r")
    for line in (b"start:", b"    call vsync", b"    call vsync", b"    call halt_guest", b".end"):
        ser.sendall(line + b"\r")
    loaded = wait_for(ser, "llm-unikernel> ", 10).decode(errors="replace")
    if "loaded     4 lines as program user" not in loaded:
        raise SystemExit(f"{tag}: load for runframes:\n{loaded}")
    ser.sendall(b"runframes 1 user\r")
    wait_for(ser, "guest-exit: press a key", 10)
    mon_cmd(mon, "sendkey spc")
    out = wait_for(ser, "llm-unikernel> ", 10).decode(errors="replace")
    if "user: ran its frames after 1 vsyncs" not in out:
        raise SystemExit(f"{tag}: runframes:\n{out}")

    ser.sendall(b"pong\r")
    started = time.time()
    time.sleep(1.5)
    w, h, rgb, y0 = paddle_shot(mon, ppm)
    for _ in range(6):
        mon_cmd(mon, "sendkey w")
        time.sleep(0.08)
    time.sleep(0.6)
    w, h, rgb, y1 = paddle_shot(mon, ppm)
    write_png(os.path.join(BUILD, f"guest-pong-{tag}.png"), w, h, rgb)
    if y0 is None or y1 is None or y1 > y0 - 48:
        raise SystemExit(f"{tag}: pong's left paddle did not move up on w: top {y0} -> {y1}")
    remaining = PONG_SECONDS - (time.time() - started)
    if remaining > 0:
        try:
            early = wait_for(ser, "guest-exit", remaining)
            raise SystemExit(f"{tag}: pong ended early:\n{early.decode(errors='replace')}")
        except TimeoutError:
            pass
    mon_cmd(mon, "sendkey q")
    wait_for(ser, "guest-exit: press a key", 10)
    mon_cmd(mon, "sendkey spc")
    out = wait_for(ser, "llm-unikernel> ", 10).decode(errors="replace")
    m = re.search(r"pong: halted after (\d+) vsyncs, (\d+)\.(\d+) s", out)
    if not m:
        raise SystemExit(f"{tag}: pong did not halt cleanly:\n{out}")
    vsyncs, secs = int(m.group(1)), int(m.group(2)) + int(m.group(3)) / 100
    if secs < PONG_SECONDS * 0.8 or vsyncs < secs * 20:
        raise SystemExit(f"{tag}: pong ran {secs:.2f} s with {vsyncs} vsyncs")

    # One east frame is the ceiling, the flat wall, and the floor. A fill
    # per column would be hundreds. The sprite is off this view.
    ser.sendall(b"runframes 1 ray\r")
    wait_for(ser, "guest-exit: press a key", 15)
    w, h, rgb = screendump(mon, ppm)
    one_wall = color_frac_view(rgb, w, h, RAY_WALL)
    if not 0.60 < one_wall < 0.75:
        raise SystemExit(f"{tag}: ray one-frame wall {one_wall:.3f}")
    mon_cmd(mon, "sendkey spc")
    out = wait_for(ser, "llm-unikernel> ", 10).decode(errors="replace")
    m = re.search(r"ray: ran its frames after 1 vsyncs, .* (\d+) fills", out)
    ray_fills = int(m.group(1)) if m else -1
    if ray_fills != 3:
        raise SystemExit(f"{tag}: ray one frame should be 3 fills:\n{out}")

    # Phase 10: the linked column, facing +x into a wall 1.5 cells away, then
    # turned 90 degrees with sixteen `d` keys (4 angle units each). The east
    # view is a wall band; the south view's band starts lower, so row h/5 is
    # ceiling there and wall here.
    ser.sendall(b"ray\r")
    time.sleep(1.5)
    w, h, rgb = screendump(mon, ppm)
    if h < 200 or w < 320:
        raise SystemExit(f"{tag}: ray framebuffer is {w}x{h}")
    yb = h // 5
    east_band = row_frac_view(rgb, w, yb, RAY_WALL)
    east_top = row_frac_view(rgb, w, 0, RAY_CEIL)
    east_bot = row_frac_view(rgb, w, h - 1, RAY_FLOOR)
    east_wall = color_frac_view(rgb, w, h, RAY_WALL)
    write_png(os.path.join(BUILD, f"guest-ray-east-{tag}.png"), w, h, rgb)
    assert_listing(tag, rgb, w, h, "ray")
    if east_band < 0.98 or east_top < 0.98 or east_bot < 0.98 or not 0.60 < east_wall < 0.75:
        raise SystemExit(
            f"{tag}: ray east band {east_band:.3f} top {east_top:.3f} "
            f"bot {east_bot:.3f} wall {east_wall:.3f}")
    # Movement. One step is 0.25 cells. Three steps back put the east wall
    # at 2.25 cells, so the band is about 1/2.25 of the view instead of 1/1.5.
    # Three steps forward land on the spawn again.
    tap_keys(mon, "s", 3)
    time.sleep(0.8)
    w, h, rgb = screendump(mon, ppm)
    moved_wall = color_frac_view(rgb, w, h, RAY_WALL)
    moved_top = row_frac_view(rgb, w, 0, RAY_CEIL)
    write_png(os.path.join(BUILD, f"guest-ray-move-{tag}.png"), w, h, rgb)
    if not 0.32 < moved_wall < 0.55 or moved_top < 0.98:
        raise SystemExit(f"{tag}: ray move wall {moved_wall:.3f} top {moved_top:.3f}")
    tap_keys(mon, "w", 3)
    time.sleep(0.8)
    w, h, rgb = screendump(mon, ppm)
    back_wall = color_frac_view(rgb, w, h, RAY_WALL)
    if abs(back_wall - east_wall) > 0.03:
        raise SystemExit(f"{tag}: ray move did not return: {east_wall:.3f} -> {back_wall:.3f}")
    # Walls. Five steps reach x=14.75, the last open cell before the east
    # wall, and the wall fills the view. Eight more forward steps must not
    # stick. Five steps back restore the spawn, which a guest that walked
    # through the wall cannot do.
    tap_keys(mon, "w", 5)
    time.sleep(0.8)
    w, h, rgb = screendump(mon, ppm)
    near_wall = color_frac_view(rgb, w, h, RAY_WALL)
    write_png(os.path.join(BUILD, f"guest-ray-wall-{tag}.png"), w, h, rgb)
    if near_wall < 0.95:
        raise SystemExit(f"{tag}: ray against the wall {near_wall:.3f}")
    tap_keys(mon, "w", 8)
    time.sleep(0.5)
    w, h, rgb = screendump(mon, ppm)
    stuck_wall = color_frac_view(rgb, w, h, RAY_WALL)
    if stuck_wall < 0.95 or abs(stuck_wall - near_wall) > 0.03:
        raise SystemExit(
            f"{tag}: ray walked through the wall: near {near_wall:.3f} stuck {stuck_wall:.3f}")
    tap_keys(mon, "s", 5)
    time.sleep(0.8)
    w, h, rgb = screendump(mon, ppm)
    restored = color_frac_view(rgb, w, h, RAY_WALL)
    if abs(restored - east_wall) > 0.03:
        raise SystemExit(f"{tag}: ray wall restore {east_wall:.3f} -> {restored:.3f}")
    for _ in range(16):
        mon_cmd(mon, "sendkey d")
        time.sleep(0.04)
    time.sleep(0.8)
    w, h, rgb = screendump(mon, ppm)
    yb = h // 5
    south_band = row_frac_view(rgb, w, yb, RAY_CEIL)
    south_top = row_frac_view(rgb, w, 0, RAY_CEIL)
    south_bot = row_frac_view(rgb, w, h - 1, RAY_FLOOR)
    south_wall = color_frac_view(rgb, w, h, RAY_WALL)
    write_png(os.path.join(BUILD, f"guest-ray-south-{tag}.png"), w, h, rgb)
    if south_band < 0.98 or south_top < 0.98 or south_bot < 0.98 or not 0.12 < south_wall < 0.32:
        raise SystemExit(
            f"{tag}: ray south band {south_band:.3f} top {south_top:.3f} "
            f"bot {south_bot:.3f} wall {south_wall:.3f}")
    # Thirty-two more `d` keys turn from +y to -y. The door is on that axis.
    # The sprite sits one cell east of it, so the center pixel stays the door.
    for _ in range(32):
        mon_cmd(mon, "sendkey d")
        time.sleep(0.04)
    time.sleep(0.8)
    w, h, rgb = fullest_shot(mon, ppm, RAY_SPRITE)
    north_door = color_frac_view(rgb, w, h, RAY_DOOR)
    north_sprite = color_frac_view(rgb, w, h, RAY_SPRITE)
    cx = view_w(w) // 2
    center = rgb[((h // 2) * w + cx) * 3:((h // 2) * w + cx) * 3 + 3]
    write_png(os.path.join(BUILD, f"guest-ray-north-{tag}.png"), w, h, rgb)
    if (center != RAY_DOOR or not 0.02 < north_door < 0.08 or not 0.15 < north_sprite < 0.28):
        raise SystemExit(
            f"{tag}: ray north door {north_door:.3f} sprite {north_sprite:.3f} "
            f"center {center.hex()}")
    mon_cmd(mon, "sendkey e")
    time.sleep(0.8)
    w, h, rgb = fullest_shot(mon, ppm, RAY_SPRITE)
    open_door = color_frac_view(rgb, w, h, RAY_DOOR)
    open_sprite = color_frac_view(rgb, w, h, RAY_SPRITE)
    open_wall = color_frac_view(rgb, w, h, RAY_WALL)
    cx = view_w(w) // 2
    center = rgb[((h // 2) * w + cx) * 3:((h // 2) * w + cx) * 3 + 3]
    write_png(os.path.join(BUILD, f"guest-ray-open-{tag}.png"), w, h, rgb)
    if center != RAY_WALL or open_door > 0.005 or not 0.15 < open_sprite < 0.28 or open_wall < 0.05:
        raise SystemExit(
            f"{tag}: ray open door {open_door:.3f} sprite {open_sprite:.3f} "
            f"wall {open_wall:.3f} center {center.hex()}")
    # Hitscan. Still facing the door, the enemy is a full cell off the ray,
    # outside the quarter-cell radius. f must leave it up. Five d taps are
    # 20 angle units and put the enemy under the shot; the billboard changes.
    tap_keys(mon, "f")
    time.sleep(0.8)
    w, h, rgb = fullest_shot(mon, ppm, RAY_SPRITE)
    miss_sprite = color_frac_view(rgb, w, h, RAY_SPRITE)
    miss_down = color_frac_view(rgb, w, h, RAY_DOWN)
    cx = view_w(w) // 2
    miss_center = rgb[((h // 2) * w + cx) * 3:((h // 2) * w + cx) * 3 + 3]
    write_png(os.path.join(BUILD, f"guest-ray-miss-{tag}.png"), w, h, rgb)
    if miss_center != RAY_WALL or not 0.15 < miss_sprite < 0.28 or miss_down > 0.002:
        raise SystemExit(
            f"{tag}: ray miss sprite {miss_sprite:.3f} down {miss_down:.3f} "
            f"center {miss_center.hex()}")
    tap_keys(mon, "d", 5)
    tap_keys(mon, "f")
    time.sleep(0.8)
    w, h, rgb = fullest_shot(mon, ppm, RAY_DOWN)
    hit_sprite = color_frac_view(rgb, w, h, RAY_SPRITE)
    hit_down = color_frac_view(rgb, w, h, RAY_DOWN)
    cx = view_w(w) // 2
    hit_center = rgb[((h // 2) * w + cx) * 3:((h // 2) * w + cx) * 3 + 3]
    write_png(os.path.join(BUILD, f"guest-ray-hit-{tag}.png"), w, h, rgb)
    if hit_center != RAY_DOWN or hit_sprite > 0.02 or not 0.08 < hit_down < 0.45:
        raise SystemExit(
            f"{tag}: ray hit sprite {hit_sprite:.3f} down {hit_down:.3f} "
            f"center {hit_center.hex()}")
    mon_cmd(mon, "sendkey q")
    wait_for(ser, "guest-exit: press a key", 10)
    mon_cmd(mon, "sendkey spc")
    out = wait_for(ser, "llm-unikernel> ", 10).decode(errors="replace")
    if "ray: halted after" not in out:
        raise SystemExit(f"{tag}: ray did not halt cleanly:\n{out}")

    # Diagonal slide. Eight `d` is 45 degrees. Twenty steps into the east
    # wall must keep moving on y; a combined-cell test stops both axes.
    # Eight more `d` faces south. The center column then hits the south
    # wall at about 3.0 cells, or about 5.1 if y was blocked with x.
    # Row 36% is wall only for the closer one. The center row is wall
    # either way, and the enemy is behind the player.
    ser.sendall(b"ray\r")
    time.sleep(0.4)
    tap_keys(mon, "d", 8)
    tap_keys(mon, "w", 20)
    tap_keys(mon, "d", 8)
    time.sleep(0.8)
    w, h, rgb = screendump(mon, ppm)
    cx = view_w(w) // 2
    def view_pix(y):
        return bytes(rgb[(y * w + cx) * 3:(y * w + cx) * 3 + 3])
    slide_mid = view_pix(h // 2)
    slide_row = view_pix(h * 36 // 100)
    write_png(os.path.join(BUILD, f"guest-ray-slide-{tag}.png"), w, h, rgb)
    if slide_mid != RAY_WALL or slide_row != RAY_WALL:
        raise SystemExit(
            f"{tag}: ray slide mid {slide_mid.hex()} row {slide_row.hex()}")
    mon_cmd(mon, "sendkey q")
    wait_for(ser, "guest-exit: press a key", 10)
    mon_cmd(mon, "sendkey spc")
    out = wait_for(ser, "llm-unikernel> ", 10).decode(errors="replace")
    if "ray: halted after" not in out:
        raise SystemExit(f"{tag}: ray slide did not halt cleanly:\n{out}")

    for name, exit_kind, patterns in BAD_GUESTS:
        ser.sendall(f"run {name}\r".encode())
        wait_for(ser, "guest-exit: press a key", 15)
        mon_cmd(mon, "sendkey spc")
        out = wait_for(ser, "llm-unikernel> ", 10).decode(errors="replace")
        if f"{name}: {exit_kind} after" not in out:
            raise SystemExit(f"{tag}: {name} should end in {exit_kind}:\n{out}")
        for pat in patterns:
            if not re.search(pat, out):
                raise SystemExit(f"{tag}: {name} report does not match {pat!r}:\n{out}")
    return (f"  rect ok, pong {secs:.1f} s {vsyncs} frames, paddle {y0}->{y1},"
            f" ray east {east_wall:.2f} moved {moved_wall:.2f} wall {near_wall:.2f}"
            f" south {south_wall:.2f}"
            f" north door {north_door:.3f} sprite {north_sprite:.3f} hit {hit_down:.2f}"
            f" fills {ray_fills} slide ok,"
            f" {len(BAD_GUESTS)} sandbox violations caught")


def notes_persist(firmware):
    """Save a note, drop a second one, set instructions, reboot, and read them back.

    The ordinary boot passes -no-reboot. This VM is allowed to reset, which is
    the only way the notes page can still be there. A new process starts empty.
    """
    tag = f"notes-{firmware}"
    serial_path = os.path.join(BUILD, f"serial-{tag}.sock")
    if os.path.exists(serial_path):
        os.remove(serial_path)
    cmd = ["qemu-system-x86_64"] + machine_args("qemu", tag) + [
        "-vga", "std",
        "-nic", "none",
        "-display", "none",
        "-chardev", f"socket,id=ser,path={serial_path},server=on,wait=on",
        "-serial", "chardev:ser",
    ]
    if firmware in ("uefi", "uefi-native"):
        vars_path = os.path.join(BUILD, f"ovmf-vars-{tag}.fd")
        shutil.copy(OVMF_VARS_SRC, vars_path)
        cmd.extend([
            "-drive", f"if=pflash,format=raw,readonly=on,file={OVMF_CODE}",
            "-drive", f"if=pflash,format=raw,file={vars_path}",
        ])
    err_path = os.path.join(BUILD, f"qemu-{tag}.log")
    err_file = open(err_path, "w")
    proc = subprocess.Popen(cmd, stdout=err_file, stderr=subprocess.STDOUT)
    ser = None
    try:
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
                raise SystemExit(f"{tag}: qemu exited early ({proc.returncode}); see {err_path}")
            time.sleep(0.05)
        if ser is None:
            raise SystemExit(f"{tag}: serial socket never came up")

        def shell(line, timeout):
            ser.sendall(line.encode() + b"\r")
            return wait_for(ser, "llm-unikernel> ", timeout).decode(errors="replace").replace("\r", "")

        first = wait_for(ser, "llm-unikernel> ", BOOT_TIMEOUT, fail=GRUB_FAILURES)
        if b"notes      restored" in first:
            raise SystemExit(f"{tag}: a fresh boot already had notes:\n{first.decode(errors='replace')[-1500:]}")

        remember = '{"name": "remember", "arguments": {"note": "persist-check"}}'
        gone = '{"name": "remember", "arguments": {"note": "persist-gone"}}'
        forget = '{"name": "forget", "arguments": {"n": 2}}'
        instr = '{"name": "set_instructions", "arguments": {"text": "persist-rules"}}'
        out = shell("toolcall " + remember, 20)
        if "saved as note 1" not in out:
            raise SystemExit(f"{tag}: remember:\n{out}")
        out = shell("toolcall " + gone, 20)
        if "saved as note 2" not in out:
            raise SystemExit(f"{tag}: second remember:\n{out}")
        out = shell("toolcall " + forget, 20)
        if "forgot note 2" not in out:
            raise SystemExit(f"{tag}: forget:\n{out}")
        out = shell("toolcall " + instr, 20)
        if "instructions replaced" not in out:
            raise SystemExit(f"{tag}: set_instructions:\n{out}")
        listed = shell("notes", 10)
        if ("store      0x3145544f4e4d4c4c" not in listed or "note 1     persist-check" not in listed
                or "persist-gone" in listed or "instructions persist-rules" not in listed):
            raise SystemExit(f"{tag}: notes before reboot:\n{listed}")

        ser.sendall(b"reboot\r")
        wait_for(ser, "rebooting", 10)
        wait_for(ser, "llm-unikernel: long mode", BOOT_TIMEOUT, fail=GRUB_FAILURES)
        back = wait_for(ser, "llm-unikernel> ", BOOT_TIMEOUT).decode(errors="replace").replace("\r", "")
        again = shell("notes", 10)
        if ("notes      restored 1" not in back or "note 1     persist-check" not in again
                or "persist-gone" in again or "instructions persist-rules" not in again
                or "store      0x3145544f4e4d4c4c" not in again):
            raise SystemExit(f"{tag}: notes did not survive reboot:\n{back[-2000:]}\n{again}")
        return " notes persist"
    finally:
        if ser is not None:
            ser.close()
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)
        err_file.close()


def boot(firmware, profile="qemu"):
    os.makedirs(BUILD, exist_ok=True)
    tag = firmware if profile == "qemu" else f"{firmware}-{profile}"
    if MODULE_MIB:
        tag = f"mod{MODULE_MIB}-{tag}"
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
    if firmware in ("uefi", "uefi-native"):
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
            needles = ["llm-unikernel: long mode"]
            if MODULE_MIB:
                needles = list(LOAD_NEEDLES) + needles
            seq_start = time.time()
            banner, times = wait_seq(ser, needles, BOOT_TIMEOUT, fail=GRUB_FAILURES)
            mon_cmd(mon, "sendkey x")
            if b"llm-unikernel> " not in banner:
                banner += wait_for(ser, "llm-unikernel> ", BOOT_TIMEOUT)
            # QEMU holds the guest until the serial client connects, so this
            # is close to power-on to prompt.
            prompt_at = time.time() - seq_start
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

        # Empty lines spread over more than one cursor blink period (0.6 s at
        # 100 Hz), so at least one Enter lands while the bar is showing. A bar
        # that is not erased on newline then stays behind on a prompt line.
        for _ in range(6):
            mon_cmd(mon, "sendkey ret")
            time.sleep(0.15)
        time.sleep(0.3)

        mon_cmd(mon, f"screendump {ppm_path}")
        time.sleep(0.2)

        with open(log_path, "w") as f:
            f.write(text)

        required = [
            "long mode",
            "efer.lma=1",
            "cr0.pg=1",
            "cr4.pae=1",
            "framebuffer",
            "uefi (native stub)" if DISK else "multiboot2",
            "timer      lapic timer is running at 100 hz",
            "selftest ok",
            "llm-unikernel> ",
            "ps/2",
            "show this list",
            "pulse the 8042",
        ] + EXTRA_REQUIRED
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
        bars = cursor_bars(w, h, rgb)
        if len(bars) > 1:
            write_png(png_path, w, h, rgb)
            raise SystemExit(f"{tag}: cursor bar left behind; bars at (row, col) {bars}; see {png_path}")
        write_png(png_path, w, h, rgb)
        guest_note = ""
        if profile == "qemu" and not MODULE_MIB:
            guest_note = (guest_checks(ser, mon, tag) + repair_checks(ser, mon, tag)
                          + tool_checks(ser, tag))
        mon.sendall(b"quit\n")
        proc.wait(timeout=10)
        if profile == "qemu" and not MODULE_MIB:
            guest_note += notes_persist(firmware)
        timing = (f"  long mode at {times['llm-unikernel: long mode']:.2f}s,"
                  f" prompt at {prompt_at:.2f}s")
        if MODULE_MIB:
            load = times[LOAD_NEEDLES[1]] - times[LOAD_NEEDLES[0]]
            timing = f"  module {MODULE_MIB} MiB loaded by {LOADER} in {load:.1f}s," + timing[1:]
        print(f"{tag} [{pick_accel()}]: ok  fb {w}x{h}{timing}{guest_note}  log {log_path}  png {png_path}")
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)
        err_file.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--firmware", choices=("bios", "uefi", "uefi-native"), default="bios")
    p.add_argument("--profile", choices=PROFILES + ("all",), default="all")
    p.add_argument("--module-mib", type=int, default=0,
                   help="boot a copy of the ISO with a GRUB module2 of this many MiB "
                        "and check every page of it in the kernel")
    p.add_argument("--mem", help="guest RAM, e.g. 3072M (default 512M/2048M by profile)")
    p.add_argument("--clean", action="store_true",
                   help="delete the module ISO and its staging tree afterwards")
    args = p.parse_args()
    global ISO, DISK, MEM_OVERRIDE, BOOT_TIMEOUT, MODULE_MIB, LOAD_NEEDLES, LOADER
    MEM_OVERRIDE = args.mem
    native = args.firmware == "uefi-native"
    if native:
        DISK = EFI_IMG
        LOAD_NEEDLES = ("llm-unikernel efi: stub", "llm-unikernel efi: exit boot services")
        LOADER = "the efi stub"
    if args.module_mib:
        MODULE_MIB = args.module_mib
        if native:
            DISK = build_module_img(args.module_mib)
        else:
            ISO = build_module_iso(args.module_mib)
        # Room for the module plus the kernel, GRUB, and firmware. GRUB keeps
        # modules below 4 GiB, so past about 3 GiB more RAM does not help.
        MEM_OVERRIDE = MEM_OVERRIDE or f"{max(3072, args.module_mib + 2048)}M"
        # GRUB reads the module through the firmware disk services, and TCG
        # is slow at that. The point is to measure it, not to race it.
        BOOT_TIMEOUT = 1800
        EXTRA_REQUIRED.extend([f"modules    1", TEST_MODULE_NAME, "modtest    ok"])
    if native:
        if not os.path.exists(DISK):
            raise SystemExit(f"missing {DISK}; run make efi-img")
    else:
        if not os.path.exists(ISO):
            raise SystemExit(f"missing {ISO}; run make iso")
        check_el_torito()
    profiles = PROFILES if args.profile == "all" else (args.profile,)
    try:
        for profile in profiles:
            boot(args.firmware, profile)
    finally:
        if args.clean and MODULE_MIB:
            # A 2 GiB module is about 4 GiB on disk with its ISO.
            shutil.rmtree(os.path.join(BUILD, f"mod-{MODULE_MIB}"), ignore_errors=True)
            for path in (ISO, DISK):
                if path and os.path.exists(path) and "-mod-" in path:
                    os.remove(path)


if __name__ == "__main__":
    try:
        main()
    except TimeoutError as exc:
        print(exc, file=sys.stderr)
        sys.exit(1)
