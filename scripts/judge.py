"""smoke_ok, run_ok, assemble_ok, patch_at_1 for one listing.

Rectangles: a few hundred pixels of the asked color inside the asked box,
and a clean halt. Pong: the ball's box moves, the up key moves the near
paddle up, a miss grows the score color, and the ball is not pinned to an
edge. Flappy: the flap key lifts the bird, and the guest then halts instead
of faulting. Repairs: one scripted patch round, fixed only when the next
run is clean.
"""

import re

MIN_PIXELS = 200

_REPORT = re.compile(
    r"guest\s+\S+:\s*(halted|fault|timeout|stopped|ran its frames) after (\d+) vsyncs")
_ASM = re.compile(r"^asm\s+\S+:\s*(.+)$", re.M)
_PAIR = re.compile(r"^repair-pair (\{.*\})\s*$", re.M)


def rgb_of(color):
    return bytes(((color >> 16) & 255, (color >> 8) & 255, color & 255))


def parse_report(text):
    text = text.replace("\r", "")
    asm = _ASM.search(text)
    guest = _REPORT.search(text)
    out = {
        "assemble_ok": asm is None and guest is not None,
        "exit": guest.group(1) if guest else ("asm" if asm else "none"),
        "vsyncs": int(guest.group(2)) if guest else 0,
        "asm": asm.group(1).strip() if asm else "",
        "text": text,
    }
    out["run_ok"] = out["assemble_ok"] and out["exit"] in ("halted", "ran its frames") and out["vsyncs"] >= 1
    return out


def count_color(rgb, w, h, color, box=None):
    want = rgb_of(color)
    x0, y0, x1, y1 = box if box else (0, 0, w, h)
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(w, x1), min(h, y1)
    n = 0
    for y in range(y0, y1):
        row = y * w * 3
        for x in range(x0, x1):
            i = row + x * 3
            if rgb[i:i + 3] == want:
                n += 1
    return n


def bbox(rgb, w, h, color, x_range=None):
    want = rgb_of(color)
    xa, xb = x_range if x_range else (0, w)
    minx, miny, maxx, maxy = w, h, -1, -1
    for y in range(h):
        row = y * w * 3
        for x in range(xa, xb):
            i = row + x * 3
            if rgb[i:i + 3] == want:
                if x < minx:
                    minx = x
                if y < miny:
                    miny = y
                if x > maxx:
                    maxx = x
                if y > maxy:
                    maxy = y
    if maxx < 0:
        return None
    return (minx, miny, maxx, maxy)


def _shot_bbox(vm, color, x_range=None, tries=8):
    last = None
    w = h = 0
    for _ in range(tries):
        w, h, rgb = vm.screendump()
        last = (w, h, rgb)
        box = bbox(rgb, w, h, color, x_range)
        if box:
            return box, last
        vm.pump(0.03)
    return None, last


def judge_rect_live(vm, listing, spec):
    """Halt a still picture and count color while the framebuffer still shows it."""
    vm.load(listing)
    vm.start_run()
    data = vm.pump(8)
    pixels = 0
    if b"guest-exit" in data:
        w, h, rgb = vm.screendump()
        box = (spec["x"], spec["y"], spec["x"] + spec["w"], spec["y"] + spec["h"])
        pixels = count_color(rgb, w, h, spec["color"], box)
    text = vm.release(data)
    rep = parse_report(text)
    rep["pixels"] = pixels
    expect = max(1, int(spec["w"]) * int(spec["h"]))
    rep["progress"] = max(0.0, min(1.0, pixels / expect))
    rep["smoke_ok"] = bool(rep["run_ok"] and rep["exit"] == "halted" and pixels >= MIN_PIXELS)
    return rep


def judge_loop(vm, listing, frames=300):
    vm.load(listing)
    # A 300-frame guest on a slow emulator can outlive a 90 second read.
    text = vm.run(frames, timeout=max(180 if frames >= 300 else 30, frames // 5 + 20))
    return parse_report(text)


def judge_pong_live(vm, listing, spec, builtin=None):
    if builtin:
        vm.start_builtin(builtin)
        pending = vm.pump(0.35)
    else:
        loaded = vm.load(listing)
        if "loaded" not in loaded:
            rep = parse_report(loaded)
            rep["smoke_ok"] = False
            rep["progress"] = 0.0
            rep["detail"] = "load did not return"
            return rep
        vm.start_run()
        pending = vm.pump(0.35)
    early = parse_report(pending.decode(errors="replace"))
    if early["exit"] == "asm" or (b"asm " in pending and b"guest-exit" not in pending):
        text = vm.release(pending)
        rep = parse_report(text)
        rep["smoke_ok"] = False
        rep["progress"] = 0.0
        asm = (rep.get("asm") or "").strip()
        rep["detail"] = "did not assemble" + (f": {asm}" if asm else "")
        return rep
    ball0, shot = _shot_bbox(vm, spec["ball"])
    pending += vm.pump(0.25)
    ball1, shot = _shot_bbox(vm, spec["ball"])
    w = shot[0] if shot else 1024
    moved = False
    if ball0 and ball1:
        c0 = ((ball0[0] + ball0[2]) / 2, (ball0[1] + ball0[3]) / 2)
        c1 = ((ball1[0] + ball1[2]) / 2, (ball1[1] + ball1[3]) / 2)
        moved = abs(c0[0] - c1[0]) + abs(c0[1] - c1[1]) >= 4
    pad0, _ = _shot_bbox(vm, spec["paddle"], (0, w // 3))
    for _ in range(8):
        vm.sendkey(spec["up"])
        pending += vm.pump(0.04)
    pending += vm.pump(0.2)
    pad1, _ = _shot_bbox(vm, spec["paddle"], (0, w // 3))
    lifted = bool(pad0 and pad1 and pad1[1] <= pad0[1] - 16)
    samples = [ball0, ball1]
    for _ in range(3):
        pending += vm.pump(0.15)
        b, shot = _shot_bbox(vm, spec["ball"])
        samples.append(b)
        if shot:
            w = shot[0]
    on_edge = []
    for b in samples:
        if not b:
            continue
        on_edge.append(b[0] <= 2 or b[2] >= w - 3)
    stuck = bool(on_edge) and all(on_edge)
    w0, h0, rgb0 = vm.screendump()
    score0 = count_color(rgb0, w0, h0, spec["score"])
    score1 = score0
    grew = False
    for _ in range(24):
        if b"guest-exit" in pending:
            break
        pending += vm.pump(0.25)
        w1, h1, rgb1 = vm.screendump()
        score1 = count_color(rgb1, w1, h1, spec["score"])
        if score1 >= score0 + 40:
            grew = True
            break
    if b"guest-exit" not in pending:
        vm.sendkey(spec["quit"])
        pending += vm.pump(0.4)
    if b"guest-exit" not in pending and b"llm-unikernel> " not in pending:
        vm.sendkey("esc")
        pending += vm.pump(2)
    text = vm.release(pending)
    rep = parse_report(text)
    rep["smoke_ok"] = bool(moved and lifted and grew and not stuck)
    rep["progress"] = (int(moved) + int(lifted) + int(grew) + int(not stuck)) / 4
    rep["detail"] = f"moved={int(moved)} paddle={int(lifted)} score={int(grew)} stuck={int(stuck)} score_px={score0}->{score1}"
    # A rally that we then quit has run, whether or not it reached 300.
    # run_ok for a loop is measured separately with judge_loop.
    return rep


def judge_flappy_live(vm, listing, spec):
    vm.load(listing)
    vm.start_run()
    pending = vm.pump(0.15)
    if b"asm " in pending and b"guest-exit" not in pending:
        text = vm.release(pending)
        rep = parse_report(text)
        rep["smoke_ok"] = False
        rep["progress"] = 0.0
        asm = (rep.get("asm") or "").strip()
        rep["detail"] = "did not assemble" + (f": {asm}" if asm else "")
        return rep
    b0, _ = _shot_bbox(vm, spec["bird"])
    for _ in range(8):
        vm.sendkey(spec["key"])
        pending += vm.pump(0.04)
    pending += vm.pump(0.15)
    b1, _ = _shot_bbox(vm, spec["bird"])
    lifted = bool(b0 and b1 and b1[1] < b0[1] - 2)
    # Stop flapping and let gravity or the bar end the guest.
    if b"guest-exit" not in pending:
        pending += vm.pump(8)
    text = vm.release(pending, timeout=8)
    rep = parse_report(text)
    rep["smoke_ok"] = lifted and rep["exit"] == "halted"
    rep["progress"] = 1.0 if lifted else 0.0
    rep["detail"] = f"lifted={int(lifted)} y0={None if not b0 else b0[1]} y1={None if not b1 else b1[1]} exit={rep['exit']}"
    return rep


def judge_repair(vm, source, line, replacement):
    listing = source.rstrip("\n") + f"\n;patch {line}: {replacement}\n"
    vm.load(listing)
    text = vm.cmd("repair user", timeout=30)
    import json
    pairs = []
    for m in _PAIR.finditer(text.replace("\r", "")):
        pairs.append(json.loads(m.group(1)))
    fixed = bool(pairs) and pairs[0].get("fixed") is True and pairs[0].get("round") == 1
    return {"patch_at_1": fixed, "pairs": len(pairs), "text": text, "fixed_flag": fixed}
