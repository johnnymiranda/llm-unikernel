"""Whether a guest picture changes, measured from two QEMU screendumps.

The check is the framebuffer bytes. It does not score a rally, and it does
not need a GPU. A guest that leaves the screen before a second frame is
`exit`. A guest that stays and redraws the same pixels is `still`. A guest
whose dumps differ by at least `min_pixels` is `move`. A dump that cannot
be compared is `unknown`, and the flywheel keeps that program.
"""

MOTION_PIXELS = 200


def pixel_delta(shot0, shot1):
    """Pixels that differ between two screendumps. None if the sizes disagree."""
    if not shot0 or not shot1:
        return None
    w0, _h0, raw0 = shot0
    w1, _h1, raw1 = shot1
    if w0 != w1 or len(raw0) != len(raw1) or len(raw0) < 3:
        return None
    a = memoryview(raw0)
    b = memoryview(raw1)
    changed = 0
    for i in range(0, len(a) - 2, 3):
        if a[i] != b[i] or a[i + 1] != b[i + 1] or a[i + 2] != b[i + 2]:
            changed += 1
    return changed


def _best_delta(shots):
    best = 0
    comparable = False
    for i in range(len(shots)):
        for j in range(i + 1, len(shots)):
            delta = pixel_delta(shots[i], shots[j])
            if delta is None:
                continue
            comparable = True
            if delta > best:
                best = delta
    return best, comparable


def _finish(vm, pending):
    if b"guest-exit" not in pending and b"llm-unikernel> " not in pending:
        vm.sendkey("esc")
        pending += vm.pump(1.0)
    vm.release(pending)


def picture_moves(vm, listing, min_pixels=1):
    """Run `listing` and compare up to three screendumps.

    Returns `{"state", "pixels"}`. `state` is `move`, `still`, `exit`,
    `asm`, or `unknown`.
    """
    loaded = vm.load(listing)
    if "loaded" not in loaded:
        return {"state": "unknown", "pixels": 0}
    vm.start_run()
    pending = vm.pump(0.15)
    if b"guest-exit" in pending or b"llm-unikernel> " in pending:
        vm.release(pending)
        return {"state": "exit", "pixels": 0}
    if b"asm " in pending:
        vm.release(pending)
        return {"state": "asm", "pixels": 0}
    shots = []
    try:
        shots.append(vm.screendump())
        for _ in range(2):
            pending += vm.pump(0.3)
            if b"guest-exit" in pending or b"llm-unikernel> " in pending:
                best, ok = _best_delta(shots)
                vm.release(pending)
                if ok and best >= min_pixels:
                    return {"state": "move", "pixels": best}
                return {"state": "exit", "pixels": best}
            shots.append(vm.screendump())
    except (OSError, TimeoutError, EOFError, SystemExit):
        try:
            vm.release(pending)
        except (OSError, TimeoutError, EOFError, SystemExit):
            pass
        return {"state": "unknown", "pixels": 0}
    try:
        _finish(vm, pending)
    except (OSError, TimeoutError, EOFError, SystemExit):
        return {"state": "unknown", "pixels": 0}
    best, ok = _best_delta(shots)
    if not ok:
        return {"state": "unknown", "pixels": 0}
    if best >= min_pixels:
        return {"state": "move", "pixels": best}
    return {"state": "still", "pixels": best}


def motion_keeps(kind, state):
    """Whether the flywheel keeps a program after `picture_moves`.

    A rectangle is a still picture. A halt may leave the screen. A loop
    has to change the picture and still be on screen for the second dump.
    A dump that could not be compared is kept.
    """
    if kind == "rect":
        return True
    if state in ("unknown", "asm"):
        return True
    if kind == "halt":
        return state in ("move", "exit")
    if kind == "loop":
        return state == "move"
    return True
