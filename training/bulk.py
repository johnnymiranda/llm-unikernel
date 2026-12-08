"""Dialect-correct games for round 11.

Each program is a short listing the host assembler accepts. Storage labels
sit before `start:`. Memory operands that need a size say `qword`. Calls
are the only use of an ABI name. Registers are 64-, 32-, or 8-bit.

Rally and fall programs carry a smoke spec. Speeds, the bat step, and the
score mark stay inside the band the live judge already accepts: the bat
is in the left third, eight presses lift it by at least 16 pixels, the
dot is not parked on an edge, and one 8 by 8 mark is 64 pixels. Fall
programs halt on the post or the bottom. Held-out colors and the keys
i, k, and x are not used.
"""

import holdout

BANNED = set(holdout.spec_colors())
COLORS = [
    0x2060E0, 0xC04040, 0x40A0C0, 0xE07020, 0xF0A202, 0x7DCEA0,
    0xE6E1D4, 0x44AAFF, 0xFFFFFF, 0xC0A030, 0x8040C0, 0x20C0A0,
    0x181410, 0x101218, 0x3A7A3A, 0x3355CC, 0x882211, 0x55AA88,
    0xCC8844, 0x6622AA, 0x228866, 0xAA5522, 0x4488CC, 0xD07040,
    0x60D0A0, 0xA03060, 0x303840, 0xC8B070, 0x5070B0, 0xB04070,
    0x20A070, 0x904060, 0x406090, 0xD0A060,
]
# Up, down, quit. None of these is the held-out i/k/x rally.
TRIPS = [
    ("a", "z", "o"),
    ("e", "d", "p"),
    ("j", "l", "u"),
    ("f", "v", "b"),
    ("h", "n", "m"),
    ("g", "t", "r"),
    ("y", "c", "w"),
    ("q", "s", "a"),
    ("p", "l", "e"),
    ("n", "b", "g"),
    ("m", "r", "t"),
    ("u", "o", "d"),
]
FALL_KEYS = list("abcdefghjlmnpqrstuvw")
STEPS = (8, 10, 12, 14, 18)
SPEEDS = (6, 8, 10)


def hx(value):
    return f"0x{value:06X}"


def take_colors(n, index):
    out = []
    step = 0
    while len(out) < n:
        color = COLORS[(index + step) % len(COLORS)]
        step += 1
        if color not in out:
            out.append(color)
        if step > len(COLORS) + n:
            raise RuntimeError("palette ran out")
    return out


def _prog(ident, kind, source, prompt, spec):
    if not source.endswith("\n"):
        source += "\n"
    return {
        "id": ident,
        "source": source,
        "kind": kind,
        "prompts": [prompt],
        "spec": spec,
        "origin": "bulk",
        "copies": 1,
        "curriculum": True,
        "long": False,
    }


def _rect(ident, color, x, y, w, h, extra=None):
    lines = [
        "start:",
        f"    mov rdi, {x}",
        f"    mov rsi, {y}",
        f"    mov rdx, {w}",
        f"    mov rcx, {h}",
        f"    mov r8, {hx(color)}",
        "    call fillrect",
    ]
    if extra:
        lines.extend(extra)
    lines.extend([
        "    call vsync",
        "    call halt_guest",
    ])
    prompt = (
        f"Fill a {w} by {h} block of color {hx(color)} at x={x}, y={y} and halt."
    )
    return _prog(ident, "rect", "\n".join(lines), prompt,
                 {"color": color, "x": x, "y": y, "w": w, "h": h})


def rects():
    # The shell redraws the top of the framebuffer after halt, so a block
    # there is gone before the pixel count. Keep the box below that band.
    xs = (8, 40, 96, 160, 240, 320, 420, 520)
    ys = (96, 140, 200, 280, 380)
    sizes = ((40, 24), (64, 20), (80, 16), (48, 36), (28, 32))
    out = []
    n = 0
    for x in xs:
        for y in ys:
            for w, h in sizes:
                if x + w >= 1000 or y + h >= 740 or w * h < 200:
                    continue
                color = COLORS[n % len(COLORS)]
                out.append(_rect(f"bulk-rect-{n:03d}", color, x, y, w, h))
                n += 1
    return out


def pairs():
    out = []
    for n in range(40):
        c0, c1 = take_colors(2, n + 3)
        x0, y0, w0, h0 = 20 + (n % 5) * 30, 96 + (n % 4) * 28, 48, 24
        x1, y1 = 280 + (n % 6) * 40, 80 + (n % 3) * 36
        extra = [
            f"    mov rdi, {x1}",
            f"    mov rsi, {y1}",
            "    mov rdx, 36",
            "    mov rcx, 36",
            f"    mov r8, {hx(c1)}",
            "    call fillrect",
        ]
        prog = _rect(f"bulk-pair-{n:03d}", c0, x0, y0, w0, h0, extra)
        prog["prompts"] = [(
            f"Fill a {w0} by {h0} block of color {hx(c0)} at x={x0}, y={y0}, "
            f"then a 36 by 36 block of color {hx(c1)} at x={x1}, y={y1}, and halt."
        )]
        out.append(prog)
    return out


def _rally(n, obstacle, twin):
    up, down, quit = TRIPS[n % len(TRIPS)]
    step = STEPS[(n // len(TRIPS)) % len(STEPS)]
    speed = SPEEDS[(n // (len(TRIPS) * len(STEPS))) % len(SPEEDS)]
    field, bat, dot, pip, extra = take_colors(5, n + 7)
    tag = "bulk-hit" if obstacle else "bulk-twin" if twin else "bulk-rally"
    lines = [
        f"FIELD equ {hx(field)}",
        f"BAT equ {hx(bat)}",
        f"DOTC equ {hx(dot)}",
        f"PIP equ {hx(pip)}",
        f"STEP equ {step}",
        "",
        "span: dq 0",
        "bat_y: dq 0",
        "dot_x: dq 0",
        "dot_y: dq 0",
        "vx: dq 0",
        "vy: dq 0",
        "pips: dq 0",
    ]
    if twin:
        lines.append("orb_y: dq 0")
    lines.extend([
        "",
        "start:",
        "    call fb_width",
        "    mov qword [span], rax",
        "    mov qword [bat_y], 280",
        "    mov qword [dot_x], 140",
        "    mov qword [dot_y], 200",
        f"    mov qword [vx], {-speed}",
        "    mov qword [vy], 5",
    ])
    if twin:
        lines.append("    mov qword [orb_y], 60")
    lines.extend([
        "frame:",
        "    mov rdi, 0",
        "    mov rsi, 0",
        "    mov rdx, [span]",
        "    mov rcx, 768",
        "    mov r8, FIELD",
        "    call fillrect",
        "keys:",
        "    call getkey",
        "    test rax, rax",
        "    jz move",
        f"    cmp rax, '{quit}'",
        "    je quit",
        f"    cmp rax, '{up}'",
        "    jne not_up",
        "    sub qword [bat_y], STEP",
        "not_up:",
        f"    cmp rax, '{down}'",
        "    jne keys",
        "    add qword [bat_y], STEP",
        "    jmp keys",
        "move:",
        "    mov rax, [vx]",
        "    add qword [dot_x], rax",
        "    mov rax, [vy]",
        "    add qword [dot_y], rax",
        "    cmp qword [dot_x], 24",
        "    jg x_hi",
        "    mov qword [dot_x], 420",
        "    neg qword [vx]",
        "    inc qword [pips]",
        "x_hi:",
        "    mov rax, [span]",
        "    sub rax, 20",
        "    cmp qword [dot_x], rax",
        "    jl y_lo",
        "    mov qword [dot_x], rax",
        "    neg qword [vx]",
        "y_lo:",
        "    cmp qword [dot_y], 8",
        "    jg y_hi",
        "    mov qword [dot_y], 8",
        "    neg qword [vy]",
        "y_hi:",
        "    mov rax, 700",
        "    cmp qword [dot_y], rax",
        "    jl hit",
        "    mov qword [dot_y], 700",
        "    neg qword [vy]",
    ])
    if obstacle:
        lines.extend([
            "hit:",
            "    mov rax, [dot_x]",
            "    cmp rax, 600",
            "    jl draw",
            "    cmp rax, 640",
            "    jg draw",
            "    mov rax, [dot_y]",
            "    cmp rax, 160",
            "    jl draw",
            "    cmp rax, 280",
            "    jg draw",
            "    neg qword [vx]",
            "    mov qword [dot_x], 580",
        ])
    else:
        lines.append("hit:")
    if twin:
        lines.extend([
            "    add qword [orb_y], 4",
            "    cmp qword [orb_y], 680",
            "    jl draw",
            "    mov qword [orb_y], 40",
        ])
    lines.extend([
        "draw:",
        "    mov rdi, 16",
        "    mov rsi, [bat_y]",
        "    mov rdx, 14",
        "    mov rcx, 96",
        "    mov r8, BAT",
        "    call fillrect",
        "    mov rdi, [dot_x]",
        "    mov rsi, [dot_y]",
        "    mov rdx, 12",
        "    mov rcx, 12",
        "    mov r8, DOTC",
        "    call fillrect",
    ])
    if obstacle:
        lines.extend([
            "    mov rdi, 600",
            "    mov rsi, 160",
            "    mov rdx, 40",
            "    mov rcx, 120",
            f"    mov r8, {hx(extra)}",
            "    call fillrect",
        ])
    if twin:
        lines.extend([
            "    mov rdi, 760",
            "    mov rsi, [orb_y]",
            "    mov rdx, 10",
            "    mov rcx, 10",
            f"    mov r8, {hx(extra)}",
            "    call fillrect",
        ])
    lines.extend([
        "    mov r13, [pips]",
        "    mov rdi, 40",
        "pip_row:",
        "    test r13, r13",
        "    jz frame_end",
        "    mov rsi, 16",
        "    mov rdx, 8",
        "    mov rcx, 8",
        "    mov r8, PIP",
        "    call fillrect",
        "    add rdi, 12",
        "    dec r13",
        "    jmp pip_row",
        "frame_end:",
        "    call vsync",
        "    jmp frame",
        "quit:",
        "    call halt_guest",
    ])
    prompt = (
        f"Bar {hx(bat)} rises on {up} and drops on {down}. {quit} quits. "
        f"Dot {hx(dot)} crosses field {hx(field)} at speed {speed}, step {step}. "
        f"Pip {hx(pip)} is drawn after the dot reaches the left."
    )
    if obstacle:
        prompt += f" A mid-court block of color {hx(extra)} reverses the dot."
    if twin:
        prompt += f" A second dot of color {hx(extra)} travels down the right."
    spec = {"ball": dot, "paddle": bat, "score": pip, "up": up, "down": down, "quit": quit}
    return _prog(f"{tag}-{n:03d}", "loop", "\n".join(lines), prompt, spec)


def rallies():
    out = [_rally(n, False, False) for n in range(180)]
    out.extend(_rally(n, True, False) for n in range(48))
    out.extend(_rally(n, False, True) for n in range(36))
    return out


def falls():
    out = []
    for n in range(80):
        key = FALL_KEYS[n % len(FALL_KEYS)]
        rise = 8 + (n % 5)
        field, body, post = take_colors(3, n + 11)
        lines = [
            f"FIELD equ {hx(field)}",
            f"BODY equ {hx(body)}",
            f"POST equ {hx(post)}",
            "SIDE equ 18",
            "GAP equ 150",
            "GAP_Y equ 220",
            "",
            "view_h: dq 0",
            "tile_x: dq 0",
            "tile_y: dq 0",
            "rise: dq 0",
            "post_x: dq 0",
            "",
            "start:",
            "    call fb_height",
            "    mov qword [view_h], rax",
            "    mov qword [tile_x], 80",
            "    mov qword [tile_y], 60",
            "    mov qword [rise], 0",
            "    mov qword [post_x], 720",
            "frame:",
            "    mov rdi, 0",
            "    mov rsi, 0",
            "    mov rdx, 1024",
            "    mov rcx, [view_h]",
            "    mov r8, FIELD",
            "    call fillrect",
            "    call getkey",
            f"    cmp rax, '{key}'",
            "    jne coast",
            f"    mov qword [rise], {rise}",
            "coast:",
            "    mov rax, 3",
            "    cmp qword [rise], 0",
            "    je apply",
            "    sub qword [rise], 1",
            "    mov rax, -7",
            "apply:",
            "    add qword [tile_y], rax",
            "    cmp qword [tile_y], 0",
            "    jge fall_ok",
            "    mov qword [tile_y], 0",
            "fall_ok:",
            "    sub qword [post_x], 4",
            "    mov rax, [view_h]",
            "    sub rax, SIDE",
            "    cmp qword [tile_y], rax",
            "    jge dead",
            "    mov rax, [post_x]",
            "    add rax, 22",
            "    cmp rax, [tile_x]",
            "    jl draw",
            "    mov rax, [tile_x]",
            "    add rax, SIDE",
            "    cmp qword [post_x], rax",
            "    jge draw",
            "    mov rax, [tile_y]",
            "    cmp rax, GAP_Y",
            "    jl dead",
            "    add rax, SIDE",
            "    mov rcx, GAP_Y",
            "    add rcx, GAP",
            "    cmp rax, rcx",
            "    jg dead",
            "draw:",
            "    mov rdi, [post_x]",
            "    mov rsi, 0",
            "    mov rdx, 22",
            "    mov rcx, GAP_Y",
            "    mov r8, POST",
            "    call fillrect",
            "    mov rdi, [post_x]",
            "    mov rsi, GAP_Y",
            "    add rsi, GAP",
            "    mov rdx, 22",
            "    mov rcx, 400",
            "    mov r8, POST",
            "    call fillrect",
            "    mov rdi, [tile_x]",
            "    mov rsi, [tile_y]",
            "    mov rdx, SIDE",
            "    mov rcx, SIDE",
            "    mov r8, BODY",
            "    call fillrect",
            "    call vsync",
            "    jmp frame",
            "dead:",
            "    call halt_guest",
        ]
        prompt = (
            f"Square {hx(body)} falls. {key} sets upward speed {rise}. "
            f"Post {hx(post)} approaches over field {hx(field)}. "
            "A touch or the bottom edge halts."
        )
        out.append(_prog(
            f"bulk-fall-{n:03d}", "halt", "\n".join(lines), prompt,
            {"bird": body, "key": key},
        ))
    return out


def bounces():
    out = []
    for n in range(120):
        field, dot = take_colors(2, n + 5)
        side = (12, 16, 20, 24)[n % 4]
        vx = 3 + (n % 6)
        vy = 2 + ((n // 3) % 5)
        lines = [
            f"FIELD equ {hx(field)}",
            f"DOTC equ {hx(dot)}",
            f"SIDE equ {side}",
            "",
            "wide: dq 0",
            "tall: dq 0",
            "x: dq 0",
            "y: dq 0",
            "vx: dq 0",
            "vy: dq 0",
            "",
            "start:",
            "    call fb_width",
            "    mov qword [wide], rax",
            "    call fb_height",
            "    mov qword [tall], rax",
            "    mov qword [x], 40",
            "    mov qword [y], 60",
            f"    mov qword [vx], {vx}",
            f"    mov qword [vy], {vy}",
            "frame:",
            "    mov rdi, 0",
            "    mov rsi, 0",
            "    mov rdx, [wide]",
            "    mov rcx, [tall]",
            "    mov r8, FIELD",
            "    call fillrect",
            "    mov rax, [vx]",
            "    add qword [x], rax",
            "    mov rax, [vy]",
            "    add qword [y], rax",
            "    cmp qword [x], 0",
            "    jge x_lo",
            "    mov qword [x], 0",
            "    neg qword [vx]",
            "x_lo:",
            "    mov rax, [wide]",
            "    sub rax, SIDE",
            "    cmp qword [x], rax",
            "    jle x_hi",
            "    mov qword [x], rax",
            "    neg qword [vx]",
            "x_hi:",
            "    cmp qword [y], 0",
            "    jge y_lo",
            "    mov qword [y], 0",
            "    neg qword [vy]",
            "y_lo:",
            "    mov rax, [tall]",
            "    sub rax, SIDE",
            "    cmp qword [y], rax",
            "    jle y_hi",
            "    mov qword [y], rax",
            "    neg qword [vy]",
            "y_hi:",
            "    mov rdi, [x]",
            "    mov rsi, [y]",
            "    mov rdx, SIDE",
            "    mov rcx, SIDE",
            "    mov r8, DOTC",
            "    call fillrect",
            "    call vsync",
            "    jmp frame",
        ]
        prompt = (
            f"Block {hx(dot)} of side {side} travels at {vx},{vy} "
            f"over field {hx(field)} and reverses at each edge."
        )
        out.append(_prog(f"bulk-bounce-{n:03d}", "loop", "\n".join(lines), prompt, {}))
    return out


def walks():
    out = []
    for n in range(80):
        field, fg = take_colors(2, n + 9)
        w = (24, 32, 40, 48)[n % 4]
        h = (16, 20, 28)[n % 3]
        speed = 3 + (n % 7)
        y = 40 + (n % 5) * 24
        lines = [
            f"FIELD equ {hx(field)}",
            f"FG equ {hx(fg)}",
            f"WID equ {w}",
            f"HT equ {h}",
            "",
            "wide: dq 0",
            "pos: dq 0",
            "",
            "start:",
            "    call fb_width",
            "    mov qword [wide], rax",
            "    mov qword [pos], 12",
            "frame:",
            "    mov rdi, 0",
            "    mov rsi, 0",
            "    mov rdx, [wide]",
            "    mov rcx, 768",
            "    mov r8, FIELD",
            "    call fillrect",
            f"    add qword [pos], {speed}",
            "    mov rax, [wide]",
            "    sub rax, WID",
            "    cmp qword [pos], rax",
            "    jl draw",
            "    mov qword [pos], 8",
            "draw:",
            "    mov rdi, [pos]",
            f"    mov rsi, {y}",
            "    mov rdx, WID",
            "    mov rcx, HT",
            "    mov r8, FG",
            "    call fillrect",
            "    call vsync",
            "    jmp frame",
        ]
        prompt = (
            f"Block {hx(fg)} sized {w} by {h} walks right at {speed} "
            f"over field {hx(field)} and wraps before the far edge."
        )
        out.append(_prog(f"bulk-walk-{n:03d}", "loop", "\n".join(lines), prompt, {}))
    return out


def pixels():
    out = []
    for n in range(60):
        color = COLORS[n % len(COLORS)]
        step = 2 + (n % 5)
        y0 = 20 + (n % 8) * 18
        lines = [
            "wide: dq 0",
            "px: dq 0",
            "py: dq 0",
            "",
            "start:",
            "    call fb_width",
            "    mov qword [wide], rax",
            "    mov qword [px], 8",
            f"    mov qword [py], {y0}",
            "frame:",
            "    mov rdi, [px]",
            "    mov rsi, [py]",
            f"    mov rdx, {hx(color)}",
            "    call putpixel",
            f"    add qword [px], {step}",
            "    mov rax, [wide]",
            "    sub rax, 2",
            "    cmp qword [px], rax",
            "    jl frame_end",
            "    mov qword [px], 4",
            "    add qword [py], 6",
            "frame_end:",
            "    call vsync",
            "    jmp frame",
        ]
        prompt = (
            f"A pixel of color {hx(color)} steps {step} across the width "
            f"from y={y0} and wraps to the next row."
        )
        out.append(_prog(f"bulk-pix-{n:03d}", "loop", "\n".join(lines), prompt, {}))
    return out


def crosses():
    """A mark that moves every frame, with the branch target defined.

    The label `not_cross` is in the listing. Character constants are one byte.
    """
    keys = ("a", "e", "j", "f", "h", "g")
    steps = (4, 6, 8, 10, 12, 14)
    rows = (120, 180, 240, 300, 360, 420)
    out = []
    n = 0
    for key in keys:
        for step in steps:
            y0 = rows[n % len(rows)]
            color, field = take_colors(2, n + 19)
            lines = [
                f"MARK equ {hx(color)}",
                f"FIELD equ {hx(field)}",
                "mx: dq 0",
                "my: dq 0",
                "",
                "start:",
                "    mov qword [mx], 40",
                f"    mov qword [my], {y0}",
                "frame:",
                "    mov rdi, 0",
                "    mov rsi, 0",
                "    mov rdx, 1024",
                "    mov rcx, 768",
                "    mov r8, FIELD",
                "    call fillrect",
                "    call getkey",
                f"    cmp rax, '{key}'",
                "    jne not_cross",
                "    add qword [my], 8",
                "not_cross:",
                f"    add qword [mx], {step}",
                "    mov rax, 900",
                "    cmp qword [mx], rax",
                "    jl draw",
                "    mov qword [mx], 40",
                "draw:",
                "    mov rdi, [mx]",
                "    mov rsi, [my]",
                "    mov rdx, 16",
                "    mov rcx, 16",
                "    mov r8, MARK",
                "    call fillrect",
                "    call vsync",
                "    jmp frame",
            ]
            prompt = (
                f"Mark {hx(color)} starts at x=40 y={y0} and steps {step} "
                f"to the right each frame over field {hx(field)}. "
                f"Key {key} adds 8 to the row. Label not_cross is defined."
            )
            out.append(_prog(f"bulk-cross-{n:03d}", "loop", "\n".join(lines), prompt, {}))
            n += 1
    return out


def programs():
    """Every generated listing. Deterministic. No held-out color."""
    if BANNED & set(COLORS):
        raise RuntimeError(f"palette contains a held-out color: {BANNED & set(COLORS)}")
    out = []
    out.extend(rects())
    out.extend(pairs())
    out.extend(rallies())
    out.extend(falls())
    out.extend(bounces())
    out.extend(walks())
    out.extend(pixels())
    out.extend(crosses())
    ids = [prog["id"] for prog in out]
    if len(ids) != len(set(ids)):
        raise RuntimeError("bulk ids are not unique")
    prompts = [prog["prompts"][0] for prog in out]
    if len(prompts) != len(set(prompts)):
        raise RuntimeError("bulk prompts are not unique")
    return out
