"""Held-out tasks. Written down before any training run.

Nothing in this file may be copied into a training prompt, a seed comment,
or a mutated program. scripts/flywheel.py and scripts/eval_holdout.py both
refuse a corpus that shares a 5-word gram or a verbatim string with the
texts `leak_texts` returns. They also refuse a corpus that contains a color
or a key from `spec_colors` / `spec_keys`. Wording can change and still
carry the same held-out color.

Repair references are the line a correct patch would emit. They are the
judge's self-test, not a training target.
"""

# Distinctive on purpose: colors, keys, and nouns that the seeds do not use.
PROGRAMS = [
    {
        "id": "rect-a",
        "kind": "rect",
        "prompt": (
            "Paint a 96 by 40 slab of color 0x2244AA with its northwest corner "
            "at x=120 and y=90, then stop."
        ),
        "color": 0x2244AA, "x": 120, "y": 90, "w": 96, "h": 40,
    },
    {
        "id": "rect-b",
        "kind": "rect",
        "prompt": (
            "Place a 50 by 50 square of color 0x10C040 whose origin is x=180 "
            "y=60, and halt."
        ),
        "color": 0x10C040, "x": 180, "y": 60, "w": 50, "h": 50,
    },
    {
        "id": "pong-a",
        "kind": "pong",
        "prompt": (
            "Held-out rally one. Draw a 10 by 10 puck colored 0xE23B2F that "
            "travels between two 14 by 110 bats colored 0x3DDC97. The near bat "
            "rises when i is pressed and drops when k is pressed. The far bat "
            "tracks the puck. After the puck passes a bat, add one tally mark "
            "colored 0xF4E409. The puck has to keep moving and must not rest "
            "on an edge. The letter x ends the rally."
        ),
        "ball": 0xE23B2F, "paddle": 0x3DDC97, "score": 0xF4E409,
        "up": "i", "down": "k", "quit": "x",
    },
    {
        "id": "pong-b",
        "kind": "pong",
        "prompt": (
            "Held-out rally two. Repeat the traveling 0xE23B2F puck and the "
            "0x3DDC97 bats, near bat on i and k, far bat following, a 0xF4E409 "
            "tally after a pass, and x to quit. The puck box has to change "
            "position across frames and must not sit against an edge."
        ),
        "ball": 0xE23B2F, "paddle": 0x3DDC97, "score": 0xF4E409,
        "up": "i", "down": "k", "quit": "x",
    },
    {
        "id": "flappy-a",
        "kind": "flappy",
        "prompt": (
            "Held-out hopper. A 16 by 16 bird colored 0xF0C020 falls until "
            "space is pressed, which lifts it. A green bar waits ahead. "
            "Touching the bar or the ground must halt, and must not fault."
        ),
        "bird": 0xF0C020, "key": "spc",
    },
]

REPAIRS = [
    {
        "id": "repair-null",
        "kind": "repair",
        "prompt": (
            "Held-out null. The load through r14 is unmapped. Emit the one "
            "line that makes the guest halt with rdi holding 19."
        ),
        "line": 3,
        "reference": "mov rax, 19",
        "source": """start:
    mov r14, 0
    mov rax, [r14]
    mov rdi, rax
    call vsync
    call halt_guest
""",
    },
    {
        "id": "repair-div",
        "kind": "repair",
        "prompt": (
            "Held-out quotient. r13 is zero, so the division faults. Emit the "
            "one line that divides by 9 and then halts."
        ),
        "line": 4,
        "reference": "mov r13, 9",
        "source": """start:
    mov rax, 84
    xor edx, edx
    mov r13, 0
    div r13
    mov rdi, rax
    call vsync
    call halt_guest
""",
    },
]


def leak_texts():
    """(id, text) pairs that must not occur in the training corpus."""
    out = [(p["id"], p["prompt"]) for p in PROGRAMS]
    for r in REPAIRS:
        out.append((r["id"], r["prompt"]))
        out.append((r["id"] + ":src", r["source"]))
        out.append((r["id"] + ":fix", r["reference"]))
    return out


SPEC_COLOR_FIELDS = ("color", "ball", "paddle", "score", "bird")
SPEC_KEY_FIELDS = ("up", "down", "quit", "key")


def spec_colors():
    """Colors named on a held-out task. None of these may be trained."""
    out = set()
    for prog in PROGRAMS:
        for field in SPEC_COLOR_FIELDS:
            value = prog.get(field)
            if isinstance(value, int):
                out.add(value)
    return out


def spec_keys():
    """Keys named on a held-out task. `spc` is the space bar."""
    out = set()
    for prog in PROGRAMS:
        for field in SPEC_KEY_FIELDS:
            value = prog.get(field)
            if isinstance(value, str) and value:
                out.add(value)
    return out


def by_id(i):
    for p in PROGRAMS:
        if p["id"] == i:
            return p
    for r in REPAIRS:
        if r["id"] == i:
            return r
    return None
