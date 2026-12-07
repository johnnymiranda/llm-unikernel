"""Shared prompt text and the holdout leak check.

The prefix is part of every program-writing user turn, in training and in
eval, because `ask` has no separate system role. It is not a held-out
prompt. The leak check compares held-out task text with every training
record and ignores this prefix only in the sense that the held-out strings
themselves must not show up inside it.
"""

import re

import holdout

# What the model is asked, before the task sentence. Identical at train and eval.
PREFIX = (
    "Write a program in the llm-unikernel guest assembly dialect. "
    "One instruction per line. The entry label is start. "
    "Call only putpixel, fillrect, getkey, vsync, ticks, rand, fb_width, "
    "fb_height, halt_guest, map_w, map_h, map_cell, spawn_x, spawn_y, spawn_ang, "
    "door_open, sprite_n, sprite_x, sprite_y, and sprite_rgb. "
    "map_cell takes a cell column and row. It returns 0 when the cell is empty, "
    "otherwise 0xRRGGBB with bit 24 set on a door. door_open takes the same pair "
    "and returns 1 when it cleared a door. spawn_x and spawn_y are 16.16 cell "
    "positions. spawn_ang is 0..255. sprite_n is the kernel's sprite count. "
    "sprite_x, sprite_y, and sprite_rgb take an index. "
    "Use rax through r15, their 32-bit halves, and their low bytes. "
    "No 16-bit registers, no rip, no privileged opcodes. "
    "A character constant is one byte between single quotes. "
    "Define every label before a jump uses it. "
    "Colors are 0xRRGGBB. A game calls vsync once per frame. "
    "A game jumps back to its frame label. "
    "The reply ends after the data section. "
    "A still picture ends with halt_guest. "
    "Reply with the listing only, no markdown.\n\n"
)

WORD = re.compile(r"[A-Za-z0-9_]+")
EQU_LINE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\s+equ\b", re.I)
DATA_LINE = re.compile(
    r"[A-Za-z_][A-Za-z0-9_]*\s*:\s*(db|dw|dd|dq|resb|resq)\b",
    re.I,
)


def _header_line(line):
    """A constant, a storage label, a comment, or a blank before `start:`."""
    s = line.strip()
    if not s or s.startswith(";"):
        return True
    code = s.split(";", 1)[0].strip()
    return EQU_LINE.match(code) is not None or DATA_LINE.match(code) is not None


def extract_listing(text):
    """Pull an assembly listing out of a model reply. None if there is no start label.

    Constants and storage labels are written before `start:`. Those lines,
    and comment lines among them, stay in the listing. Prose before that
    header is dropped.
    """
    if not text:
        return None
    lines = []
    for line in text.replace("\r", "").split("\n"):
        if line.strip().startswith("```"):
            continue
        lines.append(line)
    start = None
    for i, line in enumerate(lines):
        s = line.strip()
        # `start` with no colon is still the model's attempt. Do not rewrite
        # it; the assembler is what decides assemble_ok.
        if s == "start:" or s.startswith("start:") or s == "start":
            start = i
            break
    if start is None:
        return None
    begin = start
    while begin > 0 and _header_line(lines[begin - 1]):
        begin -= 1
    body = []
    for line in lines[begin:]:
        s = line.strip().lower()
        if s.startswith("prefill ") or s.startswith("prompt "):
            break
        body.append(line.rstrip())
    while body and not body[-1].strip():
        body.pop()
    if not body:
        return None
    return "\n".join(body) + "\n"


def extract_repair_line(text):
    """The first line of a reply that looks like one instruction."""
    if not text:
        return None
    for line in text.replace("\r", "").split("\n"):
        s = line.strip()
        if not s or s.startswith("```") or s.lower().startswith("prefill"):
            continue
        s = re.sub(r"^\d+\s*:\s*", "", s)
        if re.match(r"^[a-z][a-z0-9]*\b", s):
            return s
    return None


def user_text(task):
    """The user turn `ask` and the trainer both feed the model."""
    return PREFIX + task


def words(text):
    return [w.lower() for w in WORD.findall(text)]


def ngrams(text, n):
    w = words(text)
    if len(w) < n:
        return set()
    return {tuple(w[i:i + n]) for i in range(0, len(w) - n + 1)}


def phrase_in(folded_corpus, text):
    """True when `text` occurs as its own phrase, not as a prefix of a longer token."""
    pat = re.escape(text.strip().lower())
    return re.search(r"(?<![a-z0-9_])" + pat + r"(?![a-z0-9_])", folded_corpus) is not None


HEX6 = re.compile(r"0x([0-9a-fA-F]{6})\b")


def semantic_hits(corpus_parts, colors=None, keys=None):
    """Holdout colors and keys that show up in the corpus.

    A color hits when its 6-digit hex form appears. A one-letter key hits as
    a quoted immediate (`'x'`) or as its own word in a prompt. A memory
    operand `[x]`, a label `x:`, and a coordinate `x=16` are not that key.
    `spc` hits as the word space, the word spc, or `' '`.
    """
    if colors is None:
        colors = holdout.spec_colors()
    if keys is None:
        keys = holdout.spec_keys()
    blob = "\n".join(corpus_parts)
    folded = blob.lower()
    hits = []
    seen = set()
    for match in HEX6.finditer(blob):
        value = int(match.group(1), 16)
        if value in colors and value not in seen:
            seen.add(value)
            hits.append(f"color:0x{value:06X}")
    for key in sorted(keys):
        if key == "spc":
            if (re.search(r"(?<![a-z0-9_])space(?![a-z0-9_])", folded) or
                    re.search(r"(?<![a-z0-9_])spc(?![a-z0-9_])", folded) or
                    "' '" in blob):
                hits.append("key:spc")
            continue
        if len(key) != 1:
            if re.search(r"(?<![a-z0-9_])" + re.escape(key.lower()) + r"(?![a-z0-9_])", folded):
                hits.append(f"key:{key}")
            continue
        # `[x]` and `x:` are a label. `x=16` is a coordinate. `'x'` is the key.
        if re.search(r"(?<![A-Za-z0-9_\[\]])" + re.escape(key) + r"(?![A-Za-z0-9_=:])", blob, re.I):
            hits.append(f"key:{key}")
    return hits


def leak_report(holdout_texts, corpus_parts, n=5):
    """How much held-out text sits inside the training corpus.

    `max_overlap` is the largest number of distinct word n-grams of one
    held-out string that also occur in the corpus. `substring_hits` counts
    held-out strings that occur verbatim, case folded. `semantic` lists
    holdout colors and keys found in the corpus. All three must be empty.
    """
    corpus = "\n".join(corpus_parts)
    folded = corpus.lower()
    corp = ngrams(corpus, n)
    examples = []
    worst = 0
    worst_id = ""
    substr = []
    for label, text in holdout_texts:
        grams = ngrams(text, n)
        inter = grams & corp
        if len(inter) > worst:
            worst = len(inter)
            worst_id = label
            examples = [" ".join(g) for g in sorted(inter)[:6]]
        if phrase_in(folded, text):
            substr.append(label)
    semantic = semantic_hits(corpus_parts)
    return {
        "n": n,
        "holdouts": len(holdout_texts),
        "max_overlap": worst,
        "max_overlap_id": worst_id,
        "examples": examples,
        "substring_hits": substr,
        "semantic": semantic,
        "clean": worst == 0 and not substr and not semantic,
    }


def parse_generation(stdout):
    """Text, stop reason, and the prefill line from an llm_host generate/sample.

    `stop` is `im_end`, `eot`, or `cap`. A missing line means the run did not
    report one, which is treated as a cap.
    """
    out = stdout or ""
    i = out.find("\ntext ")
    j = out.find("\nprefill ", i if i >= 0 else 0)
    text = out[i + 6:j if j > i else None] if i >= 0 else ""
    stop = "cap"
    match = re.search(r"\nstop (\w+)", out)
    if match:
        stop = match.group(1)
    rate = ""
    k = out.rfind("\nprefill ")
    if k >= 0:
        rate = out[k + 1:].strip()
    return text, stop, rate
