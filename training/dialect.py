"""Shared prompt text and the holdout leak check.

The prefix is part of every program-writing user turn, in training and in
eval, because `ask` has no separate system role. It is not a held-out
prompt. The leak check compares held-out task text with every training
record and ignores this prefix only in the sense that the held-out strings
themselves must not show up inside it.
"""

import re

# What the model is asked, before the task sentence. Identical at train and eval.
PREFIX = (
    "Write a program in the llm-unikernel guest assembly dialect. "
    "One instruction per line. The entry label is start. "
    "Call only putpixel, fillrect, getkey, vsync, ticks, rand, fb_width, "
    "fb_height, and halt_guest. "
    "Use rax through r15, their 32-bit halves, and their low bytes. "
    "No 16-bit registers, no rip, no privileged opcodes. "
    "Colors are 0xRRGGBB. A game calls vsync once per frame. "
    "A still picture ends with halt_guest. "
    "Reply with the listing only, no markdown.\n\n"
)

WORD = re.compile(r"[A-Za-z0-9_]+")


def extract_listing(text):
    """Pull an assembly listing out of a model reply. None if there is no start label."""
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
    body = []
    for line in lines[start:]:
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


def leak_report(holdout_texts, corpus_parts, n=5):
    """How much held-out text sits inside the training corpus.

    `max_overlap` is the largest number of distinct word n-grams of one
    held-out string that also occur in the corpus. `substring_hits` counts
    held-out strings that occur verbatim, case folded. Both must be zero.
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
    return {
        "n": n,
        "holdouts": len(holdout_texts),
        "max_overlap": worst,
        "max_overlap_id": worst_id,
        "examples": examples,
        "substring_hits": substr,
        "clean": worst == 0 and not substr,
    }
