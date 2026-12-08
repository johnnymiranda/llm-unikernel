"""Pick a listing from several samples. The model is a callback.

`draw(user, purpose)` returns `(text, stop, rate, rc)`. `purpose` is
`listing` or `repair`. A candidate is kept when every name it uses is
defined, every character constant is one byte, and the host assembler
accepts it. `motion(listing)` may reject a picture that does not change.
One repair pass splices a single replacement line and checks again.
"""

import re
import sys
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "training"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import dialect  # noqa: E402
import flywheel  # noqa: E402
import grpo  # noqa: E402

_LINE = re.compile(r"line (\d+):\s*(.*)")
_HALT = re.compile(r"\bhalt_guest\b", re.I)


def assemble_fault(listing):
    """The host assembler's first error, or None when the listing assembles."""
    ok, err = flywheel.assemble(listing)
    if ok:
        return None
    message = (err or "assemble failed").strip()
    message = re.sub(r"^error:\s*", "", message)
    line_no = 0
    text = ""
    match = _LINE.search(message)
    if match:
        line_no = int(match.group(1))
        message = match.group(2).strip()
        lines = (listing or "").splitlines()
        if 1 <= line_no <= len(lines):
            text = lines[line_no - 1].strip()
    return line_no, text, message


def listing_fault(listing):
    """A reason to reject `listing`, or None.

    Static label and character-constant checks run before the assembler so
    the repair line names the fault the holdout actually hit.
    """
    if not (listing or "").strip():
        return 0, "", "no listing"
    return grpo.first_fault(listing) or assemble_fault(listing)


def halt_site(listing):
    """The line a still picture can replace. Prefers `halt_guest`."""
    lines = (listing or "").splitlines()
    for i, raw in enumerate(lines, 1):
        code = raw.split(";", 1)[0]
        if _HALT.search(code):
            return i, raw.strip()
    if not lines:
        return 0, ""
    return len(lines), lines[-1].strip()


def repair_user(fault, assembled_fault):
    """The kernel's one-line repair turn, built from a host-side fault."""
    line_no, text, message = fault
    head = "program did not assemble." if assembled_fault else "program failed."
    return (
        f"{head}\n"
        f"line {line_no}: {text}\n"
        f"{message}\n"
        f"emit a replacement for line {line_no}, nothing else."
    )


def splice(listing, line_no, replacement):
    """Replace one 1-based source line. The old indent is kept."""
    lines = (listing or "").splitlines()
    if line_no < 1 or line_no > len(lines) or not replacement:
        return listing or ""
    old = lines[line_no - 1]
    indent = old[:len(old) - len(old.lstrip(" \t"))]
    new = replacement.strip()
    if indent and new[:1] not in (" ", "\t"):
        new = indent + new
    lines[line_no - 1] = new
    text = "\n".join(lines)
    if text and not text.endswith("\n"):
        text += "\n"
    return text


def _consider(user, draw, motion):
    text, stop, rate, rc = draw(user, "listing")
    listing = dialect.extract_listing(text) or ""
    fault = listing_fault(listing)
    assembled_fault = True
    moved = None
    if fault is None and motion is not None and listing:
        moved = motion(listing)
        if moved is False:
            line_no, text_line = halt_site(listing)
            fault = (line_no, text_line, "the picture did not change")
            assembled_fault = False
    return {
        "listing": listing,
        "stop": stop,
        "rate": rate,
        "rc": rc,
        "fault": fault,
        "assembled_fault": assembled_fault,
        "motion": moved,
        "repaired": False,
        "repair_line": "",
    }


def pick_listing(user, draw, k=1, repair=False, motion=None):
    """Best of up to `k` draws. Stops at the first listing that passes.

    `motion` is `listing -> True | False | None`. None skips that candidate's
    motion check. The returned listing is the last attempt when none pass,
    so a scorer still records the failure.
    """
    k = max(1, int(k))
    tries = []
    chosen = None
    for _ in range(k):
        row = _consider(user, draw, motion)
        tries.append(row)
        if row["fault"] is None:
            chosen = row
            break
    repaired = False
    if chosen is None and repair and tries:
        base = next((row for row in reversed(tries) if row["fault"] and row["fault"][0] > 0 and row["listing"]), None)
        if base is not None:
            prompt = repair_user(base["fault"], base["assembled_fault"])
            text, stop, rate, rc = draw(prompt, "repair")
            line = dialect.extract_repair_line(text) or ""
            listing = splice(base["listing"], base["fault"][0], line) if line else base["listing"]
            fault = listing_fault(listing)
            assembled_fault = True
            moved = None
            if fault is None and motion is not None and listing:
                moved = motion(listing)
                if moved is False:
                    line_no, text_line = halt_site(listing)
                    fault = (line_no, text_line, "the picture did not change")
                    assembled_fault = False
            row = {
                "listing": listing,
                "stop": stop,
                "rate": rate,
                "rc": rc,
                "fault": fault,
                "assembled_fault": assembled_fault,
                "motion": moved,
                "repaired": True,
                "repair_line": line,
            }
            tries.append(row)
            if fault is None:
                chosen = row
                repaired = True
    if chosen is None:
        chosen = tries[-1] if tries else {
            "listing": "", "stop": "cap", "rate": "", "rc": 1, "fault": (0, "", "no listing"),
            "assembled_fault": True, "motion": None, "repaired": False, "repair_line": "",
        }
    out = dict(chosen)
    out["tries"] = len(tries)
    out["repaired"] = repaired
    out["accepted"] = out["fault"] is None
    return out
