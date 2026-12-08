#!/usr/bin/env python3
"""Build the phase-7 corpus: seeds, mutations, oracle-filtered samples, repair pairs.

A program enters training/out/sft.jsonl only when the host assembler accepts
it and, unless --no-qemu, the sandbox halts cleanly or reaches the frame cap
with at least one vsync. A loop whose picture does not change between
framebuffer dumps is dropped. `--no-motion` keeps it. A rectangle, a rally, or a hopper whose spec the
smoke judge understands must also pass that judge. Samples come from the packed model at temperature
when --model-bin is set; everything else is dropped. Held-out text from
training/holdout.py is rejected if a 5-word gram, a verbatim phrase, or a
held-out color or key lands in the corpus.

    python3 scripts/flywheel.py                  # needs build/llm-unikernel.iso
    python3 scripts/flywheel.py --no-qemu        # assemble filter only
    python3 scripts/flywheel.py --model-bin build/model.bin
"""

import argparse
import hashlib
import json
import os
import random
import re
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "training"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import bulk  # noqa: E402
import catalog  # noqa: E402
import dialect  # noqa: E402
import holdout  # noqa: E402
import judge  # noqa: E402
import repair_pairs  # noqa: E402

ASMC = os.path.join(ROOT, "build", "host", "asmc")
ISO = os.path.join(ROOT, "build", "llm-unikernel.iso")
OUT = os.path.join(ROOT, "training", "out")
EQU = re.compile(r"^(\s*)([A-Za-z_][A-Za-z0-9_]*)\s+equ\s+(0x[0-9A-Fa-f]+|\d+)\s*$", re.M)
RUN_FRAMES = {"loop": 300}


def record_copies(prog, loop_copies=0):
    """Seeds with a back-edge can be repeated so the close dominates SFT.

    Mutations stay once. Rectangles keep their own copy count.
    """
    copies = int(prog.get("copies") or 1) if prog.get("origin") == "seed" else 1
    if not loop_copies or prog.get("origin") != "seed":
        return copies
    import grpo
    if grpo.has_back_edge(prog.get("source") or ""):
        return int(loop_copies)
    return copies


def record_split(prog):
    """Hold back one fifth of the generated games. Seeds and repairs stay in SFT.

    The held-back rows are GRPO prompts. Supervised training does not see
    them, so a group is not eight copies of a memorized listing.
    """
    if prog.get("origin") != "bulk":
        return "train"
    bucket = int(hashlib.sha256(prog["id"].encode()).hexdigest()[:2], 16)
    return "val" if bucket % 5 == 0 else "train"


def harder_prompt(prompt, prog):
    """Ask the held-back game for a changing picture, not a still frame."""
    kind = prog.get("kind") or ""
    if kind == "rect":
        tail = " Halt after the block. Every name you use must be defined."
    elif kind == "halt":
        tail = " Change the picture across frames, then halt. One still draw is not finished."
    else:
        tail = " Jump back to frame after vsync. The picture must change between frames."
    return prompt + tail


def trainable_seed(spec):
    """Long games stay on disk for the self-test and stay out of the loss."""
    return spec.get("loss", True) and not spec.get("long")


def load_seed(spec):
    path = os.path.join(ROOT, spec["path"])
    with open(path) as f:
        src = f.read()
    return {
        "id": spec["id"],
        "source": src,
        "kind": spec["kind"],
        "prompts": list(spec["prompts"]),
        "spec": dict(spec.get("spec") or {}),
        "origin": "seed",
        "copies": int(spec.get("copies") or 1),
        "curriculum": bool(spec.get("curriculum")),
        "long": bool(spec.get("long")),
    }


def assemble(src):
    if not os.path.exists(ASMC):
        raise SystemExit(f"missing {ASMC}; run make asm-test or make build/host/asmc")
    with tempfile.NamedTemporaryFile("w", suffix=".s", delete=False) as f:
        f.write(src)
        name = f.name
    try:
        r = subprocess.run([ASMC, "--scan", name], capture_output=True, text=True)
    finally:
        os.unlink(name)
    return r.returncode == 0, (r.stderr or r.stdout).strip()


def _colors(src):
    found = []
    for m in EQU.finditer(src):
        val = int(m.group(3), 0)
        if val > 0xFF:
            found.append((m.group(2), val, m.group(0)))
    return found


def _variant(prog, ident, src, prompts, spec=None):
    row = {**prog, "id": ident, "source": src, "prompts": prompts,
           "origin": "mutation", "copies": 1}
    if spec is not None:
        row["spec"] = spec
    return row


def mutate(prog, rng, n):
    """Color, speed, and key variants. Held-out colors and i/k/x are never written.

    Key retargets come first. A paddle listing has several color equs, and a
    small budget used to be spent on those before any key triple was emitted,
    so the model only ever saw w/s/q. A long game is kept once: copying all
    of it under every key triple is how the set filled up with 300-line rows.
    """
    del rng  # the variants are deterministic; the caller owns the shuffle
    if prog.get("long"):
        return []
    banned = set(holdout.spec_colors())
    colors = _colors(prog["source"])
    palette = [c for c in catalog.PALETTE if c not in banned]
    keys, speeds, recolors, shifts = [], [], [], []
    if "'w'" in prog["source"] and "'s'" in prog["source"] and "'q'" in prog["source"]:
        for up, down, quit in catalog.KEYSETS:
            src = (prog["source"].replace("'w'", f"'{up}'", 1)
                   .replace("'s'", f"'{down}'", 1)
                   .replace("'q'", f"'{quit}'", 1))
            spec = dict(prog["spec"])
            spec.update(up=up, down=down, quit=quit)
            prompts = [
                f"Left paddle answers {up} and {down}, the right paddle follows the ball, {quit} quits."
            ]
            keys.append(_variant(prog, f"{prog['id']}.keys{up}{down}", src, prompts, spec))
    for name, delta in (("PAD_STEP", 4), ("AI_STEP", 2)):
        pat = re.compile(rf"^(\s*{name}\s+equ\s+)(\d+)\s*$", re.M)
        m = pat.search(prog["source"])
        if not m:
            continue
        cur = int(m.group(2))
        src = pat.sub(rf"\g<1>{cur + delta}", prog["source"], count=1)
        prompts = [p + f" Step {name} is {cur + delta}." for p in prog["prompts"][:1]]
        speeds.append(_variant(prog, f"{prog['id']}.{name.lower()}", src, prompts))
    # Immediates written as 0xRRGGBB rather than equ. One replacement.
    imm = re.search(r"\b(0x[0-9A-Fa-f]{6})\b", prog["source"])
    if imm and not colors:
        val = int(imm.group(1), 16)
        nxt = palette[(palette.index(val) + 3) % len(palette)] if val in palette else palette[0]
        if nxt != val and nxt not in banned:
            src = prog["source"].replace(imm.group(1), mhex(nxt), 1)
            spec = dict(prog["spec"])
            for k, v in list(spec.items()):
                if v == val:
                    spec[k] = nxt
            if spec.get("w") and spec.get("color"):
                prompts = [f"Draw a {spec['w']} by {spec['h']} block of color {mhex(spec['color'])} "
                           f"at x={spec['x']}, y={spec['y']} and stop."]
            else:
                prompts = [re.sub(imm.group(1), mhex(nxt), p, flags=re.I) for p in prog["prompts"]]
            recolors.append(_variant(prog, f"{prog['id']}.imm", src, prompts, spec))
    for i, (name, val, raw) in enumerate(colors):
        nxt = palette[(palette.index(val) + 1 + i) % len(palette)] if val in palette else palette[i % len(palette)]
        if nxt == val:
            continue
        src = prog["source"].replace(raw, raw.replace(mhex(val), mhex(nxt)), 1)
        spec = dict(prog["spec"])
        for k, v in list(spec.items()):
            if v == val:
                spec[k] = nxt
        prompts = [re.sub(mhex(val), mhex(nxt), p, flags=re.I) for p in prog["prompts"]]
        recolors.append(_variant(prog, f"{prog['id']}.c{i}", src, prompts, spec))
    # A still rectangle shifted 100 pixels right, prompt updated.
    if prog["kind"] == "rect" and prog["spec"].get("w"):
        spec = dict(prog["spec"])
        if spec["x"] + 100 + spec["w"] < 900:
            src = shift_imm(prog["source"], "rdi", spec["x"], spec["x"] + 100)
            if src != prog["source"]:
                spec["x"] = spec["x"] + 100
                col = mhex(spec["color"]) if spec.get("color", 0) > 0xFF else str(spec.get("color"))
                prompts = [
                    f"Draw a {spec['w']} by {spec['h']} block of color {col} at "
                    f"x={spec['x']}, y={spec['y']} and stop."
                ]
                shifts.append(_variant(prog, f"{prog['id']}.shift", src, prompts, spec))
    return (keys + speeds + recolors + shifts)[:n]


def mhex(v):
    return f"0x{v:06X}"


def shift_imm(src, reg, old, new):
    pat = re.compile(rf"(mov\s+{reg}\s*,\s*){old}\b")
    return pat.sub(rf"\g<1>{new}", src, count=1)


def run_timeout(frames, override=0):
    """Seconds for one sandbox run. `override` replaces the frame wait."""
    if frames:
        return override or 180
    return 20


def oracle_qemu(vm, prog, run_timeout_s=0, check_motion=True):
    frames = RUN_FRAMES.get(prog["kind"], 0)
    rep = None
    for attempt in range(2):
        vm.load(prog["source"])
        text = vm.run(frames, timeout=run_timeout(frames, run_timeout_s))
        rep = judge.parse_report(text)
        # The host assembler already accepted this source. An assemble error
        # from the kernel is a dropped serial byte, not a bad program.
        if rep["run_ok"] or rep["exit"] != "asm" or attempt == 1:
            break
    if not rep["run_ok"]:
        return False, rep
    if check_motion and prog.get("kind") == "loop":
        import motion
        got = motion.picture_moves(vm, prog["source"], min_pixels=1)
        if not motion.motion_keeps("loop", got["state"]):
            rep = dict(rep)
            rep["exit"] = "still"
            rep["asm"] = f"changed={got['pixels']}"
            return False, rep
    passed, detail = smoke_oracle(vm, prog)
    if passed:
        return True, rep
    rep = dict(rep)
    rep["exit"] = "smoke"
    rep["asm"] = detail
    return False, rep


def smoke_report(vm, prog):
    """The milestone judge, or None when the spec has nothing to watch.

    `progress` is 0..1: fraction of the rectangle's pixels, of the four
    rally predicates, or whether the bird lifted.
    """
    spec = prog.get("spec") or {}
    if spec.get("ball") and spec.get("paddle") and spec.get("score") and spec.get("up"):
        live = judge.judge_pong_live(vm, prog["source"], spec)
        live["detail"] = live.get("detail") or "pong smoke"
        return live
    if spec.get("bird") and spec.get("key"):
        live = judge.judge_flappy_live(vm, prog["source"], spec)
        live["detail"] = live.get("detail") or "hopper smoke"
        return live
    if spec.get("color") and spec.get("w") and spec.get("h") and "x" in spec and "y" in spec:
        live = judge.judge_rect_live(vm, prog["source"], spec)
        live["detail"] = f"pixels={live.get('pixels', 0)}"
        return live
    return None


def smoke_oracle(vm, prog):
    """The milestone predicate, when the spec carries one. Other programs
    have already satisfied run_ok."""
    live = smoke_report(vm, prog)
    if live is None:
        return True, ""
    return bool(live.get("smoke_ok")), live.get("detail") or ""


ABI_LABELS = {
    "putpixel", "fillrect", "getkey", "vsync", "ticks", "rand",
    "fb_width", "fb_height", "halt_guest", "map_w", "map_h", "map_cell",
    "spawn_x", "spawn_y", "spawn_ang", "door_open", "sprite_n",
    "sprite_x", "sprite_y", "sprite_rgb",
}
LABEL_KEYWORDS = {"byte", "word", "dword", "qword", "ptr"}
LABEL_REGS = {
    "rax", "rbx", "rcx", "rdx", "rsi", "rdi", "rbp", "rsp",
    "eax", "ebx", "ecx", "edx", "esi", "edi", "ebp", "esp",
    "al", "bl", "cl", "dl", "sil", "dil", "bpl", "spl",
    "ax", "bx", "cx", "dx", "si", "di", "sp", "bp", "ah", "bh", "ch", "dh",
    "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15",
    "r8d", "r9d", "r10d", "r11d", "r12d", "r13d", "r14d", "r15d",
    "r8b", "r9b", "r10b", "r11b", "r12b", "r13b", "r14b", "r15b",
    "r8w", "r9w", "r10w", "r11w", "r12w", "r13w", "r14w", "r15w",
    "rip", "cr0", "cr2", "cr3", "cr4", "cr8",
}
LABEL_LINE = re.compile(r"^[ \t]*([A-Za-z_.][A-Za-z0-9_]*):", re.M)


def label_issues(src):
    """Duplicate labels, and labels the assembler rejects as reserved.

    `ticks` is an ABI name. A second `frame:` is the other fault the
    holdout games actually emitted.
    """
    names = LABEL_LINE.findall(src or "")
    issues = []
    seen = {}
    for name in names:
        key = name.lower()
        if key in seen:
            issues.append(f"duplicate:{name}")
        else:
            seen[key] = name
        if key in ABI_LABELS or key in LABEL_KEYWORDS or key in LABEL_REGS:
            issues.append(f"reserved:{name}")
    return issues


def unique_repairs(rows):
    """One row per repair line. Repeated rectangle repairs were half of
    round 2, and both models answered the divide holdout with one of them."""
    seen = set()
    out = []
    for rec in rows:
        key = rec.get("repair") or ""
        if key in seen:
            continue
        seen.add(key)
        out.append(rec)
    return out


def program_for_prompt(programs, prompt):
    for prog in programs:
        if prompt in (prog.get("prompts") or []):
            return prog
    return None


def sample_prompts(programs, rng, n):
    """Curriculum prompts first, then the rest, each group shuffled."""
    first, rest = [], []
    for prog in programs:
        (first if prog.get("curriculum") else rest).extend(prog["prompts"])
    rng.shuffle(first)
    rng.shuffle(rest)
    return (first + rest)[:n]


def sample_model(bin_path, prompts, n_tok, temp_milli, k=1, repair=False, motion=None):
    """Sample up to `k` listings per prompt and keep the first one that assembles.

    `motion(listing)` may reject a picture that does not change. `repair`
    asks the model for one replacement line after the other candidates fail.
    """
    import pick
    host = os.path.join(ROOT, "build", "host", "llm_host")
    if not os.path.exists(host):
        raise SystemExit(f"missing {host}")

    def draw(user, purpose, prompt_tokens=n_tok):
        budget = 64 if purpose == "repair" else prompt_tokens
        mode = "sample" if temp_milli else "generate"
        cmd = [host, bin_path, mode, user, str(budget)]
        if temp_milli:
            cmd.append(str(temp_milli))
        r = subprocess.run(cmd, capture_output=True, text=True)
        text, stop, rate = dialect.parse_generation(r.stdout)
        return text, stop, rate, r.returncode

    rows = []
    for prompt in prompts:
        picked = pick.pick_listing(
            dialect.user_text(prompt), draw, k=k, repair=repair, motion=motion)
        rows.append({
            "prompt": prompt,
            "text": "",
            "listing": picked["listing"],
            "stop": picked["stop"],
            "rc": picked["rc"],
            "tries": picked["tries"],
            "repaired": picked["repaired"],
            "accepted": picked["accepted"],
        })
    return rows


def repair_records():
    """Kernel repair pairs for the built-in seeds. Only fixed pairs are targets."""
    out_path = os.path.join(OUT, "repair_pairs.jsonl")
    r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "repair_pairs.py"),
                        "--out", out_path], cwd=ROOT)
    if r.returncode != 0:
        print("repair-pairs exited", r.returncode, file=sys.stderr)
        return []
    rows = []
    with open(out_path) as f:
        for line in f:
            pair = json.loads(line)
            if not pair.get("fixed"):
                continue
            rows.append({
                "kind": "repair",
                "prompt": pair.get("repair_prompt") or "",
                "program": pair.get("program") or "",
                "fault": pair.get("fault"),
                "repair": pair.get("repair") or "",
                "source": "repair",
                "seed": pair.get("seed"),
                "mutation": pair.get("mutation"),
            })
    return rows


def corpus_parts(records):
    parts = []
    for rec in records:
        for key in ("prompt", "program", "repair", "task"):
            if rec.get(key):
                parts.append(rec[key] if isinstance(rec[key], str) else json.dumps(rec[key]))
    return parts


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--no-qemu", action="store_true", help="assemble filter only, no sandbox")
    p.add_argument("--max-mutations", type=int, default=6,
                   help="mutations kept per seed before the oracle; key retargets are first")
    p.add_argument("--model-bin", help="packed model image for temperature samples")
    p.add_argument("--sample-prompts", type=int, default=4)
    p.add_argument("--sample-tokens", type=int, default=80)
    p.add_argument("--temp-milli", type=int, default=700)
    p.add_argument("--sample-k", type=int, default=1,
                   help="listings sampled per prompt; the first that assembles is kept")
    p.add_argument("--sample-repair", action="store_true",
                   help="one repair pass when every sample fails to assemble")
    p.add_argument("--no-motion", action="store_true",
                   help="keep a loop whose picture does not change")
    p.add_argument("--out", default=os.path.join(OUT, "sft.jsonl"))
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--run-timeout", type=int, default=0,
                   help="seconds for runframes; 0 uses 180. Still pictures stay at 20.")
    p.add_argument("--loop-copies", type=int, default=0,
                   help="repeat each closed-loop seed this many times; 0 keeps catalog copies")
    a = p.parse_args()
    os.makedirs(OUT, exist_ok=True)
    rng = random.Random(a.seed)

    programs = [load_seed(s) for s in catalog.SEEDS if trainable_seed(s)]
    mutants = []
    for prog in programs:
        mutants.extend(mutate(prog, rng, a.max_mutations))
    # Generated games are already a grid of speeds, colors, and keys.
    # Mutating them again would repeat the same listing under a new color.
    generated = bulk.programs()
    candidates = programs + mutants + generated

    kept = []
    asm_fail = 0
    label_dropped = 0
    for prog in candidates:
        issues = label_issues(prog["source"])
        if issues:
            label_dropped += 1
            print(f"label drop {prog['id']}: {issues[0]}", file=sys.stderr)
            continue
        ok, err = assemble(prog["source"])
        if not ok:
            asm_fail += 1
            print(f"assemble fail {prog['id']}: {err.splitlines()[-1] if err else ''}", file=sys.stderr)
            continue
        prog = dict(prog)
        prog["assemble_ok"] = True
        kept.append(prog)

    run_fail = 0
    if not a.no_qemu:
        from guest_vm import GuestVM
        vm = GuestVM(ISO)
        try:
            survived = []
            for prog in kept:
                ok, rep = oracle_qemu(vm, prog, a.run_timeout, check_motion=not a.no_motion)
                if ok:
                    survived.append(prog)
                else:
                    run_fail += 1
                    print(f"oracle fail {prog['id']}: {rep['exit']} vsyncs={rep['vsyncs']} {rep['asm']}",
                          file=sys.stderr)
            kept = survived
        finally:
            vm.close()

    records = []
    for prog in kept:
        # Copies apply to the hand-written seed only. Mutations stay once.
        copies = record_copies(prog, a.loop_copies)
        split = record_split(prog)
        for _ in range(copies):
            for prompt in prog["prompts"]:
                shown = harder_prompt(prompt, prog) if split == "val" else prompt
                records.append({
                    "kind": "program",
                    "prompt": shown,
                    "program": prog["source"],
                    "source": prog["origin"],
                    "id": prog["id"],
                    "task_kind": prog["kind"],
                    "spec": prog.get("spec") or {},
                    "split": split,
                })

    sample_kept = sample_drop = cap_hits = 0
    sample_stops = []
    sample_note = "no model bin; sample stage skipped"
    if a.model_bin:
        sample_note = "ran"
        prompts = sample_prompts(programs, rng, a.sample_prompts)
        sample_motion = None
        if not a.no_qemu and not a.no_motion:
            from guest_vm import GuestVM
            import motion
            motion_vm = GuestVM(ISO)

            def sample_motion(listing, vm=motion_vm):
                got = motion.picture_moves(vm, listing, min_pixels=1)
                if got["state"] in ("unknown", "asm"):
                    return None
                return got["state"] == "move"
        else:
            motion_vm = None
        try:
            rows = sample_model(
                a.model_bin, prompts, a.sample_tokens, a.temp_milli,
                k=a.sample_k, repair=a.sample_repair, motion=sample_motion)
        finally:
            if motion_vm is not None:
                motion_vm.close()
        sample_stops = [row["stop"] for row in rows]
        cap_hits = sum(1 for stop in sample_stops if stop == "cap")
        from guest_vm import GuestVM
        vm = GuestVM(ISO) if not a.no_qemu else None
        try:
            for row in rows:
                listing = row["listing"]
                if not listing:
                    sample_drop += 1
                    continue
                issues = label_issues(listing)
                if issues:
                    label_dropped += 1
                    sample_drop += 1
                    continue
                ok, err = assemble(listing)
                if not ok:
                    sample_drop += 1
                    continue
                if vm:
                    parent = program_for_prompt(programs, row["prompt"]) or {}
                    ok, _rep = oracle_qemu(vm, {
                        "source": listing,
                        "kind": parent.get("kind") or "loop",
                        "spec": parent.get("spec") or {},
                    }, a.run_timeout, check_motion=not a.no_motion)
                    if not ok:
                        sample_drop += 1
                        continue
                sample_kept += 1
                records.append({
                    "kind": "program",
                    "prompt": row["prompt"],
                    "program": listing,
                    "source": "sample",
                    "id": "sample",
                    "task_kind": "sample",
                    "stop": row["stop"],
                })
        finally:
            if vm:
                vm.close()

    repairs = []
    repairs_fixed = 0
    hygiene = []
    for spec in catalog.SEEDS:
        if spec["id"] not in ("tap", "swing"):
            continue
        with open(os.path.join(ROOT, spec["path"])) as f:
            hygiene.extend(repair_pairs.hygiene_rows(spec["id"], f.read()))
    hygiene.extend(repair_pairs.game_error_rows())
    hygiene.extend(repair_pairs.dialect_error_rows())
    if not a.no_qemu:
        raw_repairs = repair_records()
        repairs_fixed = len(raw_repairs)
        repairs = unique_repairs(raw_repairs + hygiene)
    else:
        repairs = unique_repairs(hygiene)
    for rec in repairs:
        copies = max(1, int(rec.get("copies") or 1))
        body = {key: value for key, value in rec.items() if key != "copies"}
        records.extend(body for _ in range(copies))

    report = dialect.leak_report(holdout.leak_texts(), corpus_parts(records))
    with open(a.out, "w") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")
    summary = {
        "seeds": len(programs),
        "generated": len(generated),
        "mutations": len(mutants),
        "assemble_fail": asm_fail,
        "label_dropped": label_dropped,
        "oracle_fail": run_fail,
        "program_rows": sum(1 for r in records if r["kind"] == "program" and r["source"] != "sample"),
        "train_rows": sum(1 for r in records if r.get("split") != "val"),
        "val_rows": sum(1 for r in records if r.get("split") == "val"),
        "programs": len({r["id"] for r in records if r["kind"] == "program" and r["source"] != "sample"}),
        "sample_note": sample_note,
        "sample_kept": sample_kept,
        "sample_dropped": sample_drop,
        "sample_stops": sample_stops,
        "cap_hits": cap_hits,
        "repairs_fixed": repairs_fixed,
        "repairs_kept": len(repairs),
        "records": len(records),
        "leak": report,
        "out": a.out,
        "qemu": not a.no_qemu,
    }
    path = os.path.join(os.path.dirname(os.path.abspath(a.out)) or OUT, "flywheel_report.json")
    with open(path, "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps({k: summary[k] for k in summary if k != "leak"}, indent=2))
    leak = report
    print(f"leak n={leak['n']} holdouts={leak['holdouts']} max_overlap={leak['max_overlap']} "
          f"substring_hits={leak['substring_hits']} semantic={leak['semantic']} clean={leak['clean']}")
    print(f"cap_hits {cap_hits}")
    if leak["examples"]:
        print("overlap examples:", "; ".join(leak["examples"]))
    if not leak["clean"]:
        return 1
    return 0


if __name__ == "__main__":
    # extract_listing lives in dialect; import it there.
    sys.exit(main())
