#!/usr/bin/env python3
"""GRPO on the flywheel prompts, scored by the QEMU oracle.

A cap scores 0, and so does a stopped halt. A stopped listing that draws
or jumps but does not assemble scores `0.5 * name coverage`: the fraction
of referenced names that are defined as a label or an `equ`. Assemble pays
only after a `call fillrect` or `call putpixel`, and that score is at least
1, so it beats any incomplete listing. A drawing program then scores 1 plus
smoke progress, 2 plus progress when it also jumps back to `frame`, and 4
when `smoke_ok` is true. `--min-assemble` samples the loop prompts before
any update and stops when too few assemble. It also stops when every
assembled sample is a training listing. The frozen reference is moved
off the device before the policy step.

A batch whose every reward is 0 is written out, counted, and skipped.
The run stops after the last step without saving weights when nothing
was updated. A flat step is redrawn up to `--resample` times and then
counted. `--ckpt-every` writes a rolling checkpoint so a stopped run
resumes with `--resume`.

`--rect-steps` samples rectangles at `--rect-tokens` and scores their
pixels without requiring a back-edge. Later steps sample the short loops
at `--game-tokens`. Pong, rally, and volley are not prompts.

The policy starts from the SFT checkpoint. A frozen copy of that same
checkpoint is the KL reference. No second model size is trained.
"""

import argparse
import json
import os
import random
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "training"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import catalog  # noqa: E402
import motion  # noqa: E402
import dialect  # noqa: E402
import flywheel  # noqa: E402

ASSISTANT_OPEN = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
JUMP = re.compile(
    r"^[ \t]*(jmp|je|jne|jz|jnz|jl|jle|jg|jge|ja|jae|jb|jbe)\s+frame\s*$",
    re.I | re.M,
)
FRAME = re.compile(r"^[ \t]*frame:", re.M)
DRAW = re.compile(r"^[ \t]*call[ \t]+(fillrect|putpixel)\b", re.I | re.M)
DROPPED = {"pong", "rally", "volley"}
UPWEIGHT = {"tap", "swing", "bounce", "walker", "hopper", "slide", "drop"}


def program_base(ident):
    return (ident or "").split(".", 1)[0]


def seed_by_id(ident):
    base = program_base(ident)
    for spec in catalog.SEEDS:
        if spec["id"] == base:
            return spec
    return None


def duplicate_label_fraction(src):
    """Extra label occurrences over the label count. No labels scores 0."""
    names = flywheel.LABEL_LINE.findall(src or "")
    if not names:
        return 0.0
    seen = set()
    extra = 0
    for name in names:
        key = name.lower()
        if key in seen:
            extra += 1
        else:
            seen.add(key)
    return extra / len(names)


def has_back_edge(src):
    """True when `jmp frame` (or a conditional) targets an earlier `frame:`."""
    if not src:
        return False
    defined = None
    for i, line in enumerate(src.splitlines()):
        if FRAME.match(line):
            defined = i
            break
    if defined is None:
        return False
    for i, line in enumerate(src.splitlines()):
        if i > defined and JUMP.match(line):
            return True
    return False


def draws(src):
    """True when the listing calls fillrect or putpixel."""
    return bool(DRAW.search(src or ""))


def clip01(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return 0.0
    if value < 0.0:
        return 0.0
    if value > 1.0:
        return 1.0
    return value


# Names that are not labels. A `call fillrect` does not define `fillrect`.
_NOT_A_NAME = {
    "rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi",
    "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15",
    "eax", "ecx", "edx", "ebx", "esp", "ebp", "esi", "edi",
    "r8d", "r9d", "r10d", "r11d", "r12d", "r13d", "r14d", "r15d",
    "al", "cl", "dl", "bl", "spl", "bpl", "sil", "dil",
    "r8b", "r9b", "r10b", "r11b", "r12b", "r13b", "r14b", "r15b",
    "ax", "bx", "cx", "dx", "si", "di", "sp", "bp", "ah", "bh", "ch", "dh",
    "r8w", "r9w", "r10w", "r11w", "r12w", "r13w", "r14w", "r15w", "rip",
    "byte", "word", "dword", "qword", "ptr",
    "equ", "db", "dw", "dd", "dq", "resb", "resq",
    "putpixel", "fillrect", "getkey", "vsync", "ticks", "rand",
    "fb_width", "fb_height", "halt_guest", "map_w", "map_h", "map_cell",
    "spawn_x", "spawn_y", "spawn_ang", "door_open", "sprite_n",
    "sprite_x", "sprite_y", "sprite_rgb",
}
_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_LABEL = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)\s*:")


_CHAR = re.compile(r"'([^']*)'")
_QUOTED = re.compile(r"'[^']*'|\"[^\"]*\"")


def _without_quotes(code):
    """Drop character constants and strings before a name scan.

    `'a'` is one byte, not a label named `a`.
    """
    return _QUOTED.sub(" ", code or "")


def char_validity(listing):
    """Share of character constants that are one byte. None scores 1.

    `'a'` is valid. `'up'`, an empty pair, and a double quote are not.
    The assembler rejects those as a bad character constant.
    """
    flags = []
    for raw in (listing or "").splitlines():
        code = raw.split(";", 1)[0]
        if '"' in code:
            flags.append(False)
        for match in _CHAR.finditer(code):
            flags.append(len(match.group(1)) == 1)
    if not flags:
        return 1.0
    return sum(1 for ok in flags if ok) / len(flags)


def form_score(listing):
    """Label coverage and character constants, each half of the pre-assemble score."""
    return 0.5 * name_coverage(listing) + 0.5 * char_validity(listing)


def name_coverage(listing):
    """Share of referenced names that a label or an equ defines.

    A listing with no references scores 1. `mov rax, [wide]` with no
    `wide:` scores below 1, and so does `mov r8, FIELD` with no `FIELD equ`.
    """
    defined = set()
    used = []
    for raw in (listing or "").splitlines():
        code = raw.split(";", 1)[0].strip()
        if not code:
            continue
        while True:
            label = _LABEL.match(code)
            if not label:
                break
            defined.add(label.group(1).lower())
            code = code[label.end():].strip()
        if not code:
            continue
        parts = _NAME.findall(_without_quotes(code))
        if not parts:
            continue
        if len(parts) > 1 and parts[1].lower() == "equ":
            defined.add(parts[0].lower())
            continue
        for name in parts[1:]:
            key = name.lower()
            if key not in _NOT_A_NAME:
                used.append(key)
    if not used:
        return 1.0
    return sum(1 for name in used if name in defined) / len(used)


def _defined_names(listing):
    defined = set()
    for raw in (listing or "").splitlines():
        code = raw.split(";", 1)[0].strip()
        if not code:
            continue
        while True:
            label = _LABEL.match(code)
            if not label:
                break
            defined.add(label.group(1).lower())
            code = code[label.end():].strip()
        parts = _NAME.findall(code)
        if len(parts) > 1 and parts[1].lower() == "equ":
            defined.add(parts[0].lower())
    return defined


def first_fault(listing):
    """The first bad character constant or undefined name, or None.

    Definitions are collected first, so a jump to a later label is fine.
    The line number is 1-based, matching the assembler.
    """
    defined = _defined_names(listing)
    for i, raw in enumerate((listing or "").splitlines(), 1):
        code = raw.split(";", 1)[0]
        if '"' in code and not re.search(r"(^|\s)db\s", code, re.I):
            return i, code.strip(), "bad character constant"
        for match in _CHAR.finditer(code):
            if len(match.group(1)) != 1:
                return i, code.strip(), "bad character constant"
        body = code.strip()
        while True:
            label = _LABEL.match(body)
            if not label:
                break
            body = body[label.end():].strip()
        parts = _NAME.findall(_without_quotes(body))
        if len(parts) > 1 and parts[1].lower() == "equ":
            continue
        for name in parts[1:]:
            key = name.lower()
            if key not in _NOT_A_NAME and key not in defined:
                return i, code.strip(), f"unknown label '{name}'"
    return None


def shaped_reward(stop, assemble_ok, back_edge, smoke, listing="", progress=0.0,
                  motion=None, motion_gain=0.0, copied=False):
    """Assemble pays only after a draw. An incomplete stop scores at most 0.5.

    `smoke` is True, False, or None when the prompt has no judge. None does
    not add the smoke point. `progress` is 0..1 from that judge.
    `motion` is True when a later frame differs, False when a loop was
    measured and the picture stayed still, and None when it was not measured.
    A still loop scores below a moving one, and both stay below smoke.
    """
    jumped = has_back_edge(listing) if listing else bool(back_edge)
    painted = draws(listing)
    gained = clip01(progress)
    # A cap scores 0, including one that draws. A stopped halt scores 0 too.
    if stop not in ("im_end", "eot"):
        return 0.0
    if not painted and not jumped:
        return 0.0
    if not assemble_ok:
        return 0.5 * form_score(listing)
    if not painted:
        return 0.5
    if smoke is True:
        reward = 4.0
    elif jumped and motion is True:
        reward = 2.5 + 0.5 * clip01(motion_gain)
    elif jumped and motion is False:
        reward = 1.25
    elif jumped:
        reward = 2.0 + gained
    else:
        reward = 1.0 + gained
    # A verbatim training listing on a held-back prompt is a copy. Cap it
    # under a listing written for this prompt, so a group of copies cannot sit at 4.
    if copied and reward > 1.0:
        return 1.0
    return reward


# A moved block of a few hundred pixels. A full-screen clear is far above this.
MOTION_PIXELS = motion.MOTION_PIXELS


def pixel_delta(shot0, shot1):
    """Pixels that differ between two screendumps. None if the sizes disagree."""
    return motion.pixel_delta(shot0, shot1)


def measure_motion(vm, listing):
    """Whether the picture changes while the guest is still in the frame loop.

    A program that halts before a second frame is not motion: the shell
    redraws the top of the screen after exit. Returns (moved, gain).
    `moved` is None when the dumps could not be compared.
    """
    got = motion.picture_moves(vm, listing, min_pixels=MOTION_PIXELS)
    if got["state"] in ("unknown", "asm"):
        return None, 0.0
    gain = clip01(got["pixels"] / 4000.0)
    return got["state"] == "move", gain


def assemble_rate(flags):
    """Fraction of samples that assembled. An empty draw is 0."""
    if not flags:
        return 0.0
    return sum(1 for flag in flags if flag) / len(flags)


def norm_listing(src):
    """Listing identity, ignoring trailing space and a final newline."""
    return "\n".join(line.rstrip() for line in (src or "").strip().splitlines())


def corpus_listings(rows):
    """Training programs. Repairs, samples, and held-back rows are not copies.

    A held-back program is the GRPO prompt's own answer. Matching it is not
    the memorized-listing failure.
    """
    found = set()
    for row in rows or []:
        if row.get("kind") != "program" or row.get("source") == "sample":
            continue
        if row.get("split") == "val":
            continue
        text = norm_listing(row.get("program") or "")
        if text:
            found.add(text)
    return found


def all_training_copies(listings, known):
    """True when every listing is one of `known`. An empty draw is false."""
    norms = [norm_listing(item) for item in listings]
    norms = [item for item in norms if item]
    if not norms:
        return False
    return all(item in known for item in norms)


def batch_is_zero(rewards):
    return bool(rewards) and all(r == 0 for r in rewards)


def step_is_flat(rewards, group):
    if not rewards:
        return True
    return all(abs(a) < 1e-8 for a in group_advantages(rewards, group))


def group_advantages(rewards, group):
    """Standardize inside each prompt's samples. A flat group stays at 0."""
    out = []
    size = max(1, group)
    for i in range(0, len(rewards), size):
        chunk = rewards[i:i + size]
        mean = sum(chunk) / len(chunk)
        var = sum((r - mean) ** 2 for r in chunk) / len(chunk)
        sd = var ** 0.5
        for r in chunk:
            out.append(0.0 if sd < 1e-8 else (r - mean) / sd)
    return out


def collect_step(draw, group, resamples):
    """Redraw a flat step up to `resamples` extra times, then count it.

    Returns samples, rewards, rows, attempts, zero_batch. `zero_batch` is
    true when every redraw scored 0.
    """
    last = ([], [], [], 0)
    for attempt in range(resamples + 1):
        samples, rewards, rows = draw()
        last = (samples, rewards, rows, attempt + 1)
        if not step_is_flat(rewards, group):
            return (*last, False)
        if batch_is_zero(rewards) and attempt == resamples:
            return (*last, True)
    return (*last, False)


def smoke_spec(spec):
    spec = spec or {}
    if spec.get("ball") and spec.get("paddle") and spec.get("score") and spec.get("up"):
        return spec
    if spec.get("bird") and spec.get("key"):
        return spec
    if spec.get("color") and spec.get("w") and spec.get("h") and "x" in spec and "y" in spec:
        return spec
    return None


def phase_budget(step, rect_steps, rect_tokens, loop_tokens):
    """Steps 1..rect_steps are rectangles. The rest are short loops."""
    if rect_steps > 0 and step < rect_steps:
        return "rect", rect_tokens
    return "loop", loop_tokens


def prompt_weight(row):
    spec = seed_by_id(row.get("id"))
    if spec is None:
        return 1
    return int(spec.get("weight") or 1)


def row_phase(row):
    if row.get("kind") != "program" or row.get("source") == "sample":
        return None
    if row.get("source") == "bulk":
        kind = row.get("task_kind") or ""
        if kind == "rect":
            return "rect"
        if kind in ("loop", "halt"):
            return "loop"
        return None
    spec = seed_by_id(row.get("id"))
    if spec is None or spec.get("loss") is False or spec.get("long"):
        return None
    if program_base(row.get("id")) in DROPPED:
        return None
    if spec.get("kind") == "rect":
        return "rect"
    if program_base(row.get("id")) in UPWEIGHT:
        return "loop"
    if spec.get("curriculum") and spec.get("kind") in ("loop", "halt"):
        return "loop"
    return None


def weighted_sample(pairs, n, rng):
    """Sample up to n prompts without replacement, proportional to weight."""
    pool = [(prompt, weight) for prompt, weight in pairs if weight > 0]
    picked = []
    while pool and len(picked) < n:
        total = sum(weight for _, weight in pool)
        mark = rng.random() * total
        acc = 0.0
        for i, (prompt, weight) in enumerate(pool):
            acc += weight
            if acc >= mark:
                picked.append(prompt)
                pool.pop(i)
                break
        else:
            prompt, _weight = pool[-1]
            picked.append(prompt)
            pool.pop()
    return picked


def prompts_for_phase(rows, phase, n, rng):
    """One row per prompt. Copies do not multiply the weight.

    When the phase has held-back rows, those are the only prompts. The
    supervised fit never saw them, so a group is not eight copies of one
    memorized listing.
    """
    pool = {}
    phase_rows = [row for row in rows if row_phase(row) == phase]
    use_val = any(row.get("split") == "val" for row in phase_rows)
    for row in phase_rows:
        if use_val and row.get("split") != "val":
            continue
        prompt = row.get("prompt")
        if not prompt or prompt in pool:
            continue
        pool[prompt] = (row, prompt_weight(row))
    picked = weighted_sample([(prompt, weight) for prompt, (_row, weight) in pool.items()], n, rng)
    return [pool[prompt][0] for prompt in picked]


def choose_prompts(rows, n, rng, parents=None):
    """Prompts the smoke judge understands come first."""
    parents = parents or []
    first, rest, seen = [], [], set()
    for row in rows:
        if row.get("kind") != "program" or row.get("source") == "sample":
            continue
        prompt = row.get("prompt")
        if not prompt or prompt in seen:
            continue
        seen.add(prompt)
        parent = flywheel.program_for_prompt(parents, prompt) or {}
        (first if smoke_spec(parent.get("spec")) else rest).append(prompt)
    rng.shuffle(first)
    rng.shuffle(rest)
    return (first + rest)[:n]


def smoke_ready(assemble_ok, listing, spec):
    """Pixels are scored for a drawing that assembled. A bare halt is not."""
    return bool(assemble_ok and draws(listing) and spec)


def score_listing(listing, stop, parent, vm, known=None):
    assemble_ok = False
    if listing:
        assemble_ok, _err = flywheel.assemble(listing)
    back = has_back_edge(listing) if assemble_ok else False
    smoke = None
    progress = 0.0
    motion = None
    motion_gain = 0.0
    kind = (parent or {}).get("kind") or ""
    # Rectangles are a still picture. Motion is for a frame loop.
    if assemble_ok and back and draws(listing) and vm is not None and kind != "rect":
        motion, motion_gain = measure_motion(vm, listing)
    spec = smoke_spec((parent or {}).get("spec"))
    copied = bool(known) and norm_listing(listing) in known
    # A frame that did not change cannot pass the rally or hopper judge.
    # Skip that longer run. A small change still goes to the judge.
    unchanged = motion is False and motion_gain == 0.0
    if smoke_ready(assemble_ok, listing, spec) and vm is not None and not unchanged:
        prog = {
            "source": listing,
            "kind": kind or "loop",
            "spec": spec,
        }
        live = flywheel.smoke_report(vm, prog)
        if live is not None:
            smoke = bool(live.get("smoke_ok"))
            progress = live.get("progress") or 0.0
    reward = shaped_reward(
        stop, assemble_ok, back, smoke, listing or "", progress, motion, motion_gain, copied)
    return {
        "assemble_ok": assemble_ok,
        "back_edge": back,
        "smoke_ok": smoke,
        "progress": progress,
        "motion": motion,
        "copied": copied,
        "reward": reward,
    }


def dump_samples(path, rows, append=False):
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    with open(path, "a" if append else "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def _prompt_ids(tok, prompt):
    pre = "<|im_start|>user\n" + dialect.user_text(prompt) + ASSISTANT_OPEN
    return tok(pre, add_special_tokens=False)["input_ids"]


def _generate(model, tok, prompt_ids, max_new, temperature, dev):
    import torch
    eos = tok.convert_tokens_to_ids("<|im_end|>")
    model.eval()
    if getattr(model, "is_gradient_checkpointing", False):
        model.gradient_checkpointing_disable()
    was = model.config.use_cache
    model.config.use_cache = True
    x = torch.tensor([prompt_ids], device=dev)
    with torch.no_grad():
        y = model.generate(
            x,
            max_new_tokens=max_new,
            do_sample=temperature > 0,
            temperature=temperature if temperature > 0 else 1.0,
            eos_token_id=eos,
            pad_token_id=eos,
        )
    gen = y[0].tolist()[len(prompt_ids):]
    hit_eos = bool(gen) and gen[-1] == eos
    if hit_eos:
        stop = "im_end"
    elif len(gen) >= max_new:
        stop = "cap"
    else:
        stop = "im_end"
    shown = gen[:-1] if hit_eos else gen
    text = tok.decode(shown, skip_special_tokens=False)
    model.config.use_cache = was
    return gen, stop, text


def _token_logprobs(model, ids, prompt_len, dev):
    import torch
    x = torch.tensor([ids], device=dev)
    logits = model(input_ids=x).logits[0, prompt_len - 1:-1]
    target = torch.tensor(ids[prompt_len:], device=dev)
    logp = torch.log_softmax(logits.float(), dim=-1)
    return logp.gather(1, target.unsqueeze(1)).squeeze(1)


def _parent_for(row, parents):
    parent = flywheel.program_for_prompt(parents, row.get("prompt")) or {}
    spec = row.get("spec") if isinstance(row.get("spec"), dict) else None
    kind = row.get("task_kind") or parent.get("kind")
    if spec is None and not parent:
        return {}
    merged = dict(parent)
    if spec is not None:
        merged["spec"] = spec
    if kind:
        merged["kind"] = kind
    return merged


def _update(policy, ref, samples, advantages, dev, lr, kl_coef, step):
    """One optimizer step. The reference is not on the device during it.

    A 1.7B supervised run at context 4096 already fills the card. The
    reference log-probabilities are taken first, then that copy is moved
    off the device before Adam and the backward pass allocate.
    """
    import torch
    staged = []
    with torch.no_grad():
        for sample, adv in zip(samples, advantages):
            if abs(adv) < 1e-8 or not sample["gen_ids"]:
                continue
            ids = sample["prompt_ids"] + sample["gen_ids"]
            prompt_len = len(sample["prompt_ids"])
            if prompt_len < 1 or prompt_len >= len(ids):
                continue
            base = _token_logprobs(ref, ids, prompt_len, dev).detach().to("cpu")
            staged.append((ids, prompt_len, adv, base))
    moved = False
    if staged and dev == "cuda" and next(ref.parameters()).device.type == "cuda":
        ref.to("cpu")
        torch.cuda.empty_cache()
        moved = True
    try:
        params = [p for p in policy.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
        policy.gradient_checkpointing_enable()
        policy.config.use_cache = False
        policy.train()
        opt.zero_grad()
        saw = False
        for ids, prompt_len, adv, base in staged:
            pol = _token_logprobs(policy, ids, prompt_len, dev)
            base = base.to(dev)
            mean_pol = pol.mean()
            kl = (pol - base).mean()
            loss = -float(adv) * mean_pol + kl_coef * kl
            loss.backward()
            saw = True
        if not saw:
            print("grpo advantages are flat; no update", flush=True)
            return False
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        opt.step()
        print(f"grpo optimizer step {step + 1}", flush=True)
        return True
    finally:
        if moved:
            ref.to(dev)


def read_resume(path):
    """Next step and optimizer updates stored beside a rolling checkpoint."""
    if not path:
        return 0, 0
    meta = os.path.join(path, "grpo_step.json")
    if not os.path.exists(meta):
        return 0, 0
    with open(meta) as f:
        body = json.load(f)
    return int(body.get("step") or 0), int(body.get("updates") or 0)


def resume_step(path):
    """The next step stored beside a rolling checkpoint. Missing means 0."""
    return read_resume(path)[0]


def _checkpoint(policy, tok, path, step, updates):
    os.makedirs(path, exist_ok=True)
    policy.save_pretrained(path, safe_serialization=True)
    tok.save_pretrained(path)
    with open(os.path.join(path, "grpo_step.json"), "w") as f:
        json.dump({"step": step + 1, "updates": updates}, f)
    print(f"grpo checkpoint step {step + 1} in {path}", flush=True)


def _load_rows(path):
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _parents():
    return [flywheel.load_seed(spec) for spec in catalog.SEEDS]


def run(a):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available():
        raise SystemExit("GRPO wants CUDA. The reward is the QEMU oracle on the same machine.")
    rows = _load_rows(a.data)
    rng = random.Random(a.seed)
    parents = _parents()
    start, updates = read_resume(a.resume) if a.resume else (0, 0)
    if a.resume and not os.path.isdir(a.resume):
        raise SystemExit(f"missing resume checkpoint {a.resume}")
    if start >= a.steps:
        raise SystemExit(f"checkpoint {a.resume} is already at step {start}")
    weights = a.resume or a.base
    tok = AutoTokenizer.from_pretrained(weights)
    policy = AutoModelForCausalLM.from_pretrained(weights, dtype=torch.float32)
    ref = AutoModelForCausalLM.from_pretrained(a.ref or a.base, dtype=torch.bfloat16)
    dev = "cuda"
    policy.to(dev)
    ref.to(dev)
    ref.eval()
    for p in ref.parameters():
        p.requires_grad_(False)
    policy.config.use_cache = False
    known = corpus_listings(rows)
    vm_holder = [None]
    if not a.no_qemu:
        from guest_vm import GuestVM
        vm_holder[0] = GuestVM(flywheel.ISO)

    def score(listing, stop, parent):
        try:
            return score_listing(listing, stop, parent, vm_holder[0], known)
        except (TimeoutError, EOFError, OSError) as exc:
            print(f"guest failed ({exc}); opening another", flush=True)
            try:
                if vm_holder[0] is not None:
                    vm_holder[0].close()
            except Exception:
                pass
            vm_holder[0] = None
            if not a.no_qemu:
                from guest_vm import GuestVM
                vm_holder[0] = GuestVM(flywheel.ISO)
            return score_listing(listing, stop, parent, None, known)

    if start:
        print(f"grpo resume at step {start + 1}/{a.steps} updates {updates}", flush=True)
    gate_ran = False
    try:
        if a.min_assemble > 0 and start == 0:
            picked = prompts_for_phase(rows, "loop", a.prompts, rng)
            jobs = [(row["prompt"], _parent_for(row, parents)) for row in picked]
            if not jobs:
                raise SystemExit(f"no loop prompts in {a.data}")
            flags = []
            flat = []
            print(f"grpo assemble gate on {len(jobs)} prompts x {a.group} "
                  f"at {a.game_tokens} tokens", flush=True)
            for prompt, parent in jobs:
                prompt_ids = _prompt_ids(tok, prompt)
                for _ in range(a.group):
                    _gen, stop, text = _generate(
                        policy, tok, prompt_ids, a.game_tokens, a.temperature, dev)
                    listing = dialect.extract_listing(text) or ""
                    scored = score(listing, stop, parent)
                    flags.append(scored["assemble_ok"])
                    flat.append({
                        "prompt": prompt,
                        "stop": stop,
                        "listing": listing,
                        "reward": scored["reward"],
                        "assemble_ok": scored["assemble_ok"],
                        "back_edge": scored["back_edge"],
                        "smoke_ok": scored["smoke_ok"],
                        "progress": scored["progress"],
                        "motion": scored["motion"],
                        "step": -1,
                        "phase": "gate",
                        "tokens": a.game_tokens,
                    })
                    print(f"gate assemble {scored['assemble_ok']} stop {stop} "
                          f"reward {scored['reward']} motion {scored['motion']}", flush=True)
            rate = assemble_rate(flags)
            dump_samples(a.dump, flat, append=False)
            gate_ran = True
            assembled = [row["listing"] for row in flat if row["assemble_ok"]]
            distinct = len({norm_listing(item) for item in assembled})
            print(f"grpo assemble gate {rate:.2f} want {a.min_assemble} "
                  f"distinct {distinct}", flush=True)
            if rate + 1e-9 < a.min_assemble:
                print("grpo assemble gate failed; no update", flush=True)
                return 3
            if all_training_copies(assembled, corpus_listings(rows)):
                print("grpo assemble gate memorized; no update", flush=True)
                return 3
        for step in range(start, a.steps):
            if a.rect_steps > 0:
                phase, budget = phase_budget(step, a.rect_steps, a.rect_tokens, a.game_tokens)
                picked = prompts_for_phase(rows, phase, a.prompts, rng)
                jobs = [(row["prompt"], _parent_for(row, parents)) for row in picked]
            else:
                phase, budget = "any", a.game_tokens
                prompts = choose_prompts(rows, a.prompts, rng, parents)
                jobs = [(prompt, flywheel.program_for_prompt(parents, prompt) or {})
                        for prompt in prompts]
            if not jobs:
                raise SystemExit(f"no {phase} prompts in {a.data}")
            print(f"grpo step {step + 1}/{a.steps} phase {phase} tokens {budget} "
                  f"prompts {len(jobs)}", flush=True)

            def draw(jobs=jobs, budget=budget, step=step, phase=phase):
                samples, rewards, flat = [], [], []
                for prompt, parent in jobs:
                    prompt_ids = _prompt_ids(tok, prompt)
                    for _ in range(a.group):
                        gen_ids, stop, text = _generate(
                            policy, tok, prompt_ids, budget, a.temperature, dev)
                        listing = dialect.extract_listing(text) or ""
                        scored = score(listing, stop, parent)
                        rewards.append(scored["reward"])
                        flat.append({
                            "prompt": prompt,
                            "stop": stop,
                            "listing": listing,
                            "reward": scored["reward"],
                            "assemble_ok": scored["assemble_ok"],
                            "back_edge": scored["back_edge"],
                            "smoke_ok": scored["smoke_ok"],
                            "progress": scored["progress"],
                            "motion": scored["motion"],
                            "step": step,
                            "phase": phase,
                            "tokens": budget,
                        })
                        samples.append({
                            "prompt_ids": prompt_ids,
                            "gen_ids": gen_ids,
                        })
                        print(f"sample reward {scored['reward']} stop {stop} "
                              f"assemble {scored['assemble_ok']} back {scored['back_edge']} "
                              f"smoke {scored['smoke_ok']} motion {scored['motion']}", flush=True)
                return samples, rewards, flat

            samples, rewards, flat, attempts, zero = collect_step(draw, a.group, a.resample)
            print(f"grpo step {step + 1} attempts {attempts}", flush=True)
            dump_samples(a.dump, flat, append=step > 0 or gate_ran)
            if zero:
                print(f"grpo step {step + 1} scored 0 after {attempts} draws; counting it",
                      flush=True)
            elif step_is_flat(rewards, a.group):
                print(f"grpo step {step + 1} flat after {attempts} draws; counting it",
                      flush=True)
            else:
                advantages = group_advantages(rewards, a.group)
                if _update(policy, ref, samples, advantages, dev, a.lr, a.kl, step):
                    updates += 1
            if a.ckpt and a.ckpt_every and (step + 1) % a.ckpt_every == 0:
                _checkpoint(policy, tok, a.ckpt, step, updates)
    finally:
        if vm_holder[0] is not None:
            vm_holder[0].close()
    print(f"grpo updates {updates} of {a.steps}", flush=True)
    if updates == 0:
        print("grpo made no updates; weights not saved", flush=True)
        return 2
    os.makedirs(a.out, exist_ok=True)
    policy = policy.to(dtype=torch.bfloat16)
    policy.save_pretrained(a.out, safe_serialization=True)
    tok.save_pretrained(a.out)
    print(f"weights in {a.out}")
    return 0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", required=True, help="SFT checkpoint to continue from")
    p.add_argument("--ref", help="frozen KL checkpoint; default is --base")
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--dump", default=os.path.join(ROOT, "training", "out", "grpo-samples.jsonl"))
    p.add_argument("--prompts", type=int, default=4)
    p.add_argument("--group", type=int, default=4)
    p.add_argument("--steps", type=int, default=1)
    p.add_argument("--game-tokens", type=int, default=3072,
                   help="token cap for loop steps, and for every step when --rect-steps is 0")
    p.add_argument("--rect-steps", type=int, default=0,
                   help="first N steps sample rectangles at --rect-tokens; 0 keeps one prompt mix")
    p.add_argument("--rect-tokens", type=int, default=128)
    p.add_argument("--resample", type=int, default=3,
                   help="extra draws of a flat step before it is counted")
    p.add_argument("--min-assemble", type=float, default=0.0,
                   help="before any update, loop samples must assemble at least this fraction; 0 skips the gate")
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--lr", type=float, default=1e-6)
    p.add_argument("--kl", type=float, default=0.02)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--ckpt", default="", help="rolling checkpoint directory")
    p.add_argument("--ckpt-every", type=int, default=0,
                   help="write --ckpt every N completed steps; 0 leaves checkpointing off")
    p.add_argument("--resume", default="",
                   help="policy weights to resume; KL reference stays --ref. Step comes from grpo_step.json")
    p.add_argument("--no-qemu", action="store_true",
                   help="score assemble and the back-edge only")
    a = p.parse_args()
    return run(a)


if __name__ == "__main__":
    sys.exit(main())
