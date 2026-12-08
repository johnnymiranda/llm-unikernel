#!/usr/bin/env python3
"""Score held-out prompts. The judge boots the ISO; the model may run on the host.

    python3 scripts/eval_holdout.py --self-test
    python3 scripts/eval_holdout.py --model-bin build/model.bin --out training/out/baseline.json

--self-test runs the hand-written guests through the same predicates and
checks that a correct repair passes patch_at_1 while the original faulting
line does not. It does not call a model.

Generation uses the kernel's own engine (tools/llm_host): greedy `generate`,
or `sample` when --temp-milli is set. `--candidates` draws up to that many
listings and keeps the first that assembles, defines every label it uses,
and uses one-byte character constants. `--repair-pass` asks for one
replacement line when none of those pass. `--motion` rejects a pong or
flappy candidate whose framebuffer does not change. The user turn is the
same prefix plus the task that training uses. Repair turns use the kernel's
own repair prompt, harvested from one sandbox failure, not the prefix.

Every run prints the holdout leak check against training/out/sft.jsonl when
that file exists, or against --corpus when a round wrote a different JSONL.
Game prompts are generated with --game-tokens (3072). A row records whether
generation ended on <|im_end|> or hit that cap. Each model task boots its own
guest. A serial write that the guest stops reading raises TimeoutError, and
that task is recorded and skipped. `--task-timeout` bounds the whole task.
"""

import argparse
import json
import os
import signal
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "training"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import catalog  # noqa: E402
import dialect  # noqa: E402
import holdout  # noqa: E402
import judge  # noqa: E402
from guest_vm import GuestVM  # noqa: E402

ISO = os.path.join(ROOT, "build", "llm-unikernel.iso")
HOST = os.path.join(ROOT, "build", "host", "llm_host")
SFT = os.path.join(ROOT, "training", "out", "sft.jsonl")


def generate(model_bin, user, n, temp_milli):
    if not os.path.exists(HOST):
        raise SystemExit(f"missing {HOST}; build it with make")
    mode = "sample" if temp_milli else "generate"
    cmd = [HOST, model_bin, mode, user, str(n)]
    if temp_milli:
        cmd.append(str(temp_milli))
    r = subprocess.run(cmd, capture_output=True, text=True)
    text, stop, rate = dialect.parse_generation(r.stdout)
    return text, stop, rate, r.returncode


def corpus_parts(path):
    parts = []
    with open(path) as f:
        for line in f:
            rec = json.loads(line)
            for key in ("prompt", "program", "repair"):
                if isinstance(rec.get(key), str):
                    parts.append(rec[key])
    return parts


def leak_block(corpus):
    parts = []
    if corpus and os.path.exists(corpus):
        parts = corpus_parts(corpus)
    elif os.path.exists(SFT):
        parts = corpus_parts(SFT)
    else:
        # The seeds on disk are the training programs even before the flywheel runs.
        for spec in catalog.SEEDS:
            with open(os.path.join(ROOT, spec["path"])) as f:
                parts.append(f.read())
            parts.extend(spec["prompts"])
    rep = dialect.leak_report(holdout.leak_texts(), parts)
    print(f"leak n={rep['n']} holdouts={rep['holdouts']} max_overlap={rep['max_overlap']} "
          f"id={rep['max_overlap_id']} substring_hits={rep['substring_hits']} "
          f"semantic={rep['semantic']} clean={rep['clean']}")
    if rep["examples"]:
        print("leak examples: " + " | ".join(rep["examples"]))
    return rep


def score_program(vm, task, listing):
    kind = task["kind"]
    row = {"id": task["id"], "kind": kind}
    builtin = task.get("builtin")
    if not listing and not builtin:
        row.update(assemble_ok=False, run_ok=False, smoke_ok=False, detail="no listing")
        return row
    if kind == "rect":
        rep = judge.judge_rect_live(vm, listing, task)
    elif kind == "pong":
        if builtin:
            loop = judge.parse_report(vm.run_builtin(builtin, 300, timeout=90))
            live = judge.judge_pong_live(vm, "", task, builtin=builtin)
        else:
            loop = judge.judge_loop(vm, listing, 300)
            live = judge.judge_pong_live(vm, listing, task)
        rep = dict(live)
        rep["run_ok"] = loop["run_ok"]
        rep["assemble_ok"] = loop["assemble_ok"] and live.get("assemble_ok", True)
        rep["exit"] = loop["exit"]
        rep["vsyncs"] = loop["vsyncs"]
        rep["detail"] = (live.get("detail") or "") + f" loop_exit={loop['exit']} vsyncs={loop['vsyncs']}"
    elif kind == "flappy":
        rep = judge.judge_flappy_live(vm, listing, task)
    else:
        rep = judge.judge_loop(vm, listing, 0)
        rep["smoke_ok"] = False
    asm = (rep.get("asm") or "").strip()
    detail = rep.get("detail") or ""
    if asm and asm not in detail:
        detail = f"{detail}: {asm}" if detail else asm
    row.update(assemble_ok=bool(rep.get("assemble_ok")), run_ok=bool(rep.get("run_ok")),
               smoke_ok=bool(rep.get("smoke_ok")), exit=rep.get("exit"),
               vsyncs=rep.get("vsyncs", 0), detail=detail,
               pixels=rep.get("pixels", 0), asm=asm)
    return row


def score_repair(vm, task, line):
    if not line:
        return {"id": task["id"], "kind": "repair", "patch_at_1": False, "detail": "no line"}
    rep = judge.judge_repair(vm, task["source"], task["line"], line)
    return {"id": task["id"], "kind": "repair", "patch_at_1": bool(rep["patch_at_1"]),
            "pairs": rep["pairs"], "detail": f"pairs={rep['pairs']} fixed={rep['fixed_flag']}"}


def harvest_repair_prompt(vm, task):
    rep = judge.judge_repair(vm, task["source"], task["line"], task["reference"])
    import re
    text = rep["text"].replace("\r", "")
    m = re.search(r"^repair-pair (\{.*\})\s*$", text, re.M)
    if not m:
        return None, rep
    pair = json.loads(m.group(1))
    return pair.get("repair_prompt"), rep


def self_test(vm):
    rows = []
    by_path = {s["path"]: s for s in catalog.SEEDS}
    rect = by_path["guest/rect.s"]
    rows.append(score_program(vm, {"id": "self-rect", "kind": "rect", **rect["spec"]},
                              open(os.path.join(ROOT, rect["path"])).read()))
    # The image already contains pong. Loading the whole file over the UART
    # twice is what flakes on a slow TCG runner. The shell command is the
    # same program.
    pong = by_path["guest/pong.s"]
    rows.append(score_program(vm, {"id": "self-pong", "kind": "pong", "builtin": "pong",
                                   **pong["spec"]}, ""))
    hop = by_path["training/seeds/hopper.s"]
    rows.append(score_program(vm, {"id": "self-hopper", "kind": "flappy", **hop["spec"]},
                              open(os.path.join(ROOT, hop["path"])).read()))
    volley = by_path["training/seeds/volley.s"]
    rows.append(score_program(vm, {"id": "self-volley", "kind": "pong", **volley["spec"]},
                              open(os.path.join(ROOT, volley["path"])).read()))
    for task in holdout.REPAIRS:
        good = score_repair(vm, task, task["reference"])
        good["id"] = task["id"] + ":good"
        bad_line = "mov rax, [r14]" if "null" in task["id"] else "mov r13, 0"
        bad = score_repair(vm, task, bad_line)
        bad["id"] = task["id"] + ":bad"
        rows.append(good)
        rows.append(bad)
    return rows


def run_bounded(seconds, fn):
    """Run fn on the main thread, or raise TimeoutError when seconds elapse."""
    if seconds <= 0:
        return fn()

    def handle(signum, frame):
        raise TimeoutError(f"task exceeded {seconds}s")

    old = signal.signal(signal.SIGALRM, handle)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        return fn()
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)


def isolate(open_vm, calls):
    """A fresh guest for every call. A timeout is that task's result, not the next task's guest.

    The return list matches `calls`. A failed call contributes the exception.
    """
    out = []
    for call in calls:
        vm = open_vm()
        try:
            out.append(call(vm))
        except (TimeoutError, EOFError, OSError) as exc:
            out.append(exc)
        finally:
            try:
                vm.close()
            except Exception:
                pass
    return out


def _fail_row(task, meta, exc):
    detail = f"guest timeout: {exc}"
    if len(detail) > 240:
        detail = detail[:240]
    row = {"id": task["id"], "kind": task["kind"], "detail": detail}
    row.update(meta)
    if task["kind"] == "repair":
        row["patch_at_1"] = False
    else:
        row.update(assemble_ok=False, run_ok=False, smoke_ok=False, asm="")
    return row


def model_eval_isolated(iso, model_bin, n, game_n, temp_milli, task_timeout, send_timeout,
                        candidates=1, repair=False, motion_check=False):
    """Generate every listing, then score each one on its own guest.

    A guest that stops reading serial is closed. The next task boots a new one.
    Listings are already in hand, so a wedged score does not drop the rest.
    """
    import pick
    calls = []
    metas = []
    rates = []
    temp = temp_milli
    if candidates > 1 and temp <= 0:
        temp = 800
        print("candidates > 1 with temp-milli 0; sampling at 800")
    filter_vm = GuestVM(iso, send_timeout=send_timeout) if motion_check else None
    try:
        for task in holdout.PROGRAMS:
            budget = game_n if task["kind"] in ("pong", "flappy") else n

            def draw(user, purpose, budget=budget, temp=temp):
                ntok = 64 if purpose == "repair" else budget
                return generate(model_bin, user, ntok, temp)

            checker = None
            if filter_vm is not None and task["kind"] in ("pong", "flappy"):
                def checker(listing, vm=filter_vm):
                    import motion
                    try:
                        got = motion.picture_moves(vm, listing, min_pixels=1)
                    except (OSError, TimeoutError, EOFError):
                        return None
                    if got["state"] in ("unknown", "asm"):
                        return None
                    return got["state"] == "move"

            picked = pick.pick_listing(
                dialect.user_text(task["prompt"]), draw, k=candidates,
                repair=repair, motion=checker)
            rates.append(picked["rate"])
            listing = picked["listing"]
            meta = {
                "gen_rc": picked["rc"], "rate": picked["rate"], "stop": picked["stop"],
                "gen_tokens": budget,
                "listing_lines": 0 if not listing else listing.count("\n"),
                "listing": listing or "",
                "tries": picked["tries"], "repaired": picked["repaired"],
                "accepted": picked["accepted"],
            }

            def score(vm, task=task, listing=listing, meta=meta):
                row = run_bounded(task_timeout, lambda: score_program(vm, task, listing))
                row.update(meta)
                return row

            calls.append(score)
            metas.append((task, meta))
    finally:
        if filter_vm is not None:
            filter_vm.close()
    for task in holdout.REPAIRS:
        def score_repair_task(vm, task=task):
            def body():
                prompt, _harvested = harvest_repair_prompt(vm, task)
                if not prompt:
                    return {"id": task["id"], "kind": "repair", "patch_at_1": False,
                            "detail": "could not harvest repair prompt"}
                text, stop, rate, rc = generate(model_bin, prompt, 64, temp_milli)
                rates.append(rate)
                line = dialect.extract_repair_line(text)
                row = score_repair(vm, task, line)
                row.update(rate=rate, gen_rc=rc, stop=stop, gen_tokens=64, line=line)
                return row
            return run_bounded(task_timeout, body)

        calls.append(score_repair_task)
        metas.append((task, {}))

    def open_vm():
        return GuestVM(iso, send_timeout=send_timeout)

    scored = isolate(open_vm, calls)
    rows = []
    for (task, meta), result in zip(metas, scored):
        if isinstance(result, Exception):
            rows.append(_fail_row(task, meta, result))
        else:
            rows.append(result)
    return rows, rates


def summarize(rows):
    prog = [r for r in rows if r.get("kind") in ("rect", "pong", "flappy")]
    # self-test ids are also those kinds
    repairs = [r for r in rows if r.get("kind") == "repair"]

    def frac(key, items):
        if not items:
            return "n/a"
        n = sum(1 for r in items if r.get(key))
        return f"{n}/{len(items)}"

    generated = [r for r in rows if "stop" in r]
    caps = sum(1 for r in generated if r.get("stop") == "cap")
    print(f"assemble_ok {frac('assemble_ok', prog)}")
    print(f"run_ok      {frac('run_ok', prog)}")
    print(f"smoke_ok    {frac('smoke_ok', prog)}")
    print(f"patch_at_1  {frac('patch_at_1', repairs)}")
    if generated:
        print(f"cap_hits    {caps}/{len(generated)}")
    for r in rows:
        bits = []
        for k in ("assemble_ok", "run_ok", "smoke_ok", "patch_at_1", "stop", "exit",
                  "vsyncs", "pixels", "tries", "repaired"):
            if k in r and r[k] != "":
                bits.append(f"{k}={r[k]}")
        extra = r.get("detail") or ""
        print(f"  {r['id']}: " + " ".join(bits) + (f"  {extra}" if extra else ""))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--iso", default=ISO)
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--model-bin", help="packed Q8 image; host engine writes the listings")
    p.add_argument("--tokens", type=int, default=160, help="generation cap for rectangles")
    p.add_argument("--game-tokens", type=int, default=3072,
                   help="generation cap for pong and flappy")
    p.add_argument("--temp-milli", type=int, default=0)
    p.add_argument("--candidates", type=int, default=1,
                   help="samples per program; keep the first that assembles")
    p.add_argument("--repair-pass", action="store_true",
                   help="one replacement line when every candidate is rejected")
    p.add_argument("--motion", action="store_true",
                   help="reject a pong or flappy candidate whose picture does not change")
    p.add_argument("--corpus", help="JSONL to leak-check. Default is training/out/sft.jsonl, else the seeds.")
    p.add_argument("--out", help="write the rows as JSON")
    p.add_argument("--task-timeout", type=int, default=300,
                   help="seconds for one holdout task before that guest is discarded")
    p.add_argument("--send-timeout", type=int, default=30,
                   help="seconds for one serial write before it is a timeout")
    a = p.parse_args()
    leak = leak_block(a.corpus)
    if not a.self_test and not a.model_bin:
        print("nothing to score; pass --self-test or --model-bin")
        return 0 if leak["clean"] else 1
    rows = []
    if a.self_test:
        vm = GuestVM(a.iso, send_timeout=a.send_timeout)
        try:
            rows.extend(self_test(vm))
        finally:
            vm.close()
    if a.model_bin:
        ev, rates = model_eval_isolated(
            a.iso, a.model_bin, a.tokens, a.game_tokens, a.temp_milli,
            a.task_timeout, a.send_timeout, a.candidates, a.repair_pass, a.motion)
        rows.extend(ev)
        for rate in rates:
            if rate:
                print(rate)
    summarize(rows)
    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        with open(a.out, "w") as f:
            caps = sum(1 for r in rows if r.get("stop") == "cap")
            json.dump({"leak": leak, "cap_hits": caps, "rows": rows}, f, indent=2)
            f.write("\n")
    bad_self = False
    if a.self_test:
        want = {
            "self-rect": {"smoke_ok": True, "run_ok": True},
            "self-pong": {"smoke_ok": True, "run_ok": True},
            "self-hopper": {"smoke_ok": True},
            "self-volley": {"smoke_ok": True, "run_ok": True},
            "repair-null:good": {"patch_at_1": True},
            "repair-null:bad": {"patch_at_1": False},
            "repair-div:good": {"patch_at_1": True},
            "repair-div:bad": {"patch_at_1": False},
        }
        by = {r["id"]: r for r in rows}
        for i, expect in want.items():
            got = by.get(i, {})
            for k, v in expect.items():
                if got.get(k) != v:
                    print(f"SELF-TEST FAIL {i} {k}: got {got.get(k)} want {v}")
                    bad_self = True
        if not bad_self:
            print("self-test ok")
    if not leak["clean"] or bad_self:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
