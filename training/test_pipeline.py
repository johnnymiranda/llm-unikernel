#!/usr/bin/env python3
"""Host-side checks for the flywheel, the leak gate, and the Q8 export.

No qemu. The sandbox judge is scripts/eval_holdout.py --self-test.
"""

import json
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "training"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import catalog  # noqa: E402
import dialect  # noqa: E402
import holdout  # noqa: E402
import flywheel  # noqa: E402


def fail(msg):
    raise SystemExit(msg)


def seed_corpus():
    parts = []
    for spec in catalog.SEEDS:
        with open(os.path.join(ROOT, spec["path"])) as f:
            parts.append(f.read())
        parts.extend(spec["prompts"])
    return parts


def test_leak_clean():
    rep = dialect.leak_report(holdout.leak_texts(), seed_corpus())
    if not rep["clean"]:
        fail(f"holdout leaked into seeds: {rep}")
    print("leak clean")


def test_leak_detects():
    planted = holdout.PROGRAMS[0]["prompt"]
    rep = dialect.leak_report(holdout.leak_texts(), seed_corpus() + [planted])
    if rep["clean"] or rep["max_overlap"] == 0 and not rep["substring_hits"]:
        fail(f"planted holdout prompt was not detected: {rep}")
    print("leak detects a planted prompt")


def test_phrase_boundary():
    # A longer token must not count as the shorter phrase.
    if dialect.phrase_in("mov rax, 70", "mov rax, 7"):
        fail("phrase match crossed a token boundary")
    if not dialect.phrase_in("mov rax, 19\n", "mov rax, 19"):
        fail("phrase match missed an exact line")
    print("phrase boundary ok")


def test_assemble_and_mutate():
    subprocess.check_call(["make", "-C", ROOT, "build/host/asmc"], stdout=subprocess.DEVNULL)
    for spec in catalog.SEEDS:
        src = open(os.path.join(ROOT, spec["path"])).read()
        ok, err = flywheel.assemble(src)
        if not ok:
            fail(f"{spec['id']} did not assemble:\n{err}")
    prog = flywheel.load_seed(catalog.SEEDS[0])
    mutants = flywheel.mutate(prog, __import__("random").Random(0), 4)
    if not mutants:
        fail("rect produced no mutation")
    ok, err = flywheel.assemble(mutants[0]["source"])
    if not ok:
        fail(f"mutation did not assemble:\n{err}")
    print(f"assembled {len(catalog.SEEDS)} seeds and a mutation")


def test_export_and_pack():
    subprocess.check_call(["make", "-C", ROOT, "build/host/llm_host"], stdout=subprocess.DEVNULL)
    out = os.path.join(ROOT, "training", "out")
    os.makedirs(out, exist_ok=True)
    gguf = os.path.join(out, "synthetic.gguf")
    packed = os.path.join(out, "synthetic.bin")
    subprocess.check_call([sys.executable, os.path.join(ROOT, "training", "export_q8.py"),
                           "--synthetic", "--out", gguf])
    subprocess.check_call([sys.executable, os.path.join(ROOT, "tools", "pack_model.py"), gguf, packed])
    r = subprocess.run([os.path.join(ROOT, "build", "host", "llm_host"), packed, "prefillcheck", "32"],
                       capture_output=True, text=True)
    if r.returncode != 0:
        fail(f"prefillcheck failed:\n{r.stdout}\n{r.stderr}")
    if "0 of" not in r.stdout:
        fail(f"prefillcheck output unexpected:\n{r.stdout}")
    print(r.stdout.strip())


def test_extract():
    text = "Sure.\nstart:\n    mov rdi, 1\n    call halt_guest\n"
    got = dialect.extract_listing(text)
    if not got or "halt_guest" not in got or not got.startswith("start:"):
        fail(f"extract_listing: {got!r}")
    bare = dialect.extract_listing("start\n    mov rax, 1\n")
    if not bare or not bare.startswith("start\n"):
        fail(f"bare start was rewritten or dropped: {bare!r}")
    line = dialect.extract_repair_line("12: mov rax, 19\n")
    if line != "mov rax, 19":
        fail(f"extract_repair_line: {line!r}")
    print("extract ok")


def test_flywheel_no_qemu_leak():
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "sft.jsonl")
        r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "flywheel.py"),
                            "--no-qemu", "--max-mutations", "2", "--out", out],
                           capture_output=True, text=True)
        if r.returncode != 0:
            fail(f"flywheel --no-qemu failed\n{r.stdout}\n{r.stderr}")
        n = sum(1 for _ in open(out))
        if n < len(catalog.SEEDS):
            fail(f"flywheel wrote {n} rows")
        # The report's leak block is on stdout.
        if "clean=True" not in r.stdout:
            fail(f"flywheel leak check did not pass:\n{r.stdout}")
    print("flywheel --no-qemu ok")


def main():
    test_leak_clean()
    test_leak_detects()
    test_phrase_boundary()
    test_extract()
    test_assemble_and_mutate()
    test_export_and_pack()
    test_flywheel_no_qemu_leak()
    print("pipeline tests ok")


if __name__ == "__main__":
    main()
