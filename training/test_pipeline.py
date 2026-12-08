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

import bulk  # noqa: E402
import catalog  # noqa: E402
import motion  # noqa: E402
import pick  # noqa: E402
import train_sft  # noqa: E402
import dialect  # noqa: E402
import grpo  # noqa: E402
import holdout  # noqa: E402
import flywheel  # noqa: E402
import repair_pairs  # noqa: E402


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


def test_semantic_color_plant():
    planted = dialect.leak_report(holdout.leak_texts(), ["BIRD equ 0xF0C020\n"])
    if planted["clean"] or "color:0xF0C020" not in planted["semantic"]:
        fail(f"planted holdout color was not detected: {planted}")
    quoted = dialect.leak_report(holdout.leak_texts(), ["    cmp rax, 'x'\n"])
    if "key:x" not in quoted["semantic"]:
        fail(f"quoted holdout key was not detected: {quoted}")
    coord = dialect.leak_report(holdout.leak_texts(), ["Draw a block at x=16, y=24 and stop.\n"])
    if any(hit == "key:x" for hit in coord["semantic"]) or not coord["clean"]:
        fail(f"a coordinate was treated as the holdout quit key: {coord}")
    label = dialect.leak_report(holdout.leak_texts(), ["x: dq 0\n    mov qword [x], 20\n"])
    if any(hit == "key:x" for hit in label["semantic"]):
        fail(f"a label named x was treated as the holdout quit key: {label}")
    space = dialect.leak_report(holdout.leak_texts(), ["rises on space\n"])
    if "key:spc" not in space["semantic"]:
        fail(f"the word space was not detected: {space}")
    print("leak detects a planted holdout color")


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


def test_parse_generation():
    out = "prompt 1\ngen 9\ntext start:\n    call halt_guest\nprefill 4 tok 1.0 tok/s, decode 1 tok 1.0 tok/s\nstop im_end\n"
    text, stop, rate = dialect.parse_generation(out)
    if stop != "im_end" or "halt_guest" not in text or not rate.startswith("prefill"):
        fail(f"parse_generation: {text!r} {stop!r} {rate!r}")
    text, stop, _rate = dialect.parse_generation("\ntext abc\nprefill 1\n")
    if stop != "cap" or text != "abc":
        fail(f"missing stop should be a cap: {text!r} {stop!r}")
    print("generation stop ok")


def test_plan_steps():
    import train_sft
    micro, opt_n, epochs = train_sft.plan_steps(87, 1, 1, 8, 0)
    if micro != 87 or opt_n != 11:
        fail(f"round-1 step plan: micro {micro} opt {opt_n}")
    micro, opt_n, epochs = train_sft.plan_steps(87, 1, 1, 8, 100)
    if opt_n != 100 or micro != 800:
        fail(f"min optimizer steps not reached: micro {micro} opt {opt_n} epochs {epochs}")
    xs, ys = train_sft.pad_batch([([1, 2], [3, 4]), ([5], [6])], 0)
    if xs != [[1, 2], [5, 0]] or ys != [[3, 4], [6, -100]]:
        fail(f"pad_batch: {xs} {ys}")
    if abs(train_sft.lr_at(5, 100, 2e-5) - 2e-5) > 1e-12:
        fail("warmup did not reach the base lr")
    if train_sft.lr_at(100, 100, 2e-5) > 1e-8:
        fail("cosine did not decay")
    print("trainer schedule ok")


def test_extract():
    text = "Sure.\nstart:\n    mov rdi, 1\n    call halt_guest\n"
    got = dialect.extract_listing(text)
    if not got or "halt_guest" not in got or not got.startswith("start:"):
        fail(f"extract_listing: {got!r}")
    bare = dialect.extract_listing("start\n    mov rax, 1\n")
    if not bare or not bare.startswith("start\n"):
        fail(f"bare start was rewritten or dropped: {bare!r}")
    headed = (
        "Here is a listing.\n"
        "; constants\n"
        "FIELD equ 0x181410\n"
        "\n"
        "start:\n"
        "    mov r8, FIELD\n"
        "wide: dq 0\n"
    )
    got = dialect.extract_listing(headed)
    if (got is None or "Here is" in got or not got.startswith("; constants\nFIELD equ 0x181410\n")
            or "start:" not in got or "wide: dq 0" not in got):
        fail(f"equ header was dropped: {got!r}")
    stored = "Note.\nspan: dq 0\nball_x: dq 0\nstart:\n    mov rax, [span]\n"
    got = dialect.extract_listing(stored)
    if got is None or not got.startswith("span: dq 0\n") or "Note." in got or "ball_x: dq 0" not in got:
        fail(f"storage header was dropped: {got!r}")
    line = dialect.extract_repair_line("12: mov rax, 19\n")
    if line != "mov rax, 19":
        fail(f"extract_repair_line: {line!r}")
    print("extract ok")


def test_added_tokens_round_trip():
    """transformers 5 omits vocab.json. Chat ids live in added_tokens.

    Missing ones pack as 0xffffffff and llm_host faults in embed_row.
    A non-special added token must not be marked control.
    """
    import struct

    import export_q8
    sys.path.insert(0, os.path.join(ROOT, "tools"))
    import pack_model

    b2u = pack_model.bytes_to_unicode()
    vocab = {b2u[b]: b for b in range(256)}
    specials = [
        (256, "<|endoftext|>", True),
        (257, "<|im_start|>", True),
        (258, "<|im_end|>", True),
        (259, "<think>", True),
        (260, "</think>", True),
        (261, "<|extra|>", False),
    ]
    n = 262
    tj = {
        "model": {"type": "BPE", "vocab": vocab, "merges": [["a", "a"]]},
        "added_tokens": [{"id": i, "content": s, "special": flag} for i, s, flag in specials],
    }

    def write_checkpoint(d, vocab_json):
        with open(os.path.join(d, "tokenizer.json"), "w", encoding="utf-8") as f:
            json.dump(tj, f)
        if vocab_json:
            with open(os.path.join(d, "vocab.json"), "w", encoding="utf-8") as f:
                json.dump(vocab, f)
            with open(os.path.join(d, "merges.txt"), "w", encoding="utf-8") as f:
                f.write("#version: 0.2\n")
        dim, layers, heads, kv, hd, hid = 32, 1, 4, 2, 16, 32
        q_dim, kv_dim = heads * hd, kv * hd
        cfg = {
            "hidden_size": dim, "num_hidden_layers": layers,
            "num_attention_heads": heads, "num_key_value_heads": kv,
            "head_dim": hd, "intermediate_size": hid,
            "rope_theta": 1000000.0, "rms_norm_eps": 1e-6,
        }
        with open(os.path.join(d, "config.json"), "w", encoding="utf-8") as f:
            json.dump(cfg, f)
        rng = __import__("numpy").random.default_rng(0)
        arrays = {
            "model.embed_tokens.weight": rng.normal(0, 0.02, (n, dim)).astype("float32"),
            "model.norm.weight": __import__("numpy").ones(dim, "float32"),
            "model.layers.0.input_layernorm.weight": __import__("numpy").ones(dim, "float32"),
            "model.layers.0.self_attn.q_proj.weight": rng.normal(0, 0.02, (q_dim, dim)).astype("float32"),
            "model.layers.0.self_attn.k_proj.weight": rng.normal(0, 0.02, (kv_dim, dim)).astype("float32"),
            "model.layers.0.self_attn.v_proj.weight": rng.normal(0, 0.02, (kv_dim, dim)).astype("float32"),
            "model.layers.0.self_attn.q_norm.weight": __import__("numpy").ones(hd, "float32"),
            "model.layers.0.self_attn.k_norm.weight": __import__("numpy").ones(hd, "float32"),
            "model.layers.0.self_attn.o_proj.weight": rng.normal(0, 0.02, (dim, q_dim)).astype("float32"),
            "model.layers.0.post_attention_layernorm.weight": __import__("numpy").ones(dim, "float32"),
            "model.layers.0.mlp.gate_proj.weight": rng.normal(0, 0.02, (hid, dim)).astype("float32"),
            "model.layers.0.mlp.up_proj.weight": rng.normal(0, 0.02, (hid, dim)).astype("float32"),
            "model.layers.0.mlp.down_proj.weight": rng.normal(0, 0.02, (dim, hid)).astype("float32"),
        }
        header = {}
        blobs = []
        off = 0
        for name, arr in arrays.items():
            raw = arr.tobytes()
            header[name] = {"dtype": "F32", "shape": list(arr.shape), "data_offsets": [off, off + len(raw)]}
            blobs.append(raw)
            off += len(raw)
        meta = json.dumps(header).encode()
        with open(os.path.join(d, "model.safetensors"), "wb") as f:
            f.write(struct.pack("<Q", len(meta)))
            f.write(meta)
            for raw in blobs:
                f.write(raw)

    def assert_chat_ids(d, label):
        (tokens, types), merges = export_q8.load_hf_vocab(d, n)
        if tokens[257] != "<|im_start|>" or types[257] != 3:
            fail(f"{label}: <|im_start|> missing or not control: {tokens[257]!r} type {types[257]}")
        if tokens[261] != "<|extra|>" or types[261] == 3:
            fail(f"{label}: non-special added token was dropped or marked control")
        if merges != ["a a"]:
            fail(f"{label}: merges {merges}")
        shape, weights = export_q8.load_hf_weights(d)
        gguf = os.path.join(d, "m.gguf")
        packed = os.path.join(d, "m.bin")
        export_q8.emit(gguf, shape, tokens, types, merges, weights)
        subprocess.check_call([sys.executable, os.path.join(ROOT, "tools", "pack_model.py"), gguf, packed],
                              stdout=subprocess.DEVNULL)
        blob = open(packed, "rb").read(128)
        # magic, version, header_size, total, 8xu32 shape, 2xf32, then specials
        fields = struct.unpack_from("<QIIQ8Iff6I", blob)
        im_start = fields[15]
        if im_start != 257:
            fail(f"{label}: packed tok_im_start is {im_start}, want 257")

    with tempfile.TemporaryDirectory() as d:
        write_checkpoint(d, vocab_json=False)
        assert_chat_ids(d, "tokenizer.json only")
    with tempfile.TemporaryDirectory() as d:
        # vocab.json copied without the chat tokens, which is the second failure.
        write_checkpoint(d, vocab_json=True)
        assert_chat_ids(d, "vocab.json missing added tokens")
    with tempfile.TemporaryDirectory() as d:
        try:
            export_q8.load_hf_vocab(d, 8)
        except SystemExit:
            pass
        else:
            fail("empty checkpoint should refuse --vocab hf")
    print("added tokens survive export")


def test_key_mutations_not_starved():
    tap = flywheel.load_seed(next(s for s in catalog.SEEDS if s["id"] == "tap"))
    mutants = flywheel.mutate(tap, __import__("random").Random(0), 4)
    ids = [m["id"] for m in mutants]
    if not any(".keys" in i for i in ids):
        fail(f"tap key variant was starved: {ids}")
    pong = flywheel.load_seed(next(s for s in catalog.SEEDS if s["id"] == "pong"))
    if flywheel.mutate(pong, __import__("random").Random(0), 6):
        fail("long pong was copied at full length")
    for name in ("pong", "rally", "volley"):
        spec = next(s for s in catalog.SEEDS if s["id"] == name)
        prog = flywheel.load_seed(spec)
        if flywheel.trainable_seed(spec) or spec.get("loss") is not False:
            fail(f"{name} is still in the loss")
        if flywheel.mutate(prog, __import__("random").Random(0), 6):
            fail(f"{name} was copied at full length")
    for name in ("tap", "swing", "bounce", "walker", "hopper"):
        spec = next(s for s in catalog.SEEDS if s["id"] == name)
        if spec.get("copies") != 4 or spec.get("weight") != 4 or not flywheel.trainable_seed(spec):
            fail(f"{name} is not upweighted: copies={spec.get('copies')} weight={spec.get('weight')}")
    nlines = len(tap["source"].splitlines())
    if not 60 <= nlines <= 95:
        fail(f"tap is {nlines} lines")
    swing = flywheel.load_seed(next(s for s in catalog.SEEDS if s["id"] == "swing"))
    if not 60 <= len(swing["source"].splitlines()) <= 95:
        fail(f"swing is {len(swing['source'].splitlines())} lines")
    if not grpo.has_back_edge(tap["source"]) or not grpo.has_back_edge(swing["source"]):
        fail("short game does not jump back to frame")
    got = flywheel.sample_prompts(
        [{"curriculum": False, "prompts": ["draw a block"]},
         {"curriculum": True, "prompts": ["write the rally"]}],
        __import__("random").Random(0), 1)
    if got != ["write the rally"]:
        fail(f"sample budget skipped the game prompt: {got}")
    found = flywheel.program_for_prompt([tap], tap["prompts"][0])
    if not found or found["spec"].get("up") != "w":
        fail(f"prompt did not keep the tap spec: {found}")
    repairs = flywheel.unique_repairs([
        {"repair": "mov rdx, 80"},
        {"repair": "mov rdx, 80"},
        {"repair": "mov r13, 7"},
    ])
    if [r["repair"] for r in repairs] != ["mov rdx, 80", "mov r13, 7"]:
        fail(f"repair lines were not collapsed: {repairs}")
    print("key variants and game samples come first")


def test_label_hygiene_and_reward():
    if "jumps back to its frame label" not in dialect.PREFIX:
        fail("dialect prefix does not name the frame label")
    if "ends after the data section" not in dialect.PREFIX:
        fail("dialect prefix does not end the reply after the data")
    dup = flywheel.label_issues("start:\nframe:\n    jmp frame\nframe:\n")
    if not any(item.startswith("duplicate:") for item in dup):
        fail(f"duplicate frame was kept: {dup}")
    reserved = flywheel.label_issues("start:\n    jmp frame\nframe:\nticks: dq 0\n")
    if not any(item == "reserved:ticks" for item in reserved):
        fail(f"ticks label was kept: {reserved}")
    if flywheel.label_issues(open(os.path.join(ROOT, "training/seeds/tap.s")).read()):
        fail("tap itself failed the label filter")
    rows = repair_pairs.hygiene_rows("tap", open(os.path.join(ROOT, "training/seeds/tap.s")).read())
    kinds = {row["mutation"] for row in rows}
    if kinds != {"reserved", "duplabel", "divzero"}:
        fail(f"hygiene repairs: {kinds}")
    if any(row["repair"] == "mov r13, 9" or "ticks" in row["repair"] for row in rows):
        fail(f"hygiene target collided with the holdout: {rows}")
    if not any(row["repair"] == "mov r13, 7" for row in rows):
        fail("divisor repair is not mov r13, 7")
    if grpo.shaped_reward("cap", True, True, True, "start:\n    call halt_guest\n") != 0:
        fail("a capped halt scored")
    if grpo.shaped_reward("cap", True, True, True, "frame:\nframe:\n") != 0:
        fail("a capped repeat scored")
    closed = "start:\n    call fillrect\nframe:\n    jmp frame\n"
    if grpo.shaped_reward("cap", True, True, True, closed) != 0:
        fail("a capped closed loop scored")
    if grpo.shaped_reward("im_end", True, True, None, closed) <= 0:
        fail("an assembled closed loop did not beat a cap")
    if grpo.duplicate_label_fraction("start:\nframe:\nwide:\n") != 0:
        fail("unique labels counted as duplicates")
    halt = "start:\n    call vsync\n    call halt_guest\n"
    body = "start:\n    call fillrect\nframe:\n    jmp frame\n"
    if grpo.shaped_reward("im_end", True, False, None, halt) != 0:
        fail("a halted stub scored")
    if grpo.assemble_rate([True, False, False, False]) != 0.25:
        fail("assemble rate is wrong")
    if grpo.assemble_rate([]) != 0:
        fail("an empty gate is not a failure")
    known = grpo.corpus_listings([
        {"kind": "program", "program": "start:\n    call halt_guest\n", "source": "seed"},
        {"kind": "repair", "program": "mov rax, 1"},
    ])
    if not grpo.all_training_copies(["start:\n    call halt_guest \n"], known):
        fail("a training copy was treated as novel")
    if grpo.all_training_copies(
            ["start:\n    call halt_guest\n", "start:\n    call fillrect\n"], known):
        fail("a novel listing was treated as a copy")
    if grpo.all_training_copies([], known):
        fail("an empty gate counted as memorized")
    if grpo.shaped_reward("im_end", False, False, False, body) != 0.5:
        fail("a drawing that failed to assemble scored the assemble reward")
    missing = "FIELD equ 1\nstart:\n    mov r8, FIELD\n    mov rax, [wide]\n    call fillrect\n"
    complete = missing + "wide: dq 0\n"
    if not grpo.name_coverage(missing) < grpo.name_coverage(complete):
        fail("a missing data label covered as much as a defined one")
    if grpo.shaped_reward("im_end", False, False, False, missing) >= grpo.shaped_reward(
            "im_end", False, False, False, complete):
        fail("defining wide did not raise the incomplete-stop reward")
    if grpo.shaped_reward("im_end", True, True, None, complete) <= 0.5:
        fail("an assembled listing did not beat a complete-but-unassembled stop")
    if grpo.shaped_reward("im_end", True, True, None, body) != 2.0:
        fail("a closed loop with no judge took the smoke point")
    if grpo.shaped_reward("im_end", True, True, None, body, 0.5) != 2.5:
        fail("smoke progress did not add to the back-edge reward")
    if grpo.shaped_reward("im_end", True, False, True, "start:\n    call fillrect\n") != 4.0:
        fail("a drawing that passed smoke did not score 4")
    if not grpo.draws(open(os.path.join(ROOT, "training/seeds/tap.s")).read()):
        fail("tap was not seen to draw")
    if not grpo.batch_is_zero([0, 0]) or grpo.batch_is_zero([0, 1]):
        fail("zero-batch check is wrong")
    if flywheel.run_timeout(300, 0) != 180 or flywheel.run_timeout(300, 240) != 240:
        fail("frame timeout did not move off 90 seconds")
    if flywheel.run_timeout(0, 240) != 20:
        fail("a still picture inherited the frame timeout")
    tap = flywheel.load_seed(next(s for s in catalog.SEEDS if s["id"] == "tap"))
    picked = grpo.choose_prompts(
        [{"kind": "program", "prompt": "draw a block", "source": "seed"},
         {"kind": "program", "prompt": tap["prompts"][0], "source": "seed"}],
        1, __import__("random").Random(0), [tap])
    if picked != [tap["prompts"][0]]:
        fail(f"GRPO skipped the game prompt: {picked}")
    print("label hygiene and shaped reward ok")


def test_round5_curriculum():
    if grpo.phase_budget(0, 8, 128, 512) != ("rect", 128):
        fail("step 1 is not a rectangle at 128 tokens")
    if grpo.phase_budget(7, 8, 128, 512) != ("rect", 128):
        fail("step 8 is not a rectangle at 128 tokens")
    if grpo.phase_budget(8, 8, 128, 512) != ("loop", 512):
        fail("step 9 is not a short loop at 512 tokens")
    if grpo.phase_budget(31, 8, 128, 512) != ("loop", 512):
        fail("step 32 is not a short loop at 512 tokens")
    rows = []
    for spec in catalog.SEEDS:
        rows.append({
            "kind": "program",
            "prompt": spec["prompts"][0],
            "source": "seed",
            "id": spec["id"],
            "task_kind": spec["kind"],
            "spec": spec.get("spec") or {},
        })
    rect_ids = {row["id"] for row in grpo.prompts_for_phase(rows, "rect", 8, __import__("random").Random(0))}
    if "rect" not in rect_ids or rect_ids & {"tap", "pong", "rally", "volley", "hopper", "walker"}:
        fail(f"rectangle phase picked a game: {rect_ids}")
    loop_ids = {row["id"] for row in grpo.prompts_for_phase(rows, "loop", 8, __import__("random").Random(0))}
    if not {"tap", "swing", "bounce", "walker", "hopper"} <= loop_ids:
        fail(f"loop phase dropped a short game: {loop_ids}")
    if loop_ids & {"pong", "rally", "volley", "rect", "column", "spark"}:
        fail(f"loop phase picked a dropped or still program: {loop_ids}")
    heavy = 0
    for i in range(200):
        picked = grpo.weighted_sample([("tap", 4), ("lifter", 1)], 1, __import__("random").Random(i))
        if picked == ["tap"]:
            heavy += 1
    if heavy < 140:
        fail(f"weight 4 was not preferred: {heavy}/200")
    state = {"n": 0}

    def flat_then_split():
        state["n"] += 1
        if state["n"] < 3:
            return ["s"], [0.5, 0.5], [{"n": state["n"]}]
        return ["s"], [0.5, 0.0], [{"n": state["n"]}]

    _samples, rewards, _rows, attempts, zero = grpo.collect_step(flat_then_split, 2, 3)
    if attempts != 3 or zero or rewards != [0.5, 0.0]:
        fail(f"flat step was not redrawn: attempts={attempts} zero={zero} rewards={rewards}")
    _samples, _rewards, _rows, attempts, zero = grpo.collect_step(
        lambda: ([], [0, 0], []), 2, 3)
    if attempts != 4 or not zero:
        fail(f"an all-zero step stopped early: attempts={attempts} zero={zero}")
    _samples, _rewards, _rows, attempts, zero = grpo.collect_step(
        lambda: ([], [0.5, 0.5], []), 2, 3)
    if attempts != 4 or zero:
        fail(f"a flat nonzero step was treated as a zero batch: attempts={attempts} zero={zero}")
    print("round 5 curriculum ok")


def test_round6_gate_and_resume():
    halt = "start:\n    call vsync\n    call halt_guest\n"
    rect = "start:\n    call fillrect\n    call halt_guest\n"
    if grpo.smoke_ready(True, halt, {"color": 1, "x": 0, "y": 0, "w": 1, "h": 1}):
        fail("a halt stub was sent to the smoke judge")
    if not grpo.smoke_ready(True, rect, {"color": 1, "x": 0, "y": 0, "w": 8, "h": 8}):
        fail("a drawing rectangle was not sent to the smoke judge")
    if grpo.smoke_ready(True, rect, None):
        fail("a program with no spec was sent to the smoke judge")
    with tempfile.TemporaryDirectory() as tmp:
        with open(os.path.join(tmp, "grpo_step.json"), "w") as f:
            json.dump({"step": 12, "updates": 7}, f)
        if grpo.read_resume(tmp) != (12, 7):
            fail(f"resume sidecar: {grpo.read_resume(tmp)}")
        if grpo.resume_step(os.path.join(tmp, "missing")) != 0:
            fail("a missing checkpoint did not resume at step 0")
    tap = flywheel.load_seed(next(s for s in catalog.SEEDS if s["id"] == "tap"))
    rect = flywheel.load_seed(next(s for s in catalog.SEEDS if s["id"] == "rect"))
    if flywheel.record_copies(tap, 8) != 8 or flywheel.record_copies(rect, 8) != 1:
        fail("loop copies did not stay on the closed loops")
    if flywheel.record_copies(tap, 1) != 1:
        fail("one loop copy wrote the seed more than once")
    mut = flywheel.mutate(tap, __import__("random").Random(0), 1)[0]
    if flywheel.record_copies(mut, 8) != 1:
        fail("a loop mutation was repeated")
    print("round 6 gate and resume ok")


def test_guest_timeouts():
    import socket
    import time
    import eval_holdout
    from guest_vm import write_all
    left, right = socket.socketpair()
    left.setblocking(False)
    try:
        while True:
            left.send(b"x" * 4096)
    except BlockingIOError:
        pass
    left.setblocking(True)
    started = time.time()
    try:
        write_all(left, b"y" * 65536, 0.3)
    except TimeoutError:
        elapsed = time.time() - started
    else:
        left.close()
        right.close()
        fail("a full serial buffer did not time out")
    left.close()
    right.close()
    if elapsed > 2:
        fail(f"serial write waited {elapsed:.1f}s")
    opened = []

    class Fake:
        def __init__(self):
            self.closed = False
            self.n = len(opened)
            opened.append(self)

        def close(self):
            self.closed = True

    def ok(vm):
        return ("ok", vm.n)

    def wedge(vm):
        raise TimeoutError("serial write timed out")

    out = eval_holdout.isolate(Fake, [ok, wedge, ok])
    if out[0] != ("ok", 0) or not isinstance(out[1], TimeoutError) or out[2] != ("ok", 2):
        fail(f"isolate did not keep going: {out}")
    if not all(vm.closed for vm in opened) or len(opened) != 3:
        fail(f"isolate reused a guest: {len(opened)} closed={[vm.closed for vm in opened]}")
    print("serial write times out and the next task gets a new guest")


def test_flywheel_no_qemu_leak():
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "sft.jsonl")
        r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "flywheel.py"),
                            "--no-qemu", "--max-mutations", "2", "--out", out],
                           capture_output=True, text=True)
        if r.returncode != 0:
            fail(f"flywheel --no-qemu failed\n{r.stdout}\n{r.stderr}")
        rows = [json.loads(line) for line in open(out) if line.strip()]
        if len(rows) < len(catalog.SEEDS):
            fail(f"flywheel wrote {len(rows)} rows")
        ids = [row.get("id") for row in rows]
        if any(i in ("pong", "rally", "volley") or (isinstance(i, str) and (
                i.startswith("pong.") or i.startswith("rally.") or i.startswith("volley.")))
               for i in ids):
            fail(f"long games stayed in the loss: {sorted(set(ids))}")
        if ids.count("tap") != 4:
            fail(f"tap copies: {ids.count('tap')}")
        # The report's leak block is on stdout.
        if "clean=True" not in r.stdout:
            fail(f"flywheel leak check did not pass:\n{r.stdout}")
    print("flywheel --no-qemu ok")


def test_round10_coverage():
    tap = open(os.path.join(ROOT, "training/seeds/tap.s")).read().splitlines()
    if tap.index("wide: dq 0") > tap.index("start:"):
        fail("wide is still defined after start")
    for name in ("slide.s", "drop.s"):
        text = open(os.path.join(ROOT, "training/seeds", name)).read()
        if text.find(": dq ") > text.find("\nstart:"):
            fail(f"{name} stores its data after start")
        r = subprocess.run([os.path.join(ROOT, "build/host/asmc"), "--scan",
                            os.path.join(ROOT, "training/seeds", name)],
                           capture_output=True, text=True)
        if r.returncode != 0:
            fail(f"{name} did not assemble\n{r.stderr}")
    rows = repair_pairs.game_error_rows()
    kinds = {row["mutation"] for row in rows}
    if kinds != {"immov", "size", "calln", "nolabel", "divzero"}:
        fail(f"game repairs: {kinds}")
    blob = "\n".join(row["repair"] for row in rows)
    if "mov r13, 9" in blob or "wide: dq" in blob:
        fail("a game repair collided with the holdout or restated wide")
    prompts = []
    for spec in catalog.SEEDS:
        if spec["id"] in ("slide", "drop"):
            prompts.extend(spec["prompts"])
    prompts.extend(row["prompt"] for row in rows)
    report = dialect.leak_report(holdout.leak_texts(), prompts)
    if not report["clean"]:
        fail(f"new coverage leaked: {report}")
    print("round 10 coverage ok")


def test_round11_scale():
    progs = bulk.programs()
    if len(progs) < 800:
        fail(f"bulk programs {len(progs)}")
    families = {}
    for prog in progs:
        families[prog["id"].rsplit("-", 1)[0]] = prog
        if "mov r13, 9" in prog["source"]:
            fail(f"{prog['id']} uses the held-out divisor")
        if ": dq " in prog["source"] and prog["source"].find(": dq ") > prog["source"].find("\nstart:"):
            fail(f"{prog['id']} stores data after start")
    rows = repair_pairs.dialect_error_rows()
    kinds = {row["mutation"] for row in rows}
    need = {"reg16", "size", "badnum", "nolabel", "regval", "twomem", "abicall", "char", "still"}
    if kinds != need:
        fail(f"dialect repairs: {kinds}")
    blob = "\n".join(row["repair"] for row in rows)
    if "mov r13, 9" in blob:
        fail("dialect repair used the held-out divisor")
    parts = []
    for prog in progs:
        parts.append(prog["prompts"][0])
        parts.append(prog["source"])
    parts.extend(row["prompt"] for row in rows)
    parts.extend(row["repair"] for row in rows)
    report = dialect.leak_report(holdout.leak_texts(), parts)
    if not report["clean"]:
        fail(f"bulk leaked: {report}")
    loop = {"kind": "program", "source": "bulk", "task_kind": "loop", "id": "bulk-rally-000"}
    rect = {"kind": "program", "source": "bulk", "task_kind": "rect", "id": "bulk-rect-000"}
    if grpo.row_phase(loop) != "loop" or grpo.row_phase(rect) != "rect":
        fail(f"bulk phase loop={grpo.row_phase(loop)} rect={grpo.row_phase(rect)}")
    for prog in families.values():
        ok, err = flywheel.assemble(prog["source"])
        if not ok:
            fail(f"{prog['id']} did not assemble\n{err}")
    print("round 11 scale ok")


def test_round12_reward():
    body = "start:\n    call fillrect\nframe:\n    jmp frame\n"
    still = grpo.shaped_reward("im_end", True, False, None, "start:\n    call fillrect\n")
    dead = grpo.shaped_reward("im_end", True, True, None, body, 0.0, False, 0.0)
    moving = grpo.shaped_reward("im_end", True, True, None, body, 0.0, True, 0.4)
    if not (still < dead < moving < 4.0):
        fail(f"motion ladder {still} {dead} {moving}")
    bad = "start:\n    cmp rax, 'up'\n    call fillrect\n"
    good = "start:\n    cmp rax, 'a'\n    call fillrect\n"
    if not grpo.char_validity(bad) < grpo.char_validity(good):
        fail("a multi-byte quote scored as one byte")
    if grpo.shaped_reward("im_end", False, False, False, bad) >= grpo.shaped_reward(
            "im_end", False, False, False, good):
        fail("a bad character constant was not cheaper than a byte")
    same = (2, 1, bytes([1, 2, 3, 4, 5, 6]))
    changed = (2, 1, bytes([1, 2, 3, 9, 5, 6]))
    if grpo.pixel_delta(same, changed) != 1:
        fail(f"frame delta {grpo.pixel_delta(same, changed)}")
    if grpo.pixel_delta(same, (1, 1, bytes([0, 0, 0]))) is not None:
        fail("mismatched dumps were compared")
    rows = [
        {"kind": "program", "source": "bulk", "task_kind": "loop", "id": "bulk-rally-1",
         "prompt": "train game", "split": "train"},
        {"kind": "program", "source": "bulk", "task_kind": "loop", "id": "bulk-rally-2",
         "prompt": "val game", "split": "val"},
    ]
    picked = grpo.prompts_for_phase(rows, "loop", 2, __import__("random").Random(0))
    if [row["prompt"] for row in picked] != ["val game"]:
        fail(f"GRPO sampled a trained prompt: {picked}")
    kept = train_sft.train_rows(rows)
    if len(kept) != 1 or kept[0]["split"] != "train":
        fail(f"val rows entered SFT: {kept}")
    progs = bulk.programs()
    vals = [prog for prog in progs if flywheel.record_split(prog) == "val"]
    frac = len(vals) / len(progs)
    if not 0.15 <= frac <= 0.25:
        fail(f"val fraction {len(vals)}/{len(progs)}")
    parts = [flywheel.harder_prompt(prog["prompts"][0], prog) for prog in vals]
    parts.append(dialect.PREFIX)
    report = dialect.leak_report(holdout.leak_texts(), parts)
    if not report["clean"]:
        fail(f"harder prompts leaked: {report}")
    if not any(row["mutation"] == "char" for row in repair_pairs.dialect_error_rows()):
        fail("no character-constant repair")
    print("round 12 reward ok")


def test_round13_select():
    bad = "start:\n    jne not_cross\n    call halt_guest\n"
    fault = grpo.first_fault(bad)
    if not fault or "not_cross" not in fault[2]:
        fail(f"undefined label was accepted: {fault}")
    good = "start:\n    call halt_guest\n"
    if grpo.first_fault(good) is not None:
        fail(f"a halt was faulted: {grpo.first_fault(good)}")
    quote = "start:\n    cmp rax, 'up'\n    call halt_guest\n"
    if not grpo.first_fault(quote) or grpo.first_fault(quote)[2] != "bad character constant":
        fail(f"multi-byte quote was accepted: {grpo.first_fault(quote)}")
    if motion.motion_keeps("loop", "still") or motion.motion_keeps("loop", "exit"):
        fail("a still loop was kept")
    if not motion.motion_keeps("loop", "move") or not motion.motion_keeps("halt", "exit"):
        fail("a moving loop or a finished halt was dropped")
    if not motion.motion_keeps("loop", "unknown"):
        fail("an unreadable dump dropped the program")
    top = grpo.shaped_reward("im_end", True, False, True, "start:\n    call fillrect\n")
    capped = grpo.shaped_reward(
        "im_end", True, False, True, "start:\n    call fillrect\n", copied=True)
    if top != 4.0 or capped != 1.0:
        fail(f"copy cap {top} {capped}")
    calls = {"n": 0}

    def draw_bad_then_good(user, purpose):
        del user, purpose
        calls["n"] += 1
        if calls["n"] == 1:
            return bad, "im_end", "", 0
        return good, "im_end", "", 0

    picked = pick.pick_listing("task", draw_bad_then_good, k=2)
    if not picked["accepted"] or picked["tries"] != 2:
        fail(f"best of k: {picked}")

    def draw_repair(user, purpose):
        del user
        if purpose == "listing":
            return quote, "im_end", "", 0
        return "cmp rax, 'a'", "im_end", "", 0

    fixed = pick.pick_listing("task", draw_repair, k=1, repair=True)
    if not fixed["accepted"] or not fixed["repaired"] or "cmp rax, 'a'" not in fixed["listing"]:
        fail(f"repair pass: {fixed}")
    calls["n"] = 0

    def draw_first(user, purpose):
        del user, purpose
        calls["n"] += 1
        return good, "im_end", "", 0

    pick.pick_listing("task", draw_first, k=4)
    if calls["n"] != 1:
        fail(f"kept drawing after a clean listing: {calls['n']}")

    def tok(text):
        return list(range(len(text)))

    rows = [{"kind": "program", "prompt": "draw a block", "program": good}]
    user, assistant = train_sft.turns(rows[0])
    pre_len = len("<|im_start|>user\n" + user + train_sft.ASSISTANT_OPEN)
    post_len = len(assistant + "<|im_end|>")
    data, clipped = train_sft.window(rows, tok, pre_len + 4)
    if data or clipped != 1:
        fail(f"a clipped row was trained: {len(data)} {clipped}")
    data, clipped = train_sft.window(rows, tok, pre_len + post_len)
    if clipped or len(data) != 1:
        fail(f"a short row was dropped: {len(data)} {clipped}")
    family = [prog for prog in bulk.programs() if prog["id"].startswith("bulk-cross-")]
    if len(family) < 24:
        fail(f"cross games {len(family)}")
    if grpo.first_fault(family[0]["source"]):
        fail(f"cross fault: {grpo.first_fault(family[0]['source'])}")
    ok, err = flywheel.assemble(family[0]["source"])
    if not ok:
        fail(err)
    print("round 13 select ok")


def main():
    test_added_tokens_round_trip()
    test_key_mutations_not_starved()
    test_label_hygiene_and_reward()
    test_round5_curriculum()
    test_round6_gate_and_resume()
    test_guest_timeouts()
    test_leak_clean()
    test_leak_detects()
    test_semantic_color_plant()
    test_phrase_boundary()
    test_parse_generation()
    test_plan_steps()
    test_extract()
    test_assemble_and_mutate()
    test_export_and_pack()
    test_flywheel_no_qemu_leak()
    test_round10_coverage()
    test_round11_scale()
    test_round12_reward()
    test_round13_select()
    print("pipeline tests ok")


if __name__ == "__main__":
    main()
