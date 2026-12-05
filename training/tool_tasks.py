"""Tool-writing tasks: a description, a Python reference, and a reference
listing in the guest dialect. scripts/agent_data.py runs every listing
through the kernel's define_tool with examples, so nothing enters the
training set that the sandbox has not accepted.

Arguments arrive in rdi (a), rsi (b), rdx (c); the result goes in rdi for
halt_guest. HOLDOUT families are never trained on: they are the eval."""


def L(*lines):
    return "\n".join(lines) + "\n"


TASKS = {
    "add2": ("a + b", lambda a, b, c: a + b, L(
        "start:", "    mov rax, rdi", "    add rax, rsi", "    mov rdi, rax", "    call halt_guest")),
    "sub2": ("a - b", lambda a, b, c: a - b, L(
        "start:", "    mov rax, rdi", "    sub rax, rsi", "    mov rdi, rax", "    call halt_guest")),
    "mul2": ("a * b", lambda a, b, c: a * b, L(
        "start:", "    mov rax, rdi", "    imul rax, rsi", "    mov rdi, rax", "    call halt_guest")),
    "add3": ("a + b + c", lambda a, b, c: a + b + c, L(
        "start:", "    mov rax, rdi", "    add rax, rsi", "    add rax, rdx", "    mov rdi, rax",
        "    call halt_guest")),
    "muladd": ("a * b + c", lambda a, b, c: a * b + c, L(
        "start:", "    mov rax, rdi", "    imul rax, rsi", "    add rax, rdx", "    mov rdi, rax",
        "    call halt_guest")),
    "square": ("a squared", lambda a, b, c: a * a, L(
        "start:", "    mov rax, rdi", "    imul rax, rdi", "    mov rdi, rax", "    call halt_guest")),
    "cube": ("a cubed", lambda a, b, c: a * a * a, L(
        "start:", "    mov rax, rdi", "    imul rax, rdi", "    imul rax, rdi", "    mov rdi, rax",
        "    call halt_guest")),
    "double": ("twice a", lambda a, b, c: 2 * a, L(
        "start:", "    mov rax, rdi", "    shl rax, 1", "    mov rdi, rax", "    call halt_guest")),
    "triple": ("three times a", lambda a, b, c: 3 * a, L(
        "start:", "    mov rax, rdi", "    imul rax, rax, 3", "    mov rdi, rax", "    call halt_guest")),
    "negate": ("minus a", lambda a, b, c: -a, L(
        "start:", "    mov rax, rdi", "    neg rax", "    mov rdi, rax", "    call halt_guest")),
    "absval": ("the absolute value of a", lambda a, b, c: abs(a), L(
        "start:", "    mov rax, rdi", "    cmp rax, 0", "    jge done", "    neg rax", "done:",
        "    mov rdi, rax", "    call halt_guest")),
    "max2": ("the larger of a and b", lambda a, b, c: max(a, b), L(
        "start:", "    mov rax, rdi", "    cmp rax, rsi", "    jge done", "    mov rax, rsi", "done:",
        "    mov rdi, rax", "    call halt_guest")),
    "min2": ("the smaller of a and b", lambda a, b, c: min(a, b), L(
        "start:", "    mov rax, rdi", "    cmp rax, rsi", "    jle done", "    mov rax, rsi", "done:",
        "    mov rdi, rax", "    call halt_guest")),
    "max3": ("the largest of a, b and c", lambda a, b, c: max(a, b, c), L(
        "start:", "    mov rax, rdi", "    cmp rax, rsi", "    jge check_c", "    mov rax, rsi",
        "check_c:", "    cmp rax, rdx", "    jge done", "    mov rax, rdx", "done:", "    mov rdi, rax",
        "    call halt_guest")),
    "min3": ("the smallest of a, b and c", lambda a, b, c: min(a, b, c), L(
        "start:", "    mov rax, rdi", "    cmp rax, rsi", "    jle check_c", "    mov rax, rsi",
        "check_c:", "    cmp rax, rdx", "    jle done", "    mov rax, rdx", "done:", "    mov rdi, rax",
        "    call halt_guest")),
    "clamp": ("a limited to the range b to c", lambda a, b, c: min(max(a, b), c), L(
        "start:", "    mov rax, rdi", "    cmp rax, rsi", "    jge not_low", "    mov rax, rsi",
        "not_low:", "    cmp rax, rdx", "    jle done", "    mov rax, rdx", "done:", "    mov rdi, rax",
        "    call halt_guest")),
    "sign": ("-1 if a is negative, 0 if it is zero, 1 if it is positive",
             lambda a, b, c: (a > 0) - (a < 0), L(
        "start:", "    mov rax, 0", "    cmp rdi, 0", "    je done", "    mov rax, 1", "    jg done",
        "    mov rax, -1", "done:", "    mov rdi, rax", "    call halt_guest")),
    "is_even": ("1 if a is even, else 0", lambda a, b, c: 1 if a % 2 == 0 else 0, L(
        "start:", "    mov rax, rdi", "    and rax, 1", "    xor rax, 1", "    mov rdi, rax",
        "    call halt_guest")),
    "diff": ("the distance between a and b, |a - b|", lambda a, b, c: abs(a - b), L(
        "start:", "    mov rax, rdi", "    sub rax, rsi", "    cmp rax, 0", "    jge done", "    neg rax",
        "done:", "    mov rdi, rax", "    call halt_guest")),
    "dist2": ("the square of a - b", lambda a, b, c: (a - b) * (a - b), L(
        "start:", "    mov rax, rdi", "    sub rax, rsi", "    imul rax, rax", "    mov rdi, rax",
        "    call halt_guest")),
    "between": ("1 if b <= a <= c, else 0", lambda a, b, c: 1 if b <= a <= c else 0, L(
        "start:", "    mov rax, 0", "    cmp rdi, rsi", "    jl done", "    cmp rdi, rdx", "    jg done",
        "    mov rax, 1", "done:", "    mov rdi, rax", "    call halt_guest")),
    "sum_to": ("the sum 1 + 2 + ... + a", lambda a, b, c: a * (a + 1) // 2 if a > 0 else 0, L(
        "start:", "    mov rax, 0", "    mov rcx, 1", "loop:", "    cmp rcx, rdi", "    jg done",
        "    add rax, rcx", "    inc rcx", "    jmp loop", "done:", "    mov rdi, rax",
        "    call halt_guest")),
    "factorial": ("a factorial", lambda a, b, c: __import__("math").factorial(max(a, 0)), L(
        "start:", "    mov rax, 1", "    mov rcx, 2", "loop:", "    cmp rcx, rdi", "    jg done",
        "    imul rax, rcx", "    inc rcx", "    jmp loop", "done:", "    mov rdi, rax",
        "    call halt_guest")),
    "fib": ("the a-th Fibonacci number (fib 0 is 0, fib 1 is 1)", None, L(
        "start:", "    mov rax, 0", "    mov rbx, 1", "    mov rcx, 0", "loop:", "    cmp rcx, rdi",
        "    jge done", "    mov r8, rax", "    add r8, rbx", "    mov rax, rbx", "    mov rbx, r8",
        "    inc rcx", "    jmp loop", "done:", "    mov rdi, rax", "    call halt_guest")),
    "power": ("a to the power b (b >= 0)", lambda a, b, c: a ** b, L(
        "start:", "    mov rax, 1", "    mov rcx, 0", "loop:", "    cmp rcx, rsi", "    jge done",
        "    imul rax, rdi", "    inc rcx", "    jmp loop", "done:", "    mov rdi, rax",
        "    call halt_guest")),
    "gcd": ("the greatest common divisor of a and b (both positive)", None, L(
        "start:", "    mov rax, rdi", "    mov rbx, rsi", "loop:", "    cmp rbx, 0", "    je done",
        "    xor edx, edx", "    div rbx", "    mov rax, rbx", "    mov rbx, rdx", "    jmp loop",
        "done:", "    mov rdi, rax", "    call halt_guest")),
    "modulo": ("a mod b (a >= 0, b > 0)", lambda a, b, c: a % b, L(
        "start:", "    mov rax, rdi", "    mov rbx, rsi", "    xor edx, edx", "    div rbx",
        "    mov rdi, rdx", "    call halt_guest")),
    "avg2": ("the average of a and b, rounded toward zero", lambda a, b, c: int((a + b) / 2), L(
        "start:", "    mov rax, rdi", "    add rax, rsi", "    cqo", "    mov rbx, 2", "    idiv rbx",
        "    mov rdi, rax", "    call halt_guest")),
    "digits": ("the number of decimal digits of a (a > 0)", lambda a, b, c: len(str(a)), L(
        "start:", "    mov rax, rdi", "    mov rcx, 0", "    mov rbx, 10", "loop:", "    xor edx, edx",
        "    div rbx", "    inc rcx", "    cmp rax, 0", "    jne loop", "    mov rdi, rcx",
        "    call halt_guest")),
    "popcount": ("the number of 1 bits in a (a >= 0)", lambda a, b, c: bin(a).count("1"), L(
        "start:", "    mov rax, rdi", "    mov rcx, 0", "loop:", "    cmp rax, 0", "    je done",
        "    mov rbx, rax", "    and rbx, 1", "    add rcx, rbx", "    shr rax, 1", "    jmp loop",
        "done:", "    mov rdi, rcx", "    call halt_guest")),
    "and2": ("a bitwise-and b", lambda a, b, c: a & b, L(
        "start:", "    mov rax, rdi", "    and rax, rsi", "    mov rdi, rax", "    call halt_guest")),
    "xor2": ("a bitwise-xor b", lambda a, b, c: a ^ b, L(
        "start:", "    mov rax, rdi", "    xor rax, rsi", "    mov rdi, rax", "    call halt_guest")),
}


def _fib(n):
    x, y = 0, 1
    for _ in range(n):
        x, y = y, x + y
    return x


def _gcd(a, b):
    while b:
        a, b = b, a % b
    return a


TASKS["fib"] = (TASKS["fib"][0], lambda a, b, c: _fib(a), TASKS["fib"][2])
TASKS["gcd"] = (TASKS["gcd"][0], lambda a, b, c: _gcd(a, b), TASKS["gcd"][2])

# Argument ranges each family is defined on.
DOMAIN = {
    "factorial": (0, 12), "fib": (0, 40), "power": None, "gcd": None, "modulo": None,
    "digits": None, "popcount": (0, 100000), "sum_to": (0, 1000),
}

HOLDOUT = ["cube", "min3", "clamp", "gcd", "digits", "dist2", "between", "power"]

PHRASINGS = [
    "Define a tool named {name} that returns {desc}, then call it with {args}.",
    "Write a tool called {name} that computes {desc}. Then run it with {args}.",
    "Make a tool {name}: it should return {desc}. Use it on {args}.",
    "I need a tool named {name} returning {desc}. Define it and call it with {args}.",
    "Create {name}, a tool that gives {desc}, and tell me what it returns for {args}.",
]


def args_for(family, rng):
    """Arguments inside the family's domain."""
    if family == "factorial":
        return rng.randint(0, 10), 0, 0
    if family == "fib":
        return rng.randint(0, 30), 0, 0
    if family == "power":
        return rng.randint(-5, 9), rng.randint(0, 6), 0
    if family in ("gcd",):
        return rng.randint(1, 500), rng.randint(1, 500), 0
    if family == "modulo":
        return rng.randint(0, 1000), rng.randint(1, 50), 0
    if family == "digits":
        return rng.randint(1, 10 ** rng.randint(1, 9)), 0, 0
    if family == "popcount":
        return rng.randint(0, 100000), 0, 0
    if family == "sum_to":
        return rng.randint(0, 200), 0, 0
    if family == "clamp":
        lo = rng.randint(-50, 50)
        return rng.randint(-100, 100), lo, lo + rng.randint(0, 60)
    if family == "between":
        lo = rng.randint(-50, 50)
        return rng.randint(-100, 100), lo, lo + rng.randint(0, 60)
    return rng.randint(-100, 100), rng.randint(-100, 100), rng.randint(-100, 100)
