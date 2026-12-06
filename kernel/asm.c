/* The guest assembler. Two passes over the text: the first sizes every line
   and places labels, the second encodes. Every encoding's size depends only
   on what pass 1 can see (labels always take 32-bit forms), so the passes
   agree, and a disagreement is reported rather than silently shifting code.

   Encodings follow NASM's choices for the same source (shortest immediate
   form, the accumulator short forms, D1 for a shift by one), so the host
   test can compare bytes with NASM instruction by instruction. Branches to
   labels are always rel32; NASM matches with `near`.

   No libc and no allocation: this file links into the kernel as is. */

#include "asm.h"

#include "abi.h"

#define MAX_SYMS 1024
#define NAME_LEN 48
#define LINE_MAX 256
#define MAX_PENDING 16

enum { SYM_CODE = 1, SYM_DATA, SYM_EQU };

struct sym {
    char name[NAME_LEN];
    int64_t value;
    int kind;
};

static struct sym syms[MAX_SYMS];
static int nsyms;

static struct asm_out *O;
static int pass;
static int cur_line;
static int failed;
static uint32_t code_pos;
static uint32_t data_pos;

static const char *const abi_names[ABI_COUNT] = {
    "putpixel", "fillrect", "getkey", "vsync", "ticks",
    "rand", "fb_width", "fb_height", "halt_guest",
    "map_w", "map_h", "map_cell", "spawn_x", "spawn_y", "spawn_ang",
    "door_open", "sprite_n", "sprite_x", "sprite_y", "sprite_rgb",
    "sprite_hit", "player_at",
};

/* ---------------------------------------------------------------- text */

static int is_space(char c) {
    return c == ' ' || c == '\t' || c == '\r';
}

static int is_digit(char c) {
    return c >= '0' && c <= '9';
}

static int is_ident_start(char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_' || c == '.';
}

static int is_ident(char c) {
    return is_ident_start(c) || is_digit(c);
}

static char lower(char c) {
    return (c >= 'A' && c <= 'Z') ? (char)(c + 32) : c;
}

/* Case-insensitive compare of a NUL-terminated word with a keyword. */
static int ieq(const char *a, const char *kw) {
    while (*a && *kw) {
        if (lower(*a) != *kw) {
            return 0;
        }
        a++;
        kw++;
    }
    return *a == 0 && *kw == 0;
}

static int str_eq(const char *a, const char *b) {
    while (*a && *a == *b) {
        a++;
        b++;
    }
    return *a == *b;
}

static void str_copy(char *dst, const char *src, int cap) {
    int i = 0;
    while (src[i] && i + 1 < cap) {
        dst[i] = src[i];
        i++;
    }
    dst[i] = 0;
}

/* ---------------------------------------------------------------- errors */

static int err_len;

static void err_put(const char *s) {
    while (*s && err_len + 1 < (int)sizeof O->err) {
        O->err[err_len++] = *s++;
    }
    O->err[err_len] = 0;
}

static void err_put_int(long long v) {
    char tmp[24];
    int i = 0;
    unsigned long long u = v < 0 ? (unsigned long long)(-v) : (unsigned long long)v;
    if (v < 0) {
        err_put("-");
    }
    do {
        tmp[i++] = (char)('0' + u % 10);
        u /= 10;
    } while (u);
    char out[24];
    int j = 0;
    while (i) {
        out[j++] = tmp[--i];
    }
    out[j] = 0;
    err_put(out);
}

/* "line N: msg 'tok'". Only the first error is kept. */
static void error2(const char *msg, const char *tok) {
    if (failed) {
        return;
    }
    failed = 1;
    err_len = 0;
    O->err_line = cur_line;
    if (cur_line > 0) {
        err_put("line ");
        err_put_int(cur_line);
        err_put(": ");
    }
    err_put(msg);
    if (tok) {
        err_put(" '");
        err_put(tok);
        err_put("'");
    }
}

static void error(const char *msg) {
    error2(msg, 0);
}

/* ---------------------------------------------------------------- symbols */

static struct sym *find_sym(const char *name) {
    for (int i = 0; i < nsyms; i++) {
        if (str_eq(syms[i].name, name)) {
            return &syms[i];
        }
    }
    return 0;
}

static int abi_id(const char *name) {
    for (int i = 0; i < ABI_COUNT; i++) {
        if (str_eq(abi_names[i], name)) {
            return i;
        }
    }
    return -1;
}

/* ---------------------------------------------------------------- registers */

struct reginfo {
    int num;   /* 0-15 */
    int size;  /* 8, 32, 64 */
    int rex8;  /* spl, bpl, sil, dil need a REX prefix */
};

static int parse_reg(const char *w, struct reginfo *r) {
    static const char *const r64[16] = {"rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi",
                                        "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15"};
    static const char *const r32[16] = {"eax", "ecx", "edx", "ebx", "esp", "ebp", "esi", "edi",
                                        "r8d", "r9d", "r10d", "r11d", "r12d", "r13d", "r14d", "r15d"};
    static const char *const r8[16] = {"al", "cl", "dl", "bl", "spl", "bpl", "sil", "dil",
                                       "r8b", "r9b", "r10b", "r11b", "r12b", "r13b", "r14b", "r15b"};
    for (int i = 0; i < 16; i++) {
        if (ieq(w, r64[i])) {
            r->num = i, r->size = 64, r->rex8 = 0;
            return 1;
        }
        if (ieq(w, r32[i])) {
            r->num = i, r->size = 32, r->rex8 = 0;
            return 1;
        }
        if (ieq(w, r8[i])) {
            r->num = i, r->size = 8, r->rex8 = (i >= 4 && i <= 7);
            return 1;
        }
    }
    return 0;
}

/* Registers the dialect leaves out, so `mov ax, 1` says why. */
static int is_excluded_reg(const char *w) {
    static const char *const names[] = {
        "ax", "bx", "cx", "dx", "si", "di", "sp", "bp", "ah", "bh", "ch", "dh",
        "r8w", "r9w", "r10w", "r11w", "r12w", "r13w", "r14w", "r15w", "rip",
        "cr0", "cr2", "cr3", "cr4", "cr8", "dr0", "dr7", "cs", "ds", "es", "fs", "gs", "ss",
    };
    for (unsigned i = 0; i < sizeof names / sizeof names[0]; i++) {
        if (ieq(w, names[i])) {
            return 1;
        }
    }
    return 0;
}

static int is_reserved_word(const char *w) {
    struct reginfo r;
    return parse_reg(w, &r) || ieq(w, "byte") || ieq(w, "word") || ieq(w, "dword") ||
           ieq(w, "qword") || ieq(w, "ptr");
}

/* ---------------------------------------------------------------- expressions */

/* Parse a sum of terms from *pp up to a terminator (',' ']' or end).
   Terms: decimal, 0x hex, 0b binary, 'c', an equ name, or a label.
   *labelled is set if any term is a label, which pass 1 cannot resolve. */
static int parse_expr(const char **pp, int64_t *value, int *labelled, int stop_at_reg) {
    const char *p = *pp;
    int64_t total = 0;
    int sign = 1;
    int any = 0;
    *labelled = 0;
    for (;;) {
        while (is_space(*p)) {
            p++;
        }
        if (*p == '+' || *p == '-') {
            if (*p == '-') {
                sign = -sign;
            }
            p++;
            continue;
        }
        int64_t v = 0;
        if (is_digit(*p)) {
            if (p[0] == '0' && (p[1] == 'x' || p[1] == 'X')) {
                p += 2;
                int nd = 0;
                for (;; p++, nd++) {
                    char c = lower(*p);
                    if (is_digit(c)) {
                        v = v * 16 + (c - '0');
                    } else if (c >= 'a' && c <= 'f') {
                        v = v * 16 + (c - 'a' + 10);
                    } else if (c == '_') {
                        continue;
                    } else {
                        break;
                    }
                }
                if (nd == 0) {
                    error("bad hex number");
                    return -1;
                }
            } else if (p[0] == '0' && (p[1] == 'b' || p[1] == 'B')) {
                p += 2;
                while (*p == '0' || *p == '1' || *p == '_') {
                    if (*p != '_') {
                        v = v * 2 + (*p - '0');
                    }
                    p++;
                }
            } else {
                while (is_digit(*p) || *p == '_') {
                    if (*p != '_') {
                        v = v * 10 + (*p - '0');
                    }
                    p++;
                }
            }
            if (is_ident(*p)) {
                error("bad number");
                return -1;
            }
        } else if (*p == '\'') {
            if (p[1] == 0 || p[2] != '\'') {
                error("bad character constant");
                return -1;
            }
            v = (unsigned char)p[1];
            p += 3;
        } else if (is_ident_start(*p)) {
            char name[NAME_LEN];
            int n = 0;
            const char *start = p;
            while (is_ident(*p)) {
                if (n + 1 < NAME_LEN) {
                    name[n++] = *p;
                }
                p++;
            }
            name[n] = 0;
            if (stop_at_reg) {
                struct reginfo r;
                if (parse_reg(name, &r)) {
                    p = start;
                    break;
                }
            }
            if (is_excluded_reg(name)) {
                error2("register not in the dialect (64-, 32-, and 8-bit general registers only):",
                       name);
                return -1;
            }
            if (is_reserved_word(name)) {
                error2("register or keyword where a value was expected:", name);
                return -1;
            }
            if (abi_id(name) >= 0) {
                error2("ABI name can only be the target of call:", name);
                return -1;
            }
            struct sym *s = find_sym(name);
            if (s && s->kind == SYM_EQU) {
                v = s->value;
            } else {
                *labelled = 1;
                if (s) {
                    v = s->value;
                } else if (pass == 2) {
                    error2("unknown label", name);
                    return -1;
                } else {
                    v = (int64_t)GUEST_CODE_BASE;
                }
            }
        } else {
            break;
        }
        total += sign * v;
        sign = 1;
        any = 1;
        while (is_space(*p)) {
            p++;
        }
        if (*p != '+' && *p != '-') {
            break;
        }
        if (stop_at_reg) {
            /* Look past the operator: a register ends the expression. */
            const char *q = p + 1;
            while (is_space(*q)) {
                q++;
            }
            char w[8];
            int n = 0;
            while (is_ident(q[n]) && n < 7) {
                w[n] = q[n];
                n++;
            }
            w[n] = 0;
            struct reginfo r;
            if (n && parse_reg(w, &r)) {
                break;
            }
        }
    }
    if (!any) {
        error("expected a value");
        return -1;
    }
    *pp = p;
    *value = total;
    return 0;
}

/* ---------------------------------------------------------------- operands */

enum { OP_REG = 1, OP_MEM, OP_IMM };

struct operand {
    int kind;
    struct reginfo reg; /* OP_REG */
    int base, index, scale; /* OP_MEM, -1 if absent */
    int64_t disp;
    int msize;    /* OP_MEM: 8/32/64 from a size keyword, 0 if none */
    int64_t imm;  /* OP_IMM */
    int labelled; /* OP_MEM disp or OP_IMM depends on a label */
    int abi;      /* OP_IMM: ABI id if the operand is an ABI name, else -1 */
};

static int parse_mem(const char *p, struct operand *op) {
    op->kind = OP_MEM;
    op->base = op->index = -1;
    op->scale = 1;
    op->disp = 0;
    op->labelled = 0;
    if (*p != '[') {
        error("expected '['");
        return -1;
    }
    p++;
    int sign = 1;
    for (;;) {
        while (is_space(*p)) {
            p++;
        }
        if (*p == ']') {
            p++;
            break;
        }
        if (*p == '+') {
            p++;
            continue;
        }
        if (*p == '-') {
            sign = -1;
            p++;
            continue;
        }
        char w[NAME_LEN];
        int n = 0;
        const char *q = p;
        while (is_ident(*q) && n + 1 < NAME_LEN) {
            w[n++] = *q++;
        }
        w[n] = 0;
        struct reginfo r;
        if (n && is_excluded_reg(w)) {
            error2("register not in the dialect (64-, 32-, and 8-bit general registers only):", w);
            return -1;
        }
        if (n && parse_reg(w, &r)) {
            if (r.size != 64) {
                error2("addresses use 64-bit registers:", w);
                return -1;
            }
            if (sign < 0) {
                error("a register in an address cannot be subtracted");
                return -1;
            }
            p = q;
            while (is_space(*p)) {
                p++;
            }
            int scale = 0;
            if (*p == '*') {
                p++;
                while (is_space(*p)) {
                    p++;
                }
                if (*p >= '1' && *p <= '8' && !is_ident(p[1])) {
                    scale = *p - '0';
                    p++;
                }
                if (scale != 1 && scale != 2 && scale != 4 && scale != 8) {
                    error("scale must be 1, 2, 4, or 8");
                    return -1;
                }
            }
            if (!scale && op->base < 0) {
                op->base = r.num;
            } else if (op->index < 0) {
                op->index = r.num;
                op->scale = scale ? scale : 1;
            } else {
                error("too many registers in an address");
                return -1;
            }
            sign = 1;
            continue;
        }
        if (n && p[n] == '*') {
            error("write the scale after the register: [reg*4]");
            return -1;
        }
        int64_t v;
        int lab;
        if (parse_expr(&p, &v, &lab, 1) != 0) {
            return -1;
        }
        op->disp += sign * v;
        op->labelled |= lab;
        sign = 1;
    }
    while (is_space(*p)) {
        p++;
    }
    if (*p) {
        error2("unexpected text after ']':", p);
        return -1;
    }
    if (op->index == 4) {
        if (op->scale == 1 && op->base != 4) {
            int t = op->base;
            op->base = op->index;
            op->index = t;
        } else {
            error("rsp cannot be an index register");
            return -1;
        }
    }
    if (op->disp > 0x7fffffffll || op->disp < -0x80000000ll) {
        error("displacement does not fit 32 bits");
        return -1;
    }
    return 0;
}

static int parse_operand(char *text, struct operand *op) {
    while (is_space(*text)) {
        text++;
    }
    int n = 0;
    while (text[n]) {
        n++;
    }
    while (n > 0 && is_space(text[n - 1])) {
        text[--n] = 0;
    }
    op->abi = -1;
    op->msize = 0;
    if (!*text) {
        error("missing operand");
        return -1;
    }
    char w[NAME_LEN];
    int k = 0;
    while (is_ident(text[k]) && k + 1 < NAME_LEN) {
        w[k] = text[k];
        k++;
    }
    w[k] = 0;
    int msize = 0;
    if (ieq(w, "byte")) {
        msize = 8;
    } else if (ieq(w, "dword")) {
        msize = 32;
    } else if (ieq(w, "qword")) {
        msize = 64;
    } else if (ieq(w, "word")) {
        error("16-bit operands are not in the dialect");
        return -1;
    }
    if (msize) {
        text += k;
        while (is_space(*text)) {
            text++;
        }
        if (lower(text[0]) == 'p' && lower(text[1]) == 't' && lower(text[2]) == 'r' &&
            !is_ident(text[3])) {
            text += 3;
            while (is_space(*text)) {
                text++;
            }
        }
        if (*text != '[') {
            error("a size keyword must be followed by a memory operand");
            return -1;
        }
    }
    if (*text == '[') {
        if (parse_mem(text, op) != 0) {
            return -1;
        }
        op->msize = msize;
        return 0;
    }
    struct reginfo r;
    if (parse_reg(text, &r)) {
        op->kind = OP_REG;
        op->reg = r;
        return 0;
    }
    int id = abi_id(text);
    if (id >= 0) {
        op->kind = OP_IMM;
        op->abi = id;
        op->imm = (int64_t)GUEST_TRAMP_ADDR(id);
        op->labelled = 1;
        return 0;
    }
    const char *p = text;
    if (parse_expr(&p, &op->imm, &op->labelled, 0) != 0) {
        return -1;
    }
    while (is_space(*p)) {
        p++;
    }
    if (*p) {
        error2("unexpected text in operand:", p);
        return -1;
    }
    op->kind = OP_IMM;
    return 0;
}

/* ---------------------------------------------------------------- emit */

static void emit8(uint8_t b) {
    if (code_pos >= GUEST_CODE_MAX) {
        error("program is larger than the 1 MiB code window");
        return;
    }
    if (pass == 2) {
        if (code_pos >= O->code_cap) {
            error("code buffer is full");
            return;
        }
        O->code[code_pos] = b;
    }
    code_pos++;
}

static void emit16(uint32_t v) {
    emit8((uint8_t)v);
    emit8((uint8_t)(v >> 8));
}

static void emit32(uint32_t v) {
    emit16(v & 0xffff);
    emit16(v >> 16);
}

static void emit64(uint64_t v) {
    emit32((uint32_t)v);
    emit32((uint32_t)(v >> 32));
}

static int fits8(int64_t v) {
    return v >= -128 && v <= 127;
}

static int fits32(int64_t v) {
    return v >= -0x80000000ll && v <= 0x7fffffffll;
}

/* REX, opcode, ModRM, SIB, displacement. `regf` is the ModRM reg field
   (a register number or an opcode extension); `rm` is a register or memory
   operand. `force_rex` covers spl/bpl/sil/dil in either operand. */
static void emit_op(int w, int force_rex, const uint8_t *opc, int nopc, int regf,
                    const struct operand *rm) {
    int rex = 0x40 | (w ? 8 : 0) | ((regf & 8) ? 4 : 0);
    if (rm->kind == OP_REG) {
        if (rm->reg.num & 8) {
            rex |= 1;
        }
    } else {
        if (rm->index >= 0 && (rm->index & 8)) {
            rex |= 2;
        }
        if (rm->base >= 0 && (rm->base & 8)) {
            rex |= 1;
        }
    }
    if (rex != 0x40 || force_rex) {
        emit8((uint8_t)rex);
    }
    for (int i = 0; i < nopc; i++) {
        emit8(opc[i]);
    }
    int r = regf & 7;
    if (rm->kind == OP_REG) {
        emit8((uint8_t)(0xC0 | (r << 3) | (rm->reg.num & 7)));
        return;
    }
    int scale_bits = rm->scale == 8 ? 3 : rm->scale == 4 ? 2 : rm->scale == 2 ? 1 : 0;
    if (rm->base < 0) {
        /* No base: absolute disp32 through a SIB with base 101. */
        emit8((uint8_t)(0x04 | (r << 3)));
        emit8((uint8_t)((scale_bits << 6) | ((rm->index >= 0 ? rm->index & 7 : 4) << 3) | 5));
        emit32((uint32_t)rm->disp);
        return;
    }
    int mod;
    if (rm->labelled) {
        mod = 2;
    } else if (rm->disp == 0 && (rm->base & 7) != 5) {
        mod = 0;
    } else if (fits8(rm->disp)) {
        mod = 1;
    } else {
        mod = 2;
    }
    if (rm->index >= 0 || (rm->base & 7) == 4) {
        emit8((uint8_t)((mod << 6) | (r << 3) | 4));
        emit8((uint8_t)((scale_bits << 6) | ((rm->index >= 0 ? rm->index & 7 : 4) << 3) |
                        (rm->base & 7)));
    } else {
        emit8((uint8_t)((mod << 6) | (r << 3) | (rm->base & 7)));
    }
    if (mod == 1) {
        emit8((uint8_t)rm->disp);
    } else if (mod == 2) {
        emit32((uint32_t)rm->disp);
    }
}

static void op1(int w, int rex8, uint8_t opc, int regf, const struct operand *rm) {
    emit_op(w, rex8, &opc, 1, regf, rm);
}

static void op2(int w, int rex8, uint8_t a, uint8_t b, int regf, const struct operand *rm) {
    uint8_t opc[2] = {a, b};
    emit_op(w, rex8, opc, 2, regf, rm);
}

/* Short register forms (50+r, B8+r): REX.B for r8-r15, REX.W when asked. */
static void op_plus_reg(int w, int rex8, uint8_t base, int reg) {
    int rex = 0x40 | (w ? 8 : 0) | ((reg & 8) ? 1 : 0);
    if (rex != 0x40 || rex8) {
        emit8((uint8_t)rex);
    }
    emit8((uint8_t)(base + (reg & 7)));
}

/* ---------------------------------------------------------------- instructions */

/* Operand size of a register/memory operand, taking a register partner or
   a size keyword. 0 if it cannot be known. */
static int size_of(const struct operand *a, const struct operand *b) {
    if (a->kind == OP_REG) {
        return a->reg.size;
    }
    if (a->kind == OP_MEM) {
        if (a->msize) {
            return a->msize;
        }
        if (b && b->kind == OP_REG) {
            return b->reg.size;
        }
    }
    return 0;
}

static int rex8_of(const struct operand *a, const struct operand *b) {
    return (a && a->kind == OP_REG && a->reg.rex8) || (b && b->kind == OP_REG && b->reg.rex8);
}

static int need_size(int size) {
    if (!size) {
        error("operand size is unknown; write byte, dword, or qword before '['");
        return -1;
    }
    return 0;
}

static int check_imm_fits(int size, int64_t v) {
    if (size == 8 && (v < -128 || v > 255)) {
        error("immediate does not fit 8 bits");
        return -1;
    }
    if (size == 32 && (v < -0x80000000ll || v > 0xffffffffll)) {
        error("immediate does not fit 32 bits");
        return -1;
    }
    if (size == 64 && !fits32(v)) {
        error("immediate does not fit a sign-extended 32 bits; load it with mov first");
        return -1;
    }
    return 0;
}

static void emit_imm(int size, int64_t v) {
    if (size == 8) {
        emit8((uint8_t)v);
    } else {
        emit32((uint32_t)v);
    }
}

static int same_reg_size(const struct operand *a, const struct operand *b) {
    if (a->kind == OP_REG && b->kind == OP_REG && a->reg.size != b->reg.size) {
        error("operand sizes differ");
        return 0;
    }
    if (a->kind == OP_MEM && a->msize && b->kind == OP_REG && a->msize != b->reg.size) {
        error("operand sizes differ");
        return 0;
    }
    if (b->kind == OP_MEM && b->msize && a->kind == OP_REG && b->msize != a->reg.size) {
        error("operand sizes differ");
        return 0;
    }
    return 1;
}

static void do_mov(struct operand *a, struct operand *b) {
    if (a->kind == OP_IMM) {
        error("cannot move into an immediate");
        return;
    }
    if (b->kind != OP_IMM) {
        if (a->kind == OP_MEM && b->kind == OP_MEM) {
            error("mov cannot take two memory operands");
            return;
        }
        if (!same_reg_size(a, b)) {
            return;
        }
        int size = size_of(a, b);
        if (!size) {
            size = size_of(b, a);
        }
        int w = size == 64;
        if (a->kind == OP_REG && b->kind == OP_MEM) {
            op1(w, rex8_of(a, b), size == 8 ? 0x8A : 0x8B, a->reg.num, b);
        } else {
            op1(w, rex8_of(a, b), size == 8 ? 0x88 : 0x89, b->reg.num, a);
        }
        return;
    }
    int64_t v = b->imm;
    if (a->kind == OP_REG) {
        int size = a->reg.size;
        if (size == 8) {
            if (check_imm_fits(8, v) != 0) {
                return;
            }
            op_plus_reg(0, a->reg.rex8, 0xB0, a->reg.num);
            emit8((uint8_t)v);
        } else if (size == 32) {
            if (check_imm_fits(32, v) != 0) {
                return;
            }
            op_plus_reg(0, 0, 0xB8, a->reg.num);
            emit32((uint32_t)v);
        } else if (b->labelled) {
            /* NASM loads a label with the full imm64 form; so do we, so the
               bytes stay comparable and any address fits. */
            op_plus_reg(1, 0, 0xB8, a->reg.num);
            emit64((uint64_t)v);
        } else if (v >= 0 && v <= 0xffffffffll) {
            /* mov r32, imm32 zero-extends; NASM picks it too. */
            op_plus_reg(0, 0, 0xB8, a->reg.num);
            emit32((uint32_t)v);
        } else if (fits32(v)) {
            op1(1, 0, 0xC7, 0, a);
            emit32((uint32_t)v);
        } else {
            op_plus_reg(1, 0, 0xB8, a->reg.num);
            emit64((uint64_t)v);
        }
        return;
    }
    int size = a->msize;
    if (need_size(size) != 0 || check_imm_fits(size, v) != 0) {
        return;
    }
    op1(size == 64, 0, size == 8 ? 0xC6 : 0xC7, 0, a);
    emit_imm(size, v);
}

/* add or and sub xor cmp: n is the /digit and opcode row. */
static void do_alu(int n, struct operand *a, struct operand *b) {
    uint8_t base = (uint8_t)(n * 8);
    if (a->kind == OP_IMM) {
        error("the first operand cannot be an immediate");
        return;
    }
    if (b->kind != OP_IMM) {
        if (a->kind == OP_MEM && b->kind == OP_MEM) {
            error("two memory operands");
            return;
        }
        if (!same_reg_size(a, b)) {
            return;
        }
        int size = size_of(a, b);
        if (!size) {
            size = size_of(b, a);
        }
        if (a->kind == OP_REG && b->kind == OP_MEM) {
            op1(size == 64, rex8_of(a, b), (uint8_t)(base + (size == 8 ? 2 : 3)), a->reg.num, b);
        } else {
            op1(size == 64, rex8_of(a, b), (uint8_t)(base + (size == 8 ? 0 : 1)), b->reg.num, a);
        }
        return;
    }
    int size = size_of(a, 0);
    if (need_size(size) != 0 || check_imm_fits(size, b->imm) != 0) {
        return;
    }
    int64_t v = b->imm;
    int acc = a->kind == OP_REG && a->reg.num == 0 && !a->reg.rex8;
    if (size == 8) {
        if (acc) {
            emit8((uint8_t)(base + 4));
        } else {
            op1(0, rex8_of(a, 0), 0x80, n, a);
        }
        emit8((uint8_t)v);
    } else if (!b->labelled && fits8(v)) {
        op1(size == 64, 0, 0x83, n, a);
        emit8((uint8_t)v);
    } else if (acc) {
        if (size == 64) {
            emit8(0x48);
        }
        emit8((uint8_t)(base + 5));
        emit32((uint32_t)v);
    } else {
        op1(size == 64, 0, 0x81, n, a);
        emit32((uint32_t)v);
    }
}

static void do_test(struct operand *a, struct operand *b) {
    if (a->kind == OP_IMM) {
        error("the first operand cannot be an immediate");
        return;
    }
    if (b->kind == OP_MEM) {
        struct operand *t = a;
        a = b;
        b = t;
    }
    if (b->kind != OP_IMM) {
        if (!same_reg_size(a, b)) {
            return;
        }
        int size = size_of(a, b);
        op1(size == 64, rex8_of(a, b), size == 8 ? 0x84 : 0x85, b->reg.num, a);
        return;
    }
    int size = size_of(a, 0);
    if (need_size(size) != 0 || check_imm_fits(size, b->imm) != 0) {
        return;
    }
    int acc = a->kind == OP_REG && a->reg.num == 0 && !a->reg.rex8;
    if (acc) {
        if (size == 64) {
            emit8(0x48);
        }
        emit8(size == 8 ? 0xA8 : 0xA9);
    } else {
        op1(size == 64, rex8_of(a, 0), size == 8 ? 0xF6 : 0xF7, 0, a);
    }
    emit_imm(size, b->imm);
}

/* inc dec not neg div idiv: one r/m operand. */
static void do_unary(uint8_t op8, uint8_t op, int n, struct operand *a) {
    if (a->kind == OP_IMM) {
        error("operand must be a register or memory");
        return;
    }
    int size = size_of(a, 0);
    if (need_size(size) != 0) {
        return;
    }
    op1(size == 64, rex8_of(a, 0), size == 8 ? op8 : op, n, a);
}

static void do_shift(int n, struct operand *a, struct operand *b) {
    if (a->kind == OP_IMM) {
        error("operand must be a register or memory");
        return;
    }
    if (b->kind != OP_IMM || b->labelled) {
        error("shift count must be an immediate");
        return;
    }
    int size = size_of(a, 0);
    if (need_size(size) != 0) {
        return;
    }
    if (b->imm < 0 || b->imm > 63) {
        error("shift count must be 0 to 63");
        return;
    }
    if (b->imm == 1) {
        op1(size == 64, rex8_of(a, 0), size == 8 ? 0xD0 : 0xD1, n, a);
    } else {
        op1(size == 64, rex8_of(a, 0), size == 8 ? 0xC0 : 0xC1, n, a);
        emit8((uint8_t)b->imm);
    }
}

static void do_imul(int nops, struct operand *ops) {
    struct operand *d = &ops[0];
    if (d->kind != OP_REG || d->reg.size == 8) {
        error("imul needs a 32- or 64-bit register destination");
        return;
    }
    int w = d->reg.size == 64;
    if (nops == 2 && ops[1].kind != OP_IMM) {
        if (!same_reg_size(d, &ops[1])) {
            return;
        }
        op2(w, 0, 0x0F, 0xAF, d->reg.num, &ops[1]);
        return;
    }
    struct operand *src = nops == 2 ? d : &ops[1];
    struct operand *imm = nops == 2 ? &ops[1] : &ops[2];
    if (src->kind == OP_IMM || imm->kind != OP_IMM) {
        error("imul takes reg, reg/mem, imm");
        return;
    }
    if (!same_reg_size(d, src) || check_imm_fits(w ? 64 : 32, imm->imm) != 0) {
        return;
    }
    if (!imm->labelled && fits8(imm->imm)) {
        op1(w, 0, 0x6B, d->reg.num, src);
        emit8((uint8_t)imm->imm);
    } else {
        op1(w, 0, 0x69, d->reg.num, src);
        emit32((uint32_t)imm->imm);
    }
}

static void do_movx(int sign, int sxd, struct operand *a, struct operand *b) {
    if (a->kind != OP_REG || a->reg.size == 8) {
        error("destination must be a 32- or 64-bit register");
        return;
    }
    if (b->kind == OP_IMM) {
        error("source must be a register or memory");
        return;
    }
    int ssize = b->kind == OP_REG ? b->reg.size : b->msize;
    if (sxd || (sign && ssize == 32)) {
        if (a->reg.size != 64 || (ssize != 32 && ssize != 0)) {
            error("movsxd takes a 64-bit register and a 32-bit source");
            return;
        }
        op1(1, 0, 0x63, a->reg.num, b);
        return;
    }
    if (ssize != 8) {
        error("movzx/movsx take a byte source; write byte before '['");
        return;
    }
    op2(a->reg.size == 64, rex8_of(b, 0), 0x0F, sign ? 0xBE : 0xB6, a->reg.num, b);
}

static int64_t rel_from(int64_t target, int insn_len) {
    return target - (int64_t)(GUEST_CODE_BASE + code_pos + (uint32_t)insn_len);
}

static void do_branch(int kind, int cc, struct operand *a) {
    /* kind: 0 jmp, 1 call, 2 jcc */
    if (a->kind == OP_IMM) {
        if (kind != 1 && a->abi >= 0) {
            error("jump to an ABI name; use call");
            return;
        }
        if (!a->labelled && pass == 2) {
            /* A bare number is an absolute target; allowed but unusual. */
        }
        if (kind == 2) {
            int64_t rel = rel_from(a->imm, 6);
            emit8(0x0F);
            emit8((uint8_t)(0x80 + cc));
            emit32((uint32_t)rel);
        } else {
            int64_t rel = rel_from(a->imm, 5);
            emit8(kind == 1 ? 0xE8 : 0xE9);
            emit32((uint32_t)rel);
        }
        return;
    }
    if (kind == 2) {
        error("conditional jumps take a label");
        return;
    }
    if (a->kind == OP_REG && a->reg.size != 64) {
        error("indirect targets are 64-bit registers");
        return;
    }
    if (a->kind == OP_MEM && a->msize && a->msize != 64) {
        error("indirect targets are qword");
        return;
    }
    op1(0, 0, 0xFF, kind == 1 ? 2 : 4, a);
}

static int cond_code(const char *m) {
    static const struct {
        const char *name;
        int cc;
    } t[] = {
        {"o", 0}, {"no", 1}, {"b", 2}, {"c", 2}, {"nae", 2}, {"ae", 3}, {"nb", 3}, {"nc", 3},
        {"e", 4}, {"z", 4}, {"ne", 5}, {"nz", 5}, {"be", 6}, {"na", 6}, {"a", 7}, {"nbe", 7},
        {"s", 8}, {"ns", 9}, {"p", 10}, {"pe", 10}, {"np", 11}, {"po", 11}, {"l", 12}, {"nge", 12},
        {"ge", 13}, {"nl", 13}, {"le", 14}, {"ng", 14}, {"g", 15}, {"nle", 15},
    };
    if (lower(m[0]) != 'j') {
        return -1;
    }
    for (unsigned i = 0; i < sizeof t / sizeof t[0]; i++) {
        if (ieq(m + 1, t[i].name)) {
            return t[i].cc;
        }
    }
    return -1;
}

/* ---------------------------------------------------------------- data */

static void data8(uint8_t b) {
    if (data_pos >= GUEST_DATA_MAX) {
        error("data is larger than the 1 MiB data window");
        return;
    }
    if (pass == 2) {
        if (data_pos >= O->data_cap) {
            error("data buffer is full");
            return;
        }
        O->data[data_pos] = b;
    }
    data_pos++;
}

static void do_data(int width, char *ops) {
    char *p = ops;
    for (;;) {
        while (is_space(*p)) {
            p++;
        }
        if (!*p) {
            error("data directive needs values");
            return;
        }
        if (*p == '"' || *p == '`') {
            char q = *p++;
            if (width != 1) {
                error("strings are only allowed in db");
                return;
            }
            while (*p && *p != q) {
                data8((uint8_t)*p++);
            }
            if (*p != q) {
                error("unterminated string");
                return;
            }
            p++;
        } else {
            char *end = p;
            int depth = 0;
            while (*end && (depth || *end != ',')) {
                if (*end == '\'') {
                    if (end[1] && end[2] == '\'') {
                        end += 2;
                    }
                }
                end++;
            }
            char save = *end;
            *end = 0;
            const char *q = p;
            int64_t v;
            int lab;
            if (parse_expr(&q, &v, &lab, 0) != 0) {
                return;
            }
            while (is_space(*q)) {
                q++;
            }
            if (*q) {
                error2("unexpected text in data:", q);
                return;
            }
            if (width == 1 && (v < -128 || v > 255)) {
                error("value does not fit a byte");
                return;
            }
            if (width == 2 && (v < -32768 || v > 65535)) {
                error("value does not fit a word");
                return;
            }
            if (width == 4 && (v < -0x80000000ll || v > 0xffffffffll)) {
                error("value does not fit a dword");
                return;
            }
            for (int i = 0; i < width; i++) {
                data8((uint8_t)((uint64_t)v >> (8 * i)));
            }
            *end = save;
            p = end;
        }
        while (is_space(*p)) {
            p++;
        }
        if (*p == ',') {
            p++;
            continue;
        }
        if (*p) {
            error2("unexpected text in data:", p);
        }
        return;
    }
}

static void do_res(int width, char *ops) {
    const char *p = ops;
    int64_t n;
    int lab;
    if (parse_expr(&p, &n, &lab, 0) != 0) {
        return;
    }
    if (lab || n < 0 || n * width > (int64_t)GUEST_DATA_MAX) {
        error("reservation size must be a number that fits the data window");
        return;
    }
    for (int64_t i = 0; i < n * width && !failed; i++) {
        data8(0);
    }
}

/* ---------------------------------------------------------------- lines */

static char pending[MAX_PENDING][NAME_LEN];
static int npending;

static void define(const char *name, int kind, int64_t value) {
    if (pass == 1) {
        if (find_sym(name)) {
            error2("label defined twice:", name);
            return;
        }
        if (nsyms >= MAX_SYMS) {
            error("too many labels");
            return;
        }
        str_copy(syms[nsyms].name, name, NAME_LEN);
        syms[nsyms].kind = kind;
        syms[nsyms].value = value;
        nsyms++;
    } else {
        struct sym *s = find_sym(name);
        if (!s || s->value != value) {
            error2("internal: label moved between passes:", name);
        }
    }
}

static void bind_pending(int kind) {
    for (int i = 0; i < npending; i++) {
        int64_t v = kind == SYM_CODE ? (int64_t)(GUEST_CODE_BASE + code_pos)
                                     : (int64_t)(GUEST_DATA_BASE + data_pos);
        define(pending[i], kind, v);
    }
    npending = 0;
}

/* Split operands on top-level commas (not inside [], quotes). */
static int split_ops(char *s, char **out, int max) {
    int n = 0;
    while (is_space(*s)) {
        s++;
    }
    if (!*s) {
        return 0;
    }
    out[n++] = s;
    int depth = 0;
    char quote = 0;
    for (char *p = s; *p; p++) {
        if (quote) {
            if (*p == quote) {
                quote = 0;
            }
        } else if (*p == '"' || *p == '`') {
            quote = *p;
        } else if (*p == '\'' && p[1] && p[2] == '\'') {
            p += 2;
        } else if (*p == '[') {
            depth++;
        } else if (*p == ']') {
            depth--;
        } else if (*p == ',' && depth == 0) {
            *p = 0;
            if (n >= max) {
                return -1;
            }
            out[n++] = p + 1;
        }
    }
    return n;
}

static void instruction(const char *m, char *rest) {
    char *opt[4];
    int nops = split_ops(rest, opt, 3);
    if (nops < 0) {
        error("too many operands");
        return;
    }
    struct operand ops[3];
    for (int i = 0; i < nops; i++) {
        if (parse_operand(opt[i], &ops[i]) != 0) {
            return;
        }
        if (ops[i].kind == OP_IMM && ops[i].abi >= 0 && !ieq(m, "call")) {
            error2("ABI name can only be the target of call:", abi_names[ops[i].abi]);
            return;
        }
    }

    uint32_t start = code_pos;
    static const struct {
        const char *name;
        int n;
    } alu[] = {{"add", 0}, {"or", 1}, {"and", 4}, {"sub", 5}, {"xor", 6}, {"cmp", 7}};
    int cc = cond_code(m);

#define WANT(k)                                                   \
    do {                                                          \
        if (nops != (k)) {                                        \
            error2("wrong number of operands for", m);            \
            return;                                               \
        }                                                         \
    } while (0)

    if (ieq(m, "mov")) {
        WANT(2);
        do_mov(&ops[0], &ops[1]);
    } else if (ieq(m, "lea")) {
        WANT(2);
        if (ops[0].kind != OP_REG || ops[0].reg.size != 64 || ops[1].kind != OP_MEM) {
            error("lea takes a 64-bit register and a memory operand");
            return;
        }
        op1(1, 0, 0x8D, ops[0].reg.num, &ops[1]);
    } else if (ieq(m, "movzx")) {
        WANT(2);
        do_movx(0, 0, &ops[0], &ops[1]);
    } else if (ieq(m, "movsx")) {
        WANT(2);
        do_movx(1, 0, &ops[0], &ops[1]);
    } else if (ieq(m, "movsxd")) {
        WANT(2);
        do_movx(1, 1, &ops[0], &ops[1]);
    } else if (ieq(m, "test")) {
        WANT(2);
        do_test(&ops[0], &ops[1]);
    } else if (ieq(m, "inc")) {
        WANT(1);
        do_unary(0xFE, 0xFF, 0, &ops[0]);
    } else if (ieq(m, "dec")) {
        WANT(1);
        do_unary(0xFE, 0xFF, 1, &ops[0]);
    } else if (ieq(m, "not")) {
        WANT(1);
        do_unary(0xF6, 0xF7, 2, &ops[0]);
    } else if (ieq(m, "neg")) {
        WANT(1);
        do_unary(0xF6, 0xF7, 3, &ops[0]);
    } else if (ieq(m, "div")) {
        WANT(1);
        do_unary(0xF6, 0xF7, 6, &ops[0]);
    } else if (ieq(m, "idiv")) {
        WANT(1);
        do_unary(0xF6, 0xF7, 7, &ops[0]);
    } else if (ieq(m, "shl") || ieq(m, "sal")) {
        WANT(2);
        do_shift(4, &ops[0], &ops[1]);
    } else if (ieq(m, "shr")) {
        WANT(2);
        do_shift(5, &ops[0], &ops[1]);
    } else if (ieq(m, "sar")) {
        WANT(2);
        do_shift(7, &ops[0], &ops[1]);
    } else if (ieq(m, "imul")) {
        if (nops != 2 && nops != 3) {
            error("imul takes two or three operands");
            return;
        }
        do_imul(nops, ops);
    } else if (ieq(m, "jmp")) {
        WANT(1);
        do_branch(0, 0, &ops[0]);
    } else if (ieq(m, "call")) {
        WANT(1);
        do_branch(1, 0, &ops[0]);
    } else if (cc >= 0) {
        WANT(1);
        do_branch(2, cc, &ops[0]);
    } else if (ieq(m, "ret")) {
        WANT(0);
        emit8(0xC3);
    } else if (ieq(m, "nop")) {
        WANT(0);
        emit8(0x90);
    } else if (ieq(m, "cqo")) {
        WANT(0);
        emit8(0x48);
        emit8(0x99);
    } else if (ieq(m, "cdq")) {
        WANT(0);
        emit8(0x99);
    } else if (ieq(m, "push") || ieq(m, "pop")) {
        WANT(1);
        int push = ieq(m, "push");
        if (ops[0].kind == OP_REG) {
            if (ops[0].reg.size != 64) {
                error("push and pop take 64-bit registers");
                return;
            }
            op_plus_reg(0, 0, push ? 0x50 : 0x58, ops[0].reg.num);
        } else if (push && ops[0].kind == OP_IMM) {
            if (!fits32(ops[0].imm)) {
                error("push immediate must fit a sign-extended 32 bits");
                return;
            }
            if (!ops[0].labelled && fits8(ops[0].imm)) {
                emit8(0x6A);
                emit8((uint8_t)ops[0].imm);
            } else {
                emit8(0x68);
                emit32((uint32_t)ops[0].imm);
            }
        } else {
            error("push and pop take a 64-bit register");
            return;
        }
    } else {
        int known = 0;
        for (unsigned i = 0; i < sizeof alu / sizeof alu[0]; i++) {
            if (ieq(m, alu[i].name)) {
                WANT(2);
                do_alu(alu[i].n, &ops[0], &ops[1]);
                known = 1;
                break;
            }
        }
        if (!known) {
            error2("unknown or forbidden instruction", m);
            return;
        }
    }
#undef WANT

    if (pass == 2 && !failed) {
        if (O->nlines >= O->lines_cap) {
            error("line table is full");
            return;
        }
        O->lines[O->nlines].off = start;
        O->lines[O->nlines].len = code_pos - start;
        O->lines[O->nlines].line = (uint32_t)cur_line;
        O->nlines++;
    }
}

static void statement(char *s) {
    /* Label(s) at the start: "name:" */
    for (;;) {
        while (is_space(*s)) {
            s++;
        }
        int n = 0;
        while (is_ident(s[n])) {
            n++;
        }
        if (n == 0 || s[n] != ':') {
            break;
        }
        if (n >= NAME_LEN) {
            error("label name is too long");
            return;
        }
        s[n] = 0;
        if (is_reserved_word(s) || is_excluded_reg(s) || abi_id(s) >= 0) {
            error2("label name is a register, keyword, or ABI name:", s);
            return;
        }
        if (npending >= MAX_PENDING) {
            error("too many labels on one spot");
            return;
        }
        str_copy(pending[npending++], s, NAME_LEN);
        s += n + 1;
    }
    if (!*s) {
        return;
    }
    char word[NAME_LEN];
    int n = 0;
    while (is_ident(s[n]) && n + 1 < NAME_LEN) {
        word[n] = s[n];
        n++;
    }
    word[n] = 0;
    if (n == 0) {
        error2("expected an instruction:", s);
        return;
    }
    char *rest = s + n;

    /* "name equ value" */
    char *q = rest;
    while (is_space(*q)) {
        q++;
    }
    if (lower(q[0]) == 'e' && lower(q[1]) == 'q' && lower(q[2]) == 'u' && is_space(q[3])) {
        if (npending) {
            error("a label cannot sit on an equ line");
            return;
        }
        const char *p = q + 4;
        int64_t v;
        int lab;
        if (parse_expr(&p, &v, &lab, 0) != 0) {
            return;
        }
        if (lab) {
            error("equ takes a number, not a label");
            return;
        }
        define(word, SYM_EQU, v);
        return;
    }

    int dw = ieq(word, "db") ? 1 : ieq(word, "dw") ? 2 : ieq(word, "dd") ? 4 : ieq(word, "dq") ? 8 : 0;
    int rw = ieq(word, "resb") ? 1 : ieq(word, "resq") ? 8 : 0;
    if (dw || rw) {
        bind_pending(SYM_DATA);
        if (dw) {
            do_data(dw, rest);
        } else {
            do_res(rw, rest);
        }
        return;
    }
    bind_pending(SYM_CODE);
    instruction(word, rest);
}

static void run_pass(const char *src) {
    code_pos = 0;
    data_pos = 0;
    npending = 0;
    cur_line = 0;
    const char *p = src;
    while (*p && !failed) {
        cur_line++;
        char line[LINE_MAX];
        int n = 0;
        char quote = 0;
        int too_long = 0;
        while (*p && *p != '\n') {
            char c = *p++;
            if (quote) {
                if (c == quote) {
                    quote = 0;
                }
            } else if (c == '"' || c == '`') {
                quote = c;
            } else if (c == ';') {
                while (*p && *p != '\n') {
                    p++;
                }
                break;
            }
            if (n + 1 < LINE_MAX) {
                line[n++] = c;
            } else {
                too_long = 1;
            }
        }
        if (*p == '\n') {
            p++;
        }
        line[n] = 0;
        if (too_long) {
            error("line is too long");
            return;
        }
        statement(line);
    }
    if (!failed) {
        cur_line = 0;
        bind_pending(SYM_CODE);
    }
}

int asm_assemble(const char *src, struct asm_out *out) {
    O = out;
    failed = 0;
    nsyms = 0;
    out->err[0] = 0;
    out->err_line = 0;
    out->code_len = out->data_len = out->nlines = 0;
    out->entry = 0;

    pass = 1;
    run_pass(src);
    if (failed) {
        return -1;
    }
    uint32_t code1 = code_pos, data1 = data_pos;
    pass = 2;
    run_pass(src);
    if (failed) {
        return -1;
    }
    if (code_pos != code1 || data_pos != data1) {
        cur_line = 0;
        error("internal: passes disagree on size (an equ used before it is defined?)");
        return -1;
    }
    struct sym *start = find_sym("start");
    if (!start || start->kind != SYM_CODE) {
        cur_line = 0;
        error("no start label");
        return -1;
    }
    out->entry = (uint64_t)start->value;
    out->code_len = code_pos;
    out->data_len = data_pos;
    return 0;
}

/* ---------------------------------------------------------------- scan */

static int forbidden_at(const uint8_t *b, uint32_t len) {
    uint32_t i = 0;
    while (i < len && (b[i] == 0x66 || b[i] == 0xF2 || b[i] == 0xF3 || (b[i] & 0xF0) == 0x40)) {
        i++;
    }
    if (i >= len) {
        return 0;
    }
    uint8_t op = b[i];
    switch (op) {
    case 0xCC: case 0xCD: case 0xCE: case 0xCF: /* int3 int into iret */
    case 0xFA: case 0xFB: case 0xF4:            /* cli sti hlt */
    case 0xE4: case 0xE5: case 0xE6: case 0xE7: /* in/out imm */
    case 0xEC: case 0xED: case 0xEE: case 0xEF: /* in/out dx */
    case 0x6C: case 0x6D: case 0x6E: case 0x6F: /* ins/outs */
        return 1;
    case 0x0F:
        if (i + 1 >= len) {
            return 1;
        }
        switch (b[i + 1]) {
        case 0x00: /* sldt str lldt ltr verr verw */
        case 0x01: /* lgdt lidt invlpg swapgs ... */
        case 0x05: case 0x07: case 0x34: case 0x35: /* syscall sysret sysenter sysexit */
        case 0x06: case 0x08: case 0x09:            /* clts invd wbinvd */
        case 0x0B:                                   /* ud2 */
        case 0x20: case 0x21: case 0x22: case 0x23: /* mov cr/dr */
        case 0x30: case 0x32:                        /* wrmsr rdmsr */
            return 1;
        default:
            return 0;
        }
    default:
        return 0;
    }
}

int asm_scan_forbidden(struct asm_out *out) {
    for (uint32_t i = 0; i < out->nlines; i++) {
        const struct asm_line *l = &out->lines[i];
        if (l->off + l->len > out->code_len) {
            O = out;
            failed = 0;
            cur_line = 0;
            error("line table points past the code");
            return -1;
        }
        if (forbidden_at(out->code + l->off, l->len)) {
            O = out;
            failed = 0;
            cur_line = (int)l->line;
            error("forbidden instruction encoding");
            return -1;
        }
    }
    return 0;
}

uint32_t asm_line_for(const struct asm_out *out, uint64_t rip) {
    if (rip < GUEST_CODE_BASE) {
        return 0;
    }
    uint64_t off = rip - GUEST_CODE_BASE;
    uint32_t lo = 0, hi = out->nlines;
    while (lo < hi) {
        uint32_t mid = (lo + hi) / 2;
        const struct asm_line *l = &out->lines[mid];
        if (off < l->off) {
            hi = mid;
        } else if (off >= (uint64_t)l->off + l->len) {
            lo = mid + 1;
        } else {
            return l->line;
        }
    }
    return 0;
}
