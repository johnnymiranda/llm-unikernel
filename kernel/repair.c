/* The repair loop (docs/DESIGN.md, Repair loop). Run a listing; when it
   fails to assemble, faults, or times out, write the short prompt the model
   will see, take a one-line patch, reassemble the whole listing, and run it
   again. At most REPAIR_ROUNDS runs.

   Patches are scripted for now: `;patch N: text` comment lines at the end of
   a listing, used in order, one per failed round. `N` may be omitted
   (`;patch : text`) to mean the line the failure names. The model takes the
   script's place in phase 8 behind the same patch_fn.

   Every applied patch is emitted on the serial port as a repair pair, the
   record docs/TRAINING.md defines, once the next run shows whether it fixed
   the failure: `repair-pair {json}`. */

#include "repair.h"

#include "abi.h"
#include "console.h"
#include "guest.h"
#include "hal.h"
#include "mem.h"
#include "string.h"

#define SRC_PAGES 16 /* 64 KiB listings */
#define SRC_MAX (SRC_PAGES * PAGE_SIZE)

/* ------------------------------------------------------------ text */

static void str_copy_n(char *dst, const char *src, uint32_t cap) {
    uint32_t i = 0;
    while (src[i] && i + 1 < cap) {
        dst[i] = src[i];
        i++;
    }
    dst[i] = 0;
}

struct buf {
    char *p;
    uint32_t len, cap;
};

static void put(struct buf *b, const char *s) {
    while (*s && b->len + 1 < b->cap) {
        b->p[b->len++] = *s++;
    }
    b->p[b->len] = 0;
}

static void put_u(struct buf *b, uint64_t v, int hex) {
    char tmp[24];
    int i = 0;
    do {
        tmp[i++] = "0123456789abcdef"[v % (hex ? 16 : 10)];
        v /= hex ? 16 : 10;
    } while (v);
    char out[26];
    int j = 0;
    if (hex) {
        out[j++] = '0';
        out[j++] = 'x';
    }
    while (i) {
        out[j++] = tmp[--i];
    }
    out[j] = 0;
    put(b, out);
}

/* Split off the `;patch` lines and return the listing without them. */
static int parse_patches(const char *src, char *code, uint32_t cap, struct patch *patches, int max) {
    int n = 0;
    uint32_t len = 0;
    while (*src) {
        const char *line = src;
        while (*src && *src != '\n') {
            src++;
        }
        uint32_t ll = (uint32_t)(src - line);
        if (*src == '\n') {
            src++;
        }
        if (ll >= 7 && strncmp(line, ";patch ", 7) == 0) {
            if (n < max) {
                const char *p = line + 7;
                const char *end = line + ll;
                uint32_t num = 0;
                while (p < end && *p >= '0' && *p <= '9') {
                    num = num * 10 + (uint32_t)(*p++ - '0');
                }
                while (p < end && *p == ' ') {
                    p++;
                }
                if (p < end && *p == ':') {
                    p++;
                }
                while (p < end && *p == ' ') {
                    p++;
                }
                patches[n].line = num;
                uint32_t k = 0;
                while (p < end && *p != '\r' && k + 1 < sizeof patches[n].text) {
                    patches[n].text[k++] = *p++;
                }
                patches[n].text[k] = 0;
                n++;
            }
            continue;
        }
        for (uint32_t i = 0; i <= ll && len + 1 < cap; i++) {
            code[len++] = (i < ll) ? line[i] : '\n';
        }
    }
    /* Drop the newline added after a last line that had none. */
    code[len] = 0;
    return n;
}

/* Replace line `n` (1-based) of src with text, into dst. Returns -1 if src
   has fewer lines. */
static int replace_line(const char *src, uint32_t n, const char *text, char *dst, uint32_t cap) {
    uint32_t line = 1, len = 0;
    int done = 0;
    while (*src || (!done && line == n)) {
        if (line == n && !done) {
            /* Keep the old line's indentation so listings stay readable. */
            const char *s = src;
            while (*s == ' ' || *s == '\t') {
                if (len + 1 < cap) {
                    dst[len++] = *s;
                }
                s++;
            }
            for (const char *t = text; *t && len + 1 < cap; t++) {
                dst[len++] = *t;
            }
            while (*src && *src != '\n') {
                src++;
            }
            done = 1;
        }
        if (!*src) {
            break;
        }
        char c = *src++;
        if (len + 1 < cap) {
            dst[len++] = c;
        }
        if (c == '\n') {
            line++;
        }
    }
    dst[len] = 0;
    return done ? 0 : -1;
}

/* ------------------------------------------------------------ prompts */

static const char *vector_name(const struct guest_report *r) {
    if (r->stage == GUEST_STAGE_ASSEMBLE) {
        return "ASM";
    }
    if (r->result.exit == GUEST_TIMEOUT) {
        return "TIMEOUT";
    }
    return sandbox_vector_name(r->result.vector);
}

/* Set while describing a failure for the tool registry: a tool ends by
   calling halt_guest and is fixed by redefining it, not by a line patch. */
static int for_tool;

static const char *hint(const struct guest_report *r) {
    const struct guest_result *g = &r->result;
    if (g->exit == GUEST_TIMEOUT) {
        return for_tool ? "the program never reached halt_guest; a loop does not end."
                        : "the program ran 2 seconds without calling vsync.";
    }
    switch (g->vector) {
    case 14:
        if (g->err & 0x10) {
            return "only the code window at 0x40000000 is executable.";
        }
        if (g->cr2 < 0x1000) {
            return "that address is null; nothing is mapped at 0.";
        }
        if (g->cr2 >= GUEST_STACK_BASE - 0x10000 && g->cr2 < GUEST_STACK_BASE) {
            return "the 64 KiB stack at 0x40200000 overflowed; look for unbounded recursion.";
        }
        if ((g->err & 0x2) && g->cr2 >= GUEST_CODE_BASE && g->cr2 < GUEST_CODE_BASE + GUEST_CODE_MAX) {
            return "only the data window at 0x40100000 and the stack at 0x40200000 are writable.";
        }
        return "a guest may touch only its code at 0x40000000, its data at 0x40100000, and its "
               "stack at 0x40200000. draw with fillrect and putpixel.";
    case 0:
        return "the divisor is zero, or the quotient does not fit.";
    case 6:
        return "that is not a valid instruction.";
    case 13:
        return "general protection fault: a privileged or non-canonical access.";
    default:
        return "the program faulted.";
    }
}

/* The prompt the model will get. Short and concrete. */
static void build_prompt(struct buf *b, const char *src, const struct guest_report *r) {
    char text[128];
    if (r->stage == GUEST_STAGE_ASSEMBLE) {
        put(b, "program did not assemble.\n");
        if (r->line) {
            guest_source_line(src, r->line, text, sizeof text);
            put(b, "line ");
            put_u(b, r->line, 0);
            put(b, ": ");
            put(b, text);
            put(b, "\n");
        }
        /* The assembler's message without its own "line N: " prefix. */
        const char *m = r->message;
        if (strncmp(m, "line ", 5) == 0) {
            while (*m && *m != ':') {
                m++;
            }
            if (*m == ':') {
                m += 2;
            }
        }
        put(b, m);
        put(b, "\n");
    } else {
        put(b, "program failed.\n");
        if (r->line) {
            guest_source_line(src, r->line, text, sizeof text);
            put(b, "line ");
            put_u(b, r->line, 0);
            put(b, ": ");
            put(b, text);
            put(b, "\n");
        } else {
            put(b, "rip ");
            put_u(b, r->result.rip, 1);
            put(b, " is outside the code.\n");
        }
        if (r->result.exit == GUEST_TIMEOUT) {
            put(b, "timeout\n");
        } else {
            put(b, "vector ");
            put(b, vector_name(r));
            if (r->result.vector == 14) {
                put(b, "  cr2 ");
                put_u(b, r->result.cr2, 1);
            }
            put(b, "\n");
        }
        put(b, hint(r));
        put(b, "\n");
    }
    if (for_tool) {
        put(b, "fix the listing and call define_tool again.");
    } else if (r->line) {
        put(b, "emit a replacement for line ");
        put_u(b, r->line, 0);
        put(b, ", nothing else.");
    } else {
        put(b, "emit \"N: text\" to replace line N, nothing else.");
    }
}

void repair_describe(const char *src, const struct guest_report *r, char *out, uint32_t cap) {
    struct buf b = {out, 0, cap};
    out[0] = 0;
    for_tool = 1;
    build_prompt(&b, src, r);
    for_tool = 0;
}

/* ------------------------------------------------------------ JSON out */

static void ser(const char *s) {
    while (*s) {
        hal_serial_putc(*s++);
    }
}

static void ser_json_string(const char *s) {
    hal_serial_putc('"');
    for (; *s; s++) {
        unsigned char c = (unsigned char)*s;
        if (c == '"' || c == '\\') {
            hal_serial_putc('\\');
            hal_serial_putc((char)c);
        } else if (c == '\n') {
            ser("\\n");
        } else if (c == '\t') {
            ser("\\t");
        } else if (c < 0x20) {
            ser("\\u00");
            hal_serial_putc("0123456789abcdef"[c >> 4]);
            hal_serial_putc("0123456789abcdef"[c & 15]);
        } else {
            hal_serial_putc((char)c);
        }
    }
    hal_serial_putc('"');
}

static void ser_u(uint64_t v, int hex) {
    char tmp[32];
    struct buf b = {tmp, 0, sizeof tmp};
    tmp[0] = 0;
    put_u(&b, v, hex);
    ser(tmp);
}

struct pending_pair {
    int valid;
    int round;
    char vector[8];
    uint64_t cr2, err;
    uint32_t line;
    char text[128];
    char repair[128];
    uint32_t patch_line;
};

static void emit_pair(const char *about, const char *broken, const char *prompt,
                      const struct pending_pair *p, int fixed) {
    ser("repair-pair {\"prompt\": ");
    ser_json_string(about);
    ser(", \"program\": ");
    ser_json_string(broken);
    ser(", \"fault\": {\"vector\": ");
    ser_json_string(p->vector);
    ser(", \"cr2\": \"");
    ser_u(p->cr2, 1);
    ser("\", \"err\": \"");
    ser_u(p->err, 1);
    ser("\", \"line\": ");
    ser_u(p->line, 0);
    ser(", \"text\": ");
    ser_json_string(p->text);
    ser("}, \"repair_prompt\": ");
    ser_json_string(prompt);
    ser(", \"repair\": ");
    ser_json_string(p->repair);
    ser(", \"repair_line\": ");
    ser_u(p->patch_line, 0);
    ser(", \"round\": ");
    ser_u((uint64_t)p->round, 0);
    ser(", \"fixed\": ");
    ser(fixed ? "true" : "false");
    ser("}\r\n");
}

/* ------------------------------------------------------------ loop */

static int ok(const struct guest_report *r) {
    return r->stage == GUEST_STAGE_RUN &&
           (r->result.exit == GUEST_HALT || r->result.exit == GUEST_FRAMES);
}


int repair_run(const char *name, const char *about, const char *listing, patch_fn next,
               void *ctx, struct repair_summary *sum) {
    memset(sum, 0, sizeof *sum);
    char *src = page_alloc(SRC_PAGES);
    char *work = page_alloc(SRC_PAGES);
    char *prev = page_alloc(SRC_PAGES);
    char *prompt = page_alloc(1);
    if (!src || !work || !prev || !prompt) {
        page_free(src, SRC_PAGES);
        page_free(work, SRC_PAGES);
        page_free(prev, SRC_PAGES);
        page_free(prompt, 1);
        return -1;
    }
    struct patch script[REPAIR_ROUNDS + 2];
    struct scripted sc = {script, 0, 0};
    sc.n = parse_patches(listing, src, SRC_MAX, script, REPAIR_ROUNDS + 2);
    if (!next) {
        next = repair_scripted;
        ctx = &sc;
    }

    struct pending_pair pend;
    pend.valid = 0;
    char pend_prompt[512];
    struct guest_report rep;
    for (int round = 1; round <= REPAIR_ROUNDS; round++) {
        sum->rounds = round;
        console_set_color(COL_DIM);
        kprintf("repair     %s: round %d\n", name, round);
        console_set_color(COL_FG);
        guest_run_limited(src, REPAIR_FRAMES, &rep);
        if (pend.valid) {
            /* Strict: a pair is "fixed" only if the patched listing then
               runs clean. A patch that trades one fault for another is not
               a training target. */
            emit_pair(about, prev, pend_prompt, &pend, ok(&rep));
            pend.valid = 0;
        }
        if (ok(&rep)) {
            sum->fixed = 1;
            break;
        }
        guest_print_report(name, src, &rep);
        if (rep.stage == GUEST_STAGE_MEMORY) {
            break;
        }
        struct buf pb = {prompt, 0, (uint32_t)PAGE_SIZE};
        prompt[0] = 0;
        build_prompt(&pb, src, &rep);
        console_set_color(COL_DIM);
        console_write(prompt);
        console_putc('\n');
        console_set_color(COL_FG);
        if (round == REPAIR_ROUNDS) {
            break;
        }
        struct patch p;
        if (next(ctx, round, prompt, rep.line, &p) != 0) {
            kprintf("repair     %s: no patch for round %d\n", name, round);
            break;
        }
        if (p.line == 0) {
            p.line = rep.line;
        }
        if (p.line == 0 || replace_line(src, p.line, p.text, work, SRC_MAX) != 0) {
            kprintf("repair     %s: patch names no line in the listing\n", name);
            break;
        }
        console_set_color(COL_AMBER);
        kprintf("patch      line %u: %s\n", p.line, p.text);
        console_set_color(COL_FG);

        /* Remember what the pair needs; it is emitted after the next run. */
        pend.valid = 1;
        pend.round = round;
        str_copy_n(pend.vector, vector_name(&rep), sizeof pend.vector);
        pend.cr2 = rep.result.cr2;
        pend.err = rep.result.err;
        pend.line = rep.line;
        pend.text[0] = 0;
        if (rep.line) {
            guest_source_line(src, rep.line, pend.text, sizeof pend.text);
        }
        str_copy_n(pend.repair, p.text, sizeof pend.repair);
        pend.patch_line = p.line;
        str_copy_n(pend_prompt, prompt, sizeof pend_prompt);
        memcpy(prev, src, SRC_MAX);
        memcpy(src, work, SRC_MAX);
        sum->patches++;
    }
    if (sum->fixed) {
        console_set_color(COL_GOOD);
        if (rep.result.exit == GUEST_FRAMES) {
            kprintf("repair     %s: runs %u frames clean after %d patches\n", name,
                    (unsigned)REPAIR_FRAMES, sum->patches);
        } else {
            kprintf("repair     %s: halts clean after %d patches\n", name, sum->patches);
        }
    } else {
        console_set_color(COL_RED);
        kprintf("repair     %s: still failing after %d rounds\n", name, sum->rounds);
    }
    console_set_color(COL_FG);
    page_free(src, SRC_PAGES);
    page_free(work, SRC_PAGES);
    page_free(prev, SRC_PAGES);
    page_free(prompt, 1);
    return 0;
}

int repair_scripted(void *ctx, int round, const char *prompt, uint32_t fault_line,
                    struct patch *out) {
    struct scripted *s = ctx;
    (void)round;
    (void)prompt;
    (void)fault_line;
    if (s->next >= s->n) {
        return -1;
    }
    *out = s->patches[s->next++];
    return 0;
}
