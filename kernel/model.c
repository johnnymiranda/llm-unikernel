/* The model in the shell: bind the "model" boot module to the engine, and
   the ask / chat commands that stream its tokens to the console.

   Built without SSE like the rest of the kernel; the engine behind
   include/llm.h does the floating point. */

#include "model.h"

#include "console.h"
#include "hal.h"
#include "llm.h"
#include "mem.h"
#include "string.h"

int shell_readline(char *line, int cap);

static struct llm *M;
static const char *why = "no module named model";
static const struct boot_module *mod;
static uint32_t pos; /* tokens in the KV cache */
static uint32_t temp_milli = 700, top_k = 20, top_p_milli = 800; /* Qwen3's non-thinking defaults */
static uint64_t rng;
static char status_text[64];

static void *alloc_pages(uint64_t bytes) {
    uint64_t pages = (bytes + PAGE_SIZE - 1) / PAGE_SIZE;
    void *p = page_alloc(pages);
    if (p) {
        memset(p, 0, pages * PAGE_SIZE);
    }
    return p;
}

static void free_pages(void *p, uint64_t bytes) {
    page_free(p, (bytes + PAGE_SIZE - 1) / PAGE_SIZE);
}

static const struct llm_alloc allocator = {alloc_pages, free_pages};

static uint64_t rdtsc(void) {
    uint32_t lo, hi;
    __asm__ volatile("rdtsc" : "=a"(lo), "=d"(hi));
    return ((uint64_t)hi << 32) | lo;
}

void model_init(const struct boot_info *info) {
    for (int i = 0; i < info->module_count; i++) {
        if (strcmp(info->modules[i].name, "model") == 0) {
            mod = &info->modules[i];
        }
    }
    if (!mod) {
        return;
    }
    if (!(hal_fpu_init() & HAL_FPU_AVX2_FMA)) {
        why = "the engine needs AVX2 and FMA; on Proxmox use CPU type host";
        return;
    }
    /* K and V are two allocations of half the budget each, so the largest
       free range bounds it; leave half of RAM for everything else. */
    uint64_t budget = mem_largest_free() * 2;
    if (budget > mem_free_bytes() / 2) {
        budget = mem_free_bytes() / 2;
    }
    if (llm_open(&M, (const void *)(uintptr_t)mod->start, mod->end - mod->start, 0, budget,
                 &allocator, &why) != 0) {
        M = 0;
        return;
    }
    rng = rdtsc() | 1;
    const struct llm_header *h = llm_info(M);
    char *s = status_text;
    const char *t = "  qwen3 ";
    while (*t) {
        *s++ = *t++;
    }
    /* "  qwen3 28L 1024d  ctx 4096" without snprintf */
    uint32_t vals[3] = {h->n_layers, h->dim, llm_ctx_len(M)};
    const char *sfx[3] = {"L ", "d  ctx ", ""};
    for (int k = 0; k < 3; k++) {
        char tmp[12];
        int n = 0;
        uint32_t v = vals[k];
        do {
            tmp[n++] = (char)('0' + v % 10);
            v /= 10;
        } while (v);
        while (n) {
            *s++ = tmp[--n];
        }
        for (const char *q = sfx[k]; *q; q++) {
            *s++ = *q;
        }
    }
    *s = 0;
    console_status(status_text);
}

void model_line(void) {
    if (M) {
        const struct llm_header *h = llm_info(M);
        uint32_t ctx = llm_ctx_len(M);
        uint64_t kv = (uint64_t)h->n_layers * h->n_kv_heads * h->head_dim * 2 * 4 * ctx;
        console_set_color(COL_GOOD);
        kprintf("model      qwen3 %u layers, dim %u, vocab %u, ctx %u, kv %llu MiB, %llu MiB "
                "of weights\n", h->n_layers, h->dim, h->vocab, ctx, (unsigned long long)(kv >> 20),
                (unsigned long long)((mod->end - mod->start) >> 20));
        console_set_color(COL_FG);
    } else if (mod) {
        console_set_color(COL_RED);
        kprintf("model      not loaded: %s\n", why);
        console_set_color(COL_FG);
    } else {
        console_write("model      not loaded (boot with a module named model)\n");
    }
}

/* ------------------------------------------------------------ output */

/* Console output for token bytes: UTF-8 decoded across token boundaries,
   common typography folded to ASCII (the font is ASCII), anything else '?'. */
static uint32_t u8_cp, u8_need;

static void put_cp(uint32_t cp) {
    switch (cp) {
    case 0x2018: case 0x2019: case 0x2032:
        console_putc('\'');
        return;
    case 0x201C: case 0x201D: case 0x2033:
        console_putc('"');
        return;
    case 0x2013: case 0x2014: case 0x2212:
        console_putc('-');
        return;
    case 0x2026:
        console_write("...");
        return;
    case 0x00A0:
        console_putc(' ');
        return;
    case 0x00D7:
        console_putc('x');
        return;
    case 0x2192:
        console_write("->");
        return;
    default:
        console_putc(cp < 0x80 ? (char)cp : '?');
    }
}

static void put_bytes(const uint8_t *b, uint32_t n) {
    for (uint32_t i = 0; i < n; i++) {
        uint8_t c = b[i];
        if (u8_need) {
            if ((c & 0xC0) == 0x80) {
                u8_cp = (u8_cp << 6) | (c & 0x3F);
                if (--u8_need == 0) {
                    put_cp(u8_cp);
                }
                continue;
            }
            u8_need = 0;
            console_putc('?');
        }
        if (c < 0x80) {
            if (c == '\n' || c == '\t' || c >= 32) {
                console_putc(c == '\t' ? ' ' : (char)c);
            }
        } else if ((c & 0xE0) == 0xC0) {
            u8_cp = c & 0x1F, u8_need = 1;
        } else if ((c & 0xF0) == 0xE0) {
            u8_cp = c & 0x0F, u8_need = 2;
        } else if ((c & 0xF8) == 0xF0) {
            u8_cp = c & 0x07, u8_need = 3;
        } else {
            console_putc('?');
        }
    }
}

/* ------------------------------------------------------------ generation */

static int ready(void) {
    if (!M) {
        model_line();
        return 0;
    }
    return 1;
}

static int feed(const uint32_t *ids, int n) {
    for (int i = 0; i < n; i++) {
        if (pos >= llm_ctx_len(M)) {
            return -1;
        }
        llm_forward(M, ids[i], pos++);
    }
    return 0;
}

static int encode(const char *text, uint32_t *ids, int cap) {
    return llm_encode(M, text, ids, cap);
}

static void print_rate(const char *what, uint32_t n, uint64_t ticks) {
    if (ticks == 0) {
        ticks = 1;
    }
    uint64_t centi = (uint64_t)n * 10000 / ticks; /* tokens per second x100 */
    kprintf("%s %u tok, %llu.%02llu tok/s", what, n, (unsigned long long)(centi / 100),
            (unsigned long long)(centi % 100));
}

/* One user turn: template, prefill, then stream until <|im_end|>, the
   context fills, or Esc. Keeps the KV cache for the next turn. */
static void turn(const char *text) {
    const struct llm_header *h = llm_info(M);
    static uint32_t ids[4096];
    int n = 0;
    if (pos > 0) {
        n += encode("\n", ids + n, 4096 - n);
    }
    ids[n++] = h->tok_im_start;
    n += encode("user\n", ids + n, 4096 - n);
    n += encode(text, ids + n, 4096 - n - 16);
    ids[n++] = h->tok_im_end;
    n += encode("\n", ids + n, 4096 - n);
    ids[n++] = h->tok_im_start;
    n += encode("assistant\n", ids + n, 4096 - n);
    ids[n++] = h->tok_think;
    n += encode("\n\n", ids + n, 4096 - n);
    ids[n++] = h->tok_think_end;
    n += encode("\n\n", ids + n, 4096 - n);

    uint64_t t0 = hal_ticks();
    if (feed(ids, n) != 0) {
        console_set_color(COL_RED);
        console_write("context is full; /reset or start a new ask\n");
        console_set_color(COL_FG);
        return;
    }
    uint64_t t1 = hal_ticks();
    uint32_t made = 0;
    int stopped = 0;
    u8_need = 0;
    console_set_color(COL_FG);
    for (;;) {
        int c = hal_poll_char();
        if (c == 27) {
            stopped = 1;
            break;
        }
        uint32_t tok = llm_sample(M, temp_milli, top_k, top_p_milli, &rng);
        if (tok == h->tok_im_end || tok == h->tok_endoftext) {
            uint32_t end = h->tok_im_end;
            feed(&end, 1);
            break;
        }
        uint32_t len;
        const uint8_t *b = llm_token_bytes(M, tok, &len);
        put_bytes(b, len);
        made++;
        if (pos >= llm_ctx_len(M)) {
            stopped = 2;
            break;
        }
        llm_forward(M, tok, pos++);
    }
    uint64_t t2 = hal_ticks();
    console_putc('\n');
    console_set_color(COL_DIM);
    console_write("[");
    print_rate("prefill", (uint32_t)n, t1 - t0);
    console_write(", ");
    print_rate("decode", made, t2 - t1);
    kprintf(", ctx %u/%u%s]\n", pos, llm_ctx_len(M),
            stopped == 1 ? ", stopped" : stopped == 2 ? ", context full" : "");
    console_set_color(COL_FG);
}

void model_ask(const char *text) {
    if (!ready()) {
        return;
    }
    if (!*text) {
        console_write("usage: ask QUESTION\n");
        return;
    }
    pos = 0;
    turn(text);
}

void model_chat(void) {
    if (!ready()) {
        return;
    }
    static char line[1024];
    pos = 0;
    console_set_color(COL_DIM);
    console_write("chat with qwen3. /reset forgets the conversation; esc on an empty line "
                  "leaves.\n");
    console_set_color(COL_FG);
    for (;;) {
        console_set_color(COL_GOOD);
        console_write("you> ");
        console_set_color(COL_FG);
        int n = shell_readline(line, sizeof line);
        if (n < 0 || strcmp(line, "/exit") == 0) {
            break;
        }
        if (strcmp(line, "/reset") == 0) {
            pos = 0;
            console_write("conversation cleared\n");
            continue;
        }
        if (n == 0) {
            continue;
        }
        turn(line);
    }
}

void model_status(void) {
    model_line();
    if (M) {
        kprintf("sampling   temperature %u.%03u, top-k %u, top-p %u.%03u%s\n", temp_milli / 1000,
                temp_milli % 1000, top_k, top_p_milli / 1000, top_p_milli % 1000,
                temp_milli == 0 ? " (greedy)" : "");
    }
}

void model_set_temp(const char *arg) {
    uint32_t v = 0;
    if (!*arg) {
        console_write("usage: temp N   (temperature x1000; 0 is greedy, 700 the default)\n");
        return;
    }
    while (*arg >= '0' && *arg <= '9') {
        v = v * 10 + (uint32_t)(*arg++ - '0');
    }
    temp_milli = v;
    model_status();
}

/* llmtest N ID,ID,... : greedy from raw token ids; prints each id and its
   logit x1000. The CI check compares this with the host build. */
void model_test(const char *arg) {
    if (!ready()) {
        return;
    }
    uint32_t steps = 0;
    while (*arg >= '0' && *arg <= '9') {
        steps = steps * 10 + (uint32_t)(*arg++ - '0');
    }
    static uint32_t ids[512];
    int n = 0;
    while (*arg && n < 512) {
        while (*arg == ' ' || *arg == ',') {
            arg++;
        }
        if (!*arg) {
            break;
        }
        uint32_t v = 0;
        while (*arg >= '0' && *arg <= '9') {
            v = v * 10 + (uint32_t)(*arg++ - '0');
        }
        ids[n++] = v;
    }
    pos = 0;
    feed(ids, n);
    console_write("llmtest");
    for (uint32_t s = 0; s < steps && pos < llm_ctx_len(M); s++) {
        int32_t lm;
        uint32_t tok = llm_argmax(M, &lm);
        kprintf(" %u:%d", tok, lm);
        llm_forward(M, tok, pos++);
    }
    console_putc('\n');
}
