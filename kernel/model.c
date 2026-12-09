/* The model in the shell: bind the "model" boot module to the engine, and
   the ask / chat commands that stream its tokens to the console.

   Built without SSE like the rest of the kernel; the engine behind
   include/llm.h does the floating point. */

#include "model.h"

#include "console.h"
#include "hal.h"
#include "llm.h"
#include "asm.h"
#include "json.h"
#include "mem.h"
#include "string.h"
#include "tools.h"

int shell_readline(char *line, int cap);

static struct llm *M;
#define NSPECIAL 8
static const char *const special_text[NSPECIAL];
static uint32_t special_id[NSPECIAL];
static const char *why = "no module named model";
static const struct boot_module *mod;
static uint32_t pos; /* tokens in the KV cache */
static int kv_dirty; /* something other than the agent warm-up wrote the KV cache */
static uint32_t temp_milli = 700, top_k = 20, top_p_milli = 800; /* Qwen3's non-thinking defaults */
static uint64_t rng;
static char status_text[64];
static uint64_t peak_bytes; /* model module plus the engine's allocations, including KV taken so far */
static uint64_t base_bytes; /* the same, before any KV chunk */
static uint64_t free_before;
static uint64_t prompt_tick; /* hal_ticks() when the shell can take a command */
static uint64_t entry_tsc, prompt_tsc;
static uint64_t tsc_per_us;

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

static int open_model(void);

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
    llm_set_parallel(hal_ncpus());
    llm_set_quant(8);
    open_model();
}

static int open_model(void) {
    /* The budget is the KV a full context is allowed to grow to. It is not
       allocated up front: chunks are taken as tokens are written. The largest
       free range still bounds a chunk, and half of RAM stays for everything else. */
    uint64_t budget = mem_largest_free() * 2;
    if (budget > mem_free_bytes() / 2) {
        budget = mem_free_bytes() / 2;
    }
    free_before = mem_free_bytes();
    if (llm_open(&M, (const void *)(uintptr_t)mod->start, mod->end - mod->start, 0, budget,
                 &allocator, &why) != 0) {
        M = 0;
        return -1;
    }
    /* Chunks of the KV cache are taken later. Leave them out of this base so a
       shell allocation (the warm snapshot) is not reported as the model's peak. */
    base_bytes = (mod->end - mod->start) + (free_before - mem_free_bytes());
    peak_bytes = base_bytes;
    rng = rdtsc() | 1;
    for (int k = 0; k < NSPECIAL; k++) {
        special_id[k] = llm_token_find(M, special_text[k]);
    }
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
    return 0;
}

void model_quant(const char *arg) {
    int bits = 8;
    if (!mod) {
        console_write("quant      no model\n");
        return;
    }
    int gate = 0, asym = 0, group = 32;
    const char *name = 0;
    if (arg && strcmp(arg, "4") == 0) {
        bits = 4;
    } else if (arg && strcmp(arg, "4gate") == 0) {
        bits = 4;
        gate = 1;
        name = "4gate";
    } else if (arg && strcmp(arg, "4asym") == 0) {
        bits = 4;
        asym = 1;
        name = "4asym";
    } else if (arg && strcmp(arg, "4g16") == 0) {
        bits = 4;
        group = 16;
        name = "4g16";
    } else if (!arg || strcmp(arg, "8") != 0) {
        console_write("usage: quant 4|4gate|4asym|4g16|8\n");
        return;
    }
    if (M) {
        llm_close(M);
        M = 0;
    }
    pos = 0;
    kv_dirty = 0;
    llm_set_q4_gate(gate);
    llm_set_q4_asym(asym);
    llm_set_q4_group(group);
    llm_set_quant(bits);
    if (open_model() != 0) {
        kprintf("quant      failed: %s\n", why);
        return;
    }
    if (name) {
        kprintf("quant      %s\n", name);
    } else {
        kprintf("quant      %d\n", bits);
    }
}

void model_line(void) {
    if (M) {
        const struct llm_header *h = llm_info(M);
        uint32_t ctx = llm_ctx_len(M);
        uint64_t kv = (uint64_t)h->n_layers * h->n_kv_heads * h->head_dim * 2 * 2 * ctx; /* K and V, halves */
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
    if (pos + (uint32_t)n > llm_ctx_len(M)) {
        return -1;
    }
    kv_dirty = 1;
    llm_prefill(M, ids, (uint32_t)n, pos);
    pos += (uint32_t)n;
    return 0;
}

/* ------------------------------------------------------------ prompts */

/* Chat-template text gets its special tokens spliced in as single ids, the
   way the Hugging Face tokenizer treats added tokens; text from the user or
   from a tool result is encoded as plain text, so typing "<|im_end|>" can
   not end a turn. */
static const char *const special_text[NSPECIAL] = {
    "<|im_start|>", "<|im_end|>", "<think>", "</think>",
    "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>",
};
#define TOK_TOOL_CALL special_id[4]
#define TOK_TOOL_CALL_END special_id[5]

struct seq {
    uint32_t *ids;
    int n, cap;
};

static void plain(struct seq *s, const char *text) {
    s->n += llm_encode(M, text, s->ids + s->n, s->cap - s->n);
}

static void tmpl(struct seq *s, const char *text) {
    static char chunk[8192];
    while (*text) {
        int best = -1;
        const char *at = 0;
        for (int k = 0; k < NSPECIAL; k++) {
            if (special_id[k] == 0xFFFFFFFFu) {
                continue;
            }
            for (const char *p = text; *p; p++) {
                if (at && p >= at) {
                    break;
                }
                if (strncmp(p, special_text[k], strlen(special_text[k])) == 0) {
                    at = p;
                    best = k;
                    break;
                }
            }
        }
        uint32_t n = at ? (uint32_t)(at - text) : (uint32_t)strlen(text);
        if (n) {
            if (n >= sizeof chunk) {
                n = sizeof chunk - 1;
            }
            memcpy(chunk, text, n);
            chunk[n] = 0;
            plain(s, chunk);
            text += n;
        }
        if (best >= 0 && text == at) {
            if (s->n < s->cap) {
                s->ids[s->n++] = special_id[best];
            }
            text += strlen(special_text[best]);
        }
    }
}

static const char *strstr_(const char *h, const char *n) {
    uint32_t nl = (uint32_t)strlen(n);
    for (; *h; h++) {
        if (strncmp(h, n, nl) == 0) {
            return h;
        }
    }
    return 0;
}

static void print_rate(const char *what, uint32_t n, uint64_t ticks) {
    if (ticks == 0) {
        ticks = 1;
    }
    uint64_t centi = (uint64_t)n * 10000 / ticks; /* tokens per second x100 */
    kprintf("%s %u tok, %llu.%02llu tok/s", what, n, (unsigned long long)(centi / 100),
            (unsigned long long)(centi % 100));
}

/* ------------------------------------------------------------ generation */

#define MAX_CALLS 4
#define CALL_CAP 12288

struct calls {
    int n;
    uint32_t len[MAX_CALLS];
    char text[MAX_CALLS][CALL_CAP];
    uint32_t reply_len; /* the text outside tool calls */
    char reply[2048];
};

static uint32_t last_prefill, last_made;
static uint64_t last_prefill_ticks, last_decode_ticks;

/* Prefill a sequence. 0, or -1 if it does not fit the context. */
static int prefill(const struct seq *s) {
    uint64_t t0 = hal_ticks();
    if (feed(s->ids, s->n) != 0) {
        console_set_color(COL_RED);
        console_write("context is full; /reset or start a new ask\n");
        console_set_color(COL_FG);
        return -1;
    }
    last_prefill = (uint32_t)s->n;
    last_prefill_ticks = hal_ticks() - t0;
    return 0;
}

/* Stream the assistant's reply until <|im_end|> (which goes into the KV
   cache), the context fills, or Esc. With `calls`, the text of each
   <tool_call> block is collected there instead of printed. 0 when the turn
   ended, 1 on Esc, 2 when the context filled. */
static int generate(struct calls *calls) {
    const struct llm_header *h = llm_info(M);
    uint64_t t0 = hal_ticks();
    uint32_t made = 0;
    int in_call = 0, stopped = 0;
    if (calls) {
        calls->n = 0;
        calls->reply_len = 0;
        calls->reply[0] = 0;
    }
    u8_need = 0;
    console_set_color(COL_FG);
    for (;;) {
        if (hal_poll_char() == 27) {
            stopped = 1;
            break;
        }
        uint32_t tok = llm_sample(M, temp_milli, top_k, top_p_milli, &rng);
        if (tok == h->tok_im_end || tok == h->tok_endoftext) {
            uint32_t end = h->tok_im_end;
            feed(&end, 1);
            break;
        }
        made++;
        if (calls && tok == TOK_TOOL_CALL) {
            in_call = 1;
            if (calls->n < MAX_CALLS) {
                calls->len[calls->n] = 0;
            }
        } else if (calls && tok == TOK_TOOL_CALL_END) {
            if (in_call && calls->n < MAX_CALLS) {
                calls->text[calls->n][calls->len[calls->n]] = 0;
                calls->n++;
            }
            in_call = 0;
        } else {
            uint32_t len;
            const uint8_t *b = llm_token_bytes(M, tok, &len);
            if (in_call) {
                if (calls->n < MAX_CALLS) {
                    for (uint32_t i = 0; i < len && calls->len[calls->n] + 1 < CALL_CAP; i++) {
                        calls->text[calls->n][calls->len[calls->n]++] = (char)b[i];
                    }
                }
            } else {
                put_bytes(b, len);
                for (uint32_t i = 0; calls && i < len && calls->reply_len + 1 < sizeof calls->reply; i++) {
                    calls->reply[calls->reply_len++] = (char)b[i];
                    calls->reply[calls->reply_len] = 0;
                }
            }
        }
        if (pos >= llm_ctx_len(M)) {
            stopped = 2;
            break;
        }
        kv_dirty = 1;
        llm_forward(M, tok, pos++);
    }
    last_made = made;
    last_decode_ticks = hal_ticks() - t0;
    return stopped;
}

static void stats(int stopped) {
    console_set_color(COL_DIM);
    console_write("[");
    print_rate("prefill", last_prefill, last_prefill_ticks);
    console_write(", ");
    print_rate("decode", last_made, last_decode_ticks);
    kprintf(", ctx %u/%u%s]\n", pos, llm_ctx_len(M),
            stopped == 1 ? ", stopped" : stopped == 2 ? ", context full" : "");
    console_set_color(COL_FG);
}

static const char *const ASSISTANT_OPEN = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";

/* One user turn: template, prefill, then stream the reply. Keeps the KV
   cache for the next turn. */
static void turn(const char *text) {
    static uint32_t ids[4096];
    struct seq s = {ids, 0, 4096};
    tmpl(&s, pos > 0 ? "\n<|im_start|>user\n" : "<|im_start|>user\n");
    plain(&s, text);
    tmpl(&s, ASSISTANT_OPEN);
    if (prefill(&s) != 0) {
        return;
    }
    int stopped = generate(0);
    console_putc('\n');
    stats(stopped);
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

void model_mark_entry(void) {
    entry_tsc = rdtsc();
}

void model_mark_prompt(void) {
    prompt_tick = hal_ticks();
    prompt_tsc = rdtsc();
}

/* TSC against the 100 Hz timer, so a short forward is not one tick or zero.
   Twenty ticks is 200 ms. The ratio is guest cycles per microsecond. */
static void calibrate_tsc(void) {
    if (tsc_per_us) {
        return;
    }
    uint64_t t = hal_ticks();
    while (hal_ticks() == t) {
        __asm__ volatile("pause");
    }
    uint64_t start = hal_ticks();
    uint64_t c0 = rdtsc();
    while (hal_ticks() < start + 20) {
        __asm__ volatile("pause");
    }
    uint64_t ticks = hal_ticks() - start;
    uint64_t us = ticks * 10000ull;
    tsc_per_us = (rdtsc() - c0) / us;
    if (tsc_per_us == 0) {
        tsc_per_us = 1;
    }
}

static uint64_t cycles_us(uint64_t c0, uint64_t c1) {
    return (c1 - c0) / tsc_per_us;
}

/* tok/s with three decimals, integer only. */
static void krate(const char *label, uint32_t ntok, uint64_t us) {
    if (us == 0) {
        us = 1;
    }
    uint64_t milli = (uint64_t)ntok * 1000000000ull / us;
    kprintf("%s %utok %llu.%03llutok/s ", label, ntok, (unsigned long long)(milli / 1000),
            (unsigned long long)(milli % 1000));
}

/* The chat template, same bytes as tools/llm_host.c chat_ids:
   im_start, "user\n", prompt, im_end, "\n", im_start, "assistant\n",
   think, "\n\n", think_end, "\n\n". */
#define BENCH_CAP 256
#define BENCH_DECODE 64
static const char BENCH_PROMPT[] = "The capital of France is";

static int push_id(uint32_t *ids, int n, int cap, uint32_t id) {
    if (n < 0 || n >= cap) {
        return -1;
    }
    ids[n] = id;
    return n + 1;
}

static int push_text(uint32_t *ids, int n, int cap, const char *s) {
    if (n < 0 || n >= cap) {
        return -1;
    }
    int k = llm_encode(M, s, ids + n, cap - n);
    if (n + k >= cap) {
        return -1;
    }
    return n + k;
}

static int bench_prompt(uint32_t *ids, int cap) {
    const struct llm_header *h = llm_info(M);
    int n = push_id(ids, 0, cap, h->tok_im_start);
    n = push_text(ids, n, cap, "user\n");
    n = push_text(ids, n, cap, BENCH_PROMPT);
    n = push_id(ids, n, cap, h->tok_im_end);
    n = push_text(ids, n, cap, "\n");
    n = push_id(ids, n, cap, h->tok_im_start);
    n = push_text(ids, n, cap, "assistant\n");
    n = push_id(ids, n, cap, h->tok_think);
    n = push_text(ids, n, cap, "\n\n");
    n = push_id(ids, n, cap, h->tok_think_end);
    n = push_text(ids, n, cap, "\n\n");
    return n;
}

/* llbench: greedy on BENCH_PROMPT, seed 1, temperature 0. The first token is
   the time-to-first-token sample; the next BENCH_DECODE steps are the decode
   rate. Tokens must match tools/llm_host llbench. */
void model_bench(void) {
    if (!ready()) {
        return;
    }
    calibrate_tsc();
    static uint32_t ids[BENCH_CAP];
    int n = bench_prompt(ids, BENCH_CAP);
    if (n < 0 || (uint32_t)n + 1u + BENCH_DECODE > llm_ctx_len(M)) {
        console_write("llbench prompt does not fit\n");
        return;
    }
    uint64_t saved = rng;
    rng = 1;
    pos = 0;
    uint64_t c0 = rdtsc();
    if (feed(ids, n) != 0) {
        rng = saved;
        console_write("llbench prompt does not fit\n");
        return;
    }
    uint64_t c1 = rdtsc();
    static uint32_t out[1 + BENCH_DECODE];
    int k = 0;
    out[k++] = llm_argmax(M, 0);
    uint64_t c2 = rdtsc();
    uint64_t d0 = rdtsc();
    for (int s = 0; s < BENCH_DECODE && pos < llm_ctx_len(M); s++) {
        kv_dirty = 1;
        llm_forward(M, out[k - 1], pos++);
        out[k++] = llm_argmax(M, 0);
    }
    uint64_t d1 = rdtsc();
    rng = saved;
    kprintf("llbench shell_cs %llu kboot_us %llu ttft_us %llu ", (unsigned long long)prompt_tick,
            (unsigned long long)cycles_us(entry_tsc, prompt_tsc),
            (unsigned long long)cycles_us(c0, c2));
    krate("prefill", (uint32_t)n, cycles_us(c0, c1));
    krate("decode", (uint32_t)(k - 1), cycles_us(d0, d1));
    if (base_bytes + llm_kv_resident(M) > peak_bytes) {
        peak_bytes = base_bytes + llm_kv_resident(M);
    }
    kprintf("peak_b %llu ctx %u kv_b %llu cpus %d seed 1 temp 0\n", (unsigned long long)peak_bytes,
            llm_ctx_len(M), (unsigned long long)llm_kv_resident(M), hal_ncpus());
    console_write("llbench tokens");
    for (int i = 0; i < k; i++) {
        kprintf(" %u", out[i]);
    }
    console_putc('\n');
}

/* Draft k tokens with the 4-bit copy, then one packed batch accepts the
   matching prefix. A miss writes the packed argmax and both caches step
   from there, so the emitted ids are the packed greedy sequence. */
void model_spec(const char *arg) {
    if (!ready()) {
        return;
    }
    int k = 4;
    if (arg) {
        while (*arg == ' ') {
            arg++;
        }
        if (*arg >= '1' && *arg <= '8' && arg[1] == 0) {
            k = *arg - '0';
        } else if (*arg) {
            console_write("usage: specbench K    K is 1..8\n");
            return;
        }
    }
    calibrate_tsc();
    static uint32_t ids[BENCH_CAP];
    int n = bench_prompt(ids, BENCH_CAP);
    if (n < 0 || (uint32_t)n + 1u + BENCH_DECODE > llm_ctx_len(M)) {
        console_write("specbench prompt does not fit\n");
        return;
    }
    uint64_t free0 = mem_free_bytes();
    llm_set_q4_asym(0);
    llm_set_q4_gate(0);
    llm_set_q4_keep(0, 0);
    llm_set_quant(4);
    struct llm *draft = 0;
    /* The same context as the target. A zero length is read as "fit the
       budget", and a zero budget collapses that to 64, so the draft would
       stop updating while the bench still has tokens left. */
    if (llm_open(&draft, (const void *)(uintptr_t)mod->start, mod->end - mod->start, llm_ctx_len(M), 0,
                 &allocator, &why) != 0) {
        llm_set_quant(8);
        kprintf("specbench draft: %s\n", why);
        return;
    }
    uint64_t draft_bytes = free0 - mem_free_bytes();
    llm_set_quant(8);
    uint64_t saved = rng;
    rng = 1;
    pos = 0;
    uint64_t c0 = rdtsc();
    if (feed(ids, n) != 0) {
        rng = saved;
        llm_close(draft);
        console_write("specbench prompt does not fit\n");
        return;
    }
    llm_prefill(draft, ids, (uint32_t)n, 0);
    uint64_t c1 = rdtsc();
    static uint32_t out[1 + BENCH_DECODE];
    out[0] = llm_argmax(M, 0);
    uint64_t c2 = rdtsc();
    uint64_t d0 = rdtsc();
    llm_forward(M, out[0], pos);
    llm_forward(draft, out[0], pos);
    pos++;
    int produced = 0, acc_n = 0, prop_n = 0;
    while (produced < BENCH_DECODE && pos < llm_ctx_len(M)) {
        int room = BENCH_DECODE - produced;
        int kd = k < room ? k : room;
        if (pos + (uint32_t)kd > llm_ctx_len(M)) {
            kd = (int)(llm_ctx_len(M) - pos);
        }
        if (kd < 1) {
            break;
        }
        uint32_t drafts[8];
        for (int i = 0; i < kd; i++) {
            drafts[i] = llm_argmax(draft, 0);
            llm_forward(draft, drafts[i], pos + (uint32_t)i);
        }
        uint32_t pred = llm_argmax(M, 0);
        uint32_t preds[8];
        if (llm_forward_verify(M, drafts, (uint32_t)kd, pos, preds) != 0) {
            for (int i = 0; i < kd; i++) {
                llm_forward(M, drafts[i], pos + (uint32_t)i);
                preds[i] = llm_argmax(M, 0);
            }
        }
        int acc = 0;
        uint32_t fix = pred;
        if (pred == drafts[0]) {
            acc = 1;
            for (int i = 0; i < kd - 1; i++) {
                if (preds[i] == drafts[i + 1]) {
                    acc++;
                } else {
                    fix = preds[i];
                    break;
                }
            }
        }
        prop_n += kd;
        acc_n += acc;
        for (int i = 0; i < acc; i++) {
            out[1 + produced] = drafts[i];
            produced++;
            pos++;
        }
        if (acc < kd && produced < BENCH_DECODE) {
            out[1 + produced] = fix;
            produced++;
            /* The last emitted token needs no further forward; the timer
               would otherwise count a step the plain bench does not. */
            if (produced < BENCH_DECODE && pos + 1 < llm_ctx_len(M)) {
                kv_dirty = 1;
                llm_forward(M, fix, pos);
                llm_forward(draft, fix, pos);
                pos++;
            }
        }
    }
    uint64_t d1 = rdtsc();
    rng = saved;
    kprintf("specbench k %d accept %d/%d shell_cs %llu kboot_us %llu ttft_us %llu ", k, acc_n, prop_n,
            (unsigned long long)prompt_tick, (unsigned long long)cycles_us(entry_tsc, prompt_tsc),
            (unsigned long long)cycles_us(c0, c2));
    krate("prefill", (uint32_t)n, cycles_us(c0, c1));
    krate("decode", (uint32_t)produced, cycles_us(d0, d1));
    uint64_t peak = base_bytes + draft_bytes + llm_kv_resident(M) + llm_kv_resident(draft);
    if (peak > peak_bytes) {
        peak_bytes = peak;
    }
    kprintf("peak_b %llu ctx %u kv_b %llu cpus %d seed 1 temp 0\n", (unsigned long long)peak_bytes,
            llm_ctx_len(M), (unsigned long long)llm_kv_resident(M), hal_ncpus());
    console_write("specbench tokens");
    for (int i = 0; i < 1 + produced; i++) {
        kprintf(" %u", out[i]);
    }
    console_putc('\n');
    llm_close(draft);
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
        kv_dirty = 1;
        llm_forward(M, tok, pos++);
    }
    console_putc('\n');
}

/* ------------------------------------------------------------ agent */

#define SNAP_CAP 2048
static void *snap_buf;
static uint32_t snap_ids[SNAP_CAP], snap_n;

static const char *const AGENT_TEXT =
    "You are an assistant running inside llm-unikernel, a small x86-64 kernel with no "
    "operating system around it. You can extend yourself: write a new tool in x86-64 "
    "assembly with define_tool, then run it with call_tool. A tool gets integers a, b, c in rdi, "
    "rsi, rdx and returns a value by moving it into rdi and calling halt_guest.\n\n"
    "Assembly rules: one instruction per line; the entry label is start; registers rax to "
    "r15; instructions mov add sub imul xor and or cmp test inc dec neg shl shr jmp je jne "
    "jl jle jg jge call ret push pop. No int, syscall, or hlt.\n\n"
    "Example listing for a tool that adds a and b:\n"
    "start:\n    mov rax, rdi\n    add rax, rsi\n    mov rdi, rax\n    call halt_guest\n\n"
    "Give define_tool examples, a list of [a, b, c, expected], so a wrong tool is caught. "
    "If define_tool returns an error, fix the listing and call define_tool again. "
    "Report the result the tool returned, not your own arithmetic. Answer the user in plain "
    "sentences; JSON belongs only inside <tool_call></tool_call>. "
    "When the user tells you something about themselves (their name, what they like) or asks "
    "you to remember something, call remember with a short note in the third person. Your notes carry into later conversations; "
    "when the user asks about themselves (\"what's my name?\", \"who am I?\"), answer "
    "from your notes; if no note tells you, say you do not know yet. You can rewrite your own standing "
    "instructions with set_instructions. You can read the C and "
    "assembly source of the kernel you run in (list_source, read_source) and propose changes "
    "to it with propose_patch. Keep answers short.";

static char schema[16384];

/* Start a conversation whose system prompt lists every tool, including the
   ones the model has defined so far. */
/* The system turn exactly as the model sees it, as template text with the
   special tokens spelled out. `agentprompt` prints it, so training data can
   use the very same prompt. */
static void agent_system_text(char *buf, uint32_t cap) {
    static char self[4096];
    tools_schema(schema, sizeof schema);
    tools_self(self, sizeof self);
    uint32_t n = 0;
    const char *parts[] = {
        "<|im_start|>system\n", AGENT_TEXT,
        "\n\n# Tools\n\nYou may call one or more functions to assist with the user query."
        "\n\nYou are provided with function signatures within <tools></tools> XML tags:"
        "\n<tools>\n",
        schema,
        "</tools>\n\nFor each function call, return a json object with function name and "
        "arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": "
        "<function-name>, \"arguments\": <args-json-object>}\n</tool_call>",
        self, "<|im_end|>\n",
    };
    for (unsigned i = 0; i < sizeof parts / sizeof parts[0]; i++) {
        for (const char *p = parts[i]; *p && n + 1 < cap; p++) {
            buf[n++] = *p;
        }
    }
    buf[n] = 0;
}

/* Start a conversation whose system prompt lists every tool, including the
   ones the model has defined so far. The model's own notes and instructions
   are its words, and tool schemas are data: neither may smuggle in template
   tokens, so only the fixed frame is template text. */
/* The agent's system prompt as token ids. */
static int agent_prompt_ids(struct seq *s_) {
    static char self[4096];
    struct seq s = *s_;
    s.n = 0;
    tools_schema(schema, sizeof schema);
    tools_self(self, sizeof self);
    tmpl(&s, "<|im_start|>system\n");
    tmpl(&s, AGENT_TEXT);
    tmpl(&s, "\n\n# Tools\n\nYou may call one or more functions to assist with the user query."
             "\n\nYou are provided with function signatures within <tools></tools> XML tags:"
             "\n<tools>\n");
    plain(&s, schema);
    tmpl(&s, "</tools>\n\nFor each function call, return a json object with function name and "
             "arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": "
             "<function-name>, \"arguments\": <args-json-object>}\n</tool_call>");
    /* Notes and instructions last, nearest the conversation: a small model
       reads what is closest. */
    plain(&s, self);
    tmpl(&s, "<|im_end|>\n");
    return s.n;
}

/* Keys and values of the system prompt, kept between conversations. */
static uint32_t warm_n; /* positions of the prompt the warm-up has computed */
static int warm_done;

static void snap_alloc(void) {
    if (!snap_buf && llm_ctx_len(M) >= SNAP_CAP) {
        snap_buf = page_alloc((llm_kv_bytes(M, SNAP_CAP) + PAGE_SIZE - 1) / PAGE_SIZE);
    }
}

void model_idle(void) {
    static uint32_t ids[SNAP_CAP + 64];
    static int n;
    if (!M || warm_done) {
        return;
    }
    snap_alloc();
    if (!snap_buf) {
        warm_done = 1;
        return;
    }
    if (n == 0) {
        struct seq s = {ids, 0, SNAP_CAP + 64};
        n = agent_prompt_ids(&s);
        if (n > SNAP_CAP || snap_n) {
            warm_done = 1; /* too long, or agent already ran and saved it */
            return;
        }
    }
    if (kv_dirty && warm_n) {
        llm_kv_copy(M, snap_buf, SNAP_CAP, 0, warm_n, 1); /* ask or chat ran meanwhile */
    }
    kv_dirty = 0;
    uint32_t k = (uint32_t)n - warm_n < 8 ? (uint32_t)n - warm_n : 8;
    llm_prefill(M, ids + warm_n, k, warm_n);
    llm_kv_copy(M, snap_buf, SNAP_CAP, warm_n, warm_n + k, 0);
    memcpy(snap_ids + warm_n, ids + warm_n, k * sizeof ids[0]);
    warm_n += k;
    snap_n = warm_n;
    if (warm_n == (uint32_t)n) {
        warm_done = 1;
    }
}

static int agent_system(void) {
    static uint32_t ids[8192];
    struct seq s = {ids, 0, 8192};
    s.n = agent_prompt_ids(&s);
    warm_done = 1;
    kv_dirty = 1;
    /* The prompt barely changes between conversations, so its keys and
       values are kept: restore the longest saved prefix (a memcpy) and
       prefill only the rest, at least one token. */
    uint32_t same = 0;
    snap_alloc();
    if (snap_buf) {
        while (same < snap_n && same + 1 < (uint32_t)s.n && snap_ids[same] == ids[same]) {
            same++;
        }
        llm_kv_copy(M, snap_buf, SNAP_CAP, 0, same, 1);
    }
    pos = same;
    struct seq rest = {ids + same, s.n - (int)same, 0};
    console_set_color(COL_DIM);
    kprintf("system prompt: %d tokens (%u kept from last time), %d tools of its own\n", s.n, same,
            tools_count());
    console_set_color(COL_FG);
    if (prefill(&rest) != 0) {
        return -1;
    }
    if (snap_buf && (uint32_t)s.n <= SNAP_CAP) {
        llm_kv_copy(M, snap_buf, SNAP_CAP, same, (uint32_t)s.n, 0);
        memcpy(snap_ids, ids, (size_t)s.n * sizeof ids[0]);
        snap_n = (uint32_t)s.n;
    } else {
        snap_n = 0;
    }
    return 0;
}

void model_agentprompt(void) {
    static char text[24576];
    agent_system_text(text, sizeof text);
    const char *m = "agentprompt-begin\r\n";
    while (*m) {
        hal_serial_putc(*m++);
    }
    for (const char *p = text; *p; p++) {
        hal_serial_putc(*p);
    }
    m = "\r\nagentprompt-end\r\n";
    while (*m) {
        hal_serial_putc(*m++);
    }
}

static void hex2(uint8_t b) {
    console_putc("0123456789abcdef"[b >> 4]);
    console_putc("0123456789abcdef"[b & 15]);
}

/* The line a failure names ("line 8: ..."), or 0. */
static uint32_t failed_line(const char *result) {
    const char *p = strstr_(result, "line ");
    uint32_t n = 0;
    if (!p) {
        return 0;
    }
    for (p += 5; *p >= '0' && *p <= '9'; p++) {
        n = n * 10 + (uint32_t)(*p - '0');
    }
    return n;
}

/* define_tool, shown as the build it is: the listing the model wrote, line
   by line, beside the machine code each line assembles to, then its
   examples, then what the kernel made of it. */
static int show_define(const char *json, const char *result) {
    static char listing[4096];
    static uint8_t code[4096], data[4096];
    static struct asm_line lt[512];
    static struct asm_out out;
    struct json_val call, args, v;
    char name[40], desc[120];
    if (json_value(json, (uint32_t)strlen(json), &call) != 0 ||
        json_get(&call, "arguments", &args) != 0 || json_get(&args, "listing", &v) != 0 ||
        json_string(&v, listing, sizeof listing) <= 0) {
        return -1;
    }
    name[0] = desc[0] = 0;
    if (json_get(&args, "name", &v) == 0) {
        json_string(&v, name, sizeof name);
    }
    if (json_get(&args, "description", &v) == 0) {
        json_string(&v, desc, sizeof desc);
    }
    memset(&out, 0, sizeof out);
    out.code = code;
    out.code_cap = sizeof code;
    out.data = data;
    out.data_cap = sizeof data;
    out.lines = lt;
    out.lines_cap = 512;
    asm_assemble(listing, &out); /* for display; define_tool did the real build */
    uint32_t fault = strncmp(result, "error", 5) == 0 ? failed_line(result) : 0;
    console_set_color(COL_AMBER);
    kprintf("tool>  define_tool  ");
    console_set_color(COL_FG);
    kprintf("%s", name);
    console_set_color(COL_DIM);
    kprintf("  %s\n", desc);
    const char *p = listing;
    for (uint32_t ln = 1; *p && ln <= 48; ln++) {
        const char *e = p;
        while (*e && *e != '\n') {
            e++;
        }
        int bad = out.err_line == (int)ln || fault == ln;
        console_set_color(COL_DIM);
        kprintf("       %2u  ", ln);
        console_set_color(bad ? COL_RED : COL_FG);
        int w = 0;
        for (const char *c = p; c < e && w < 40; c++, w++) {
            console_putc(*c == '\t' ? ' ' : *c);
        }
        for (; w < 40; w++) {
            console_putc(' ');
        }
        console_set_color(COL_DIM);
        for (uint32_t i = 0; i < out.nlines; i++) {
            if (lt[i].line == ln) {
                for (uint32_t b = 0; b < lt[i].len && b < 12; b++) {
                    hex2(code[lt[i].off + b]);
                    console_putc(' ');
                }
            }
        }
        if (bad && out.err_line == (int)ln) {
            console_set_color(COL_RED);
            kprintf(" <- %s", out.err);
        } else if (bad) {
            console_set_color(COL_RED);
            console_write(" <- failed here");
        }
        console_putc('\n');
        p = *e ? e + 1 : e;
    }
    console_set_color(COL_DIM);
    if (out.err_line == 0) {
        kprintf("           %u bytes of x86-64", out.code_len);
    }
    if (json_get(&args, "examples", &v) == 0) {
        struct json_val row, cell;
        console_write(out.err_line == 0 ? "   examples " : "           examples ");
        for (uint32_t i = 0; i < 8 && json_index(&v, i, &row) == 0; i++) {
            int64_t x[4] = {0, 0, 0, 0};
            for (uint32_t k = 0; k < 4; k++) {
                if (json_index(&row, k, &cell) == 0) {
                    json_int(&cell, &x[k]);
                }
            }
            kprintf(" (%lld,%lld,%lld)->%lld", (long long)x[0], (long long)x[1], (long long)x[2],
                    (long long)x[3]);
        }
    }
    console_putc('\n');
    return 0;
}

static void show_call(const char *name, const char *json, const char *result) {
    if (strcmp(name, "define_tool") == 0 && show_define(json, result) == 0) {
        goto verdict;
    }
    console_set_color(COL_AMBER);
    kprintf("tool>  %s", name[0] ? name : "?");
    console_set_color(COL_DIM);
    /* the arguments, on one line, cut short */
    const char *a = json;
    while (*a && *a != '{') {
        a++;
    }
    console_write("  ");
    int n = 0;
    for (const char *p = json; *p && n < 90; p++, n++) {
        console_putc(*p == '\n' ? ' ' : *p);
    }
    if (n == 90) {
        console_write("...");
    }
    console_putc('\n');
verdict:
    console_set_color(strncmp(result, "error", 5) == 0 ? COL_RED : COL_GOOD);
    int lines = 0;
    console_write("       ");
    for (const char *p = result; *p && lines < 16; p++) {
        console_putc(*p);
        if (*p == '\n') {
            console_write("       ");
            lines++;
        }
    }
    console_putc('\n');
    console_set_color(COL_FG);
}

#define AGENT_ROUNDS 6

/* ------------------------------------------------------------ self-training log
   A turn in which the model wrote a tool that passed its own examples,
   called it, and reported the tool's result is a candidate success. It is
   printed as `agent-sample {json}`, in the format of scripts/agent_data.py.
   The model's examples can be too weak to pin the task down, so the host
   (agent_data.py harvest) re-checks each one against hidden cases before it
   goes back into the training set (scripts/selftrain.sh). */

static char tlog[32768];
static uint32_t tlog_len;
static int tlog_defined, tlog_called;
static char tlog_result[32];

static void tl_raw(const char *t) {
    uint32_t n = tlog_len;
    while (*t && n + 1 < sizeof tlog) {
        tlog[n++] = *t++;
    }
    if (n < sizeof tlog) {
        tlog[n] = 0;
    }
    tlog_len = n;
}

static void tl_str(const char *t) {
    tl_raw("\"");
    for (; *t && tlog_len + 8 < sizeof tlog; t++) {
        unsigned char c = (unsigned char)*t;
        if (c == '"' || c == '\\') {
            tlog[tlog_len++] = '\\';
            tlog[tlog_len++] = (char)c;
        } else if (c == '\n') {
            tl_raw("\\n");
        } else if (c >= 32 && c < 127) {
            tlog[tlog_len++] = (char)c;
        }
    }
    tl_raw("\"");
}

static void tl_emit(const char *reply) {
    if (!tlog_defined || !tlog_called || !tlog_result[0] || !strstr_(reply, tlog_result)) {
        return;
    }
    tl_raw(", {\"role\": \"assistant\", \"content\": ");
    tl_str(reply);
    tl_raw("}]}");
    const char *m = "\r\nagent-sample ";
    while (*m) {
        hal_serial_putc(*m++);
    }
    for (const char *p = tlog; *p; p++) {
        hal_serial_putc(*p);
    }
    hal_serial_putc('\r');
    hal_serial_putc('\n');
}

/* A small model at low temperature tends to send a call that just failed
   again, word for word, until the rounds run out. The loop refuses an exact
   repeat of a failed call (saying so), and after a failure it samples the
   retry at a temperature of at least RETRY_TEMP, so the next attempt can
   differ. */
#define RETRY_TEMP 700

static uint64_t fnv(const char *p, uint32_t n) {
    uint64_t h = 1469598103934665603ull;
    for (uint32_t i = 0; i < n; i++) {
        h = (h ^ (uint8_t)p[i]) * 1099511628211ull;
    }
    return h;
}

static void copy_str(char *dst, uint32_t cap, const char *a, const char *b) {
    uint32_t k = 0;
    for (; *a && k + 1 < cap; a++) {
        dst[k++] = *a;
    }
    for (; b && *b && *b != '\n' && k + 1 < cap; b++) {
        dst[k++] = *b;
    }
    dst[k] = 0;
}

static void agent_turn_rounds(const char *text);
static int turn_remembered;

static char lower(char c) {
    return c >= 'A' && c <= 'Z' ? (char)(c + 32) : c;
}

/* Where pattern (lower case) starts in text, ignoring case, or 0. A match
   must start the text or follow a space or punctuation. */
static const char *find_ci(const char *text, const char *pat) {
    for (const char *t = text; *t; t++) {
        if (t != text && t[-1] != ' ' && t[-1] != ',' && t[-1] != '.' && t[-1] != '!') {
            continue;
        }
        const char *a = t, *b = pat;
        while (*b && lower(*a) == *b) {
            a++;
            b++;
        }
        if (!*b) {
            return a;
        }
    }
    return 0;
}

static void json_escape(char *dst, uint32_t cap, const char *src) {
    uint32_t k = 0;
    for (; *src && k + 3 < cap; src++) {
        if (*src == '"' || *src == '\\') {
            dst[k++] = '\\';
        }
        if ((unsigned char)*src >= 32) {
            dst[k++] = *src;
        }
    }
    dst[k] = 0;
}

/* What a user said about themselves that should outlive /reset, as a note,
   or 0: "remember (that) X" keeps X; "my name is X", "I'm X", "I am X",
   "call me X" keep the name. */
static int note_from(const char *text, char *note, uint32_t cap) {
    static const char *const name_pats[] = {"my name is ", "call me ", "i'm ", "i am ", "im "};
    for (unsigned i = 0; i < sizeof name_pats / sizeof name_pats[0]; i++) {
        const char *n = find_ci(text, name_pats[i]);
        if (!n || !((*n >= 'A' && *n <= 'Z') || (*n >= 'a' && *n <= 'z'))) {
            continue;
        }
        char name[40];
        uint32_t k = 0;
        while (k + 1 < sizeof name && ((n[k] >= 'A' && n[k] <= 'Z') || (n[k] >= 'a' && n[k] <= 'z') ||
                                        n[k] == '-' || n[k] == '\'')) {
            name[k] = n[k];
            k++;
        }
        name[k] = 0;
        /* "I'm fine", "I am going home": after I'm / I am, a lower-case word
           is a name only if it ends the message ("i am john"). */
        if ((n[0] < 'A' || n[0] > 'Z') && i != 0 && i != 1) {
            const char *e = n + k;
            while (*e == ' ' || *e == '.' || *e == '!' || *e == ',') {
                e++;
            }
            static const char *const not_names[] = {"fine", "good", "ok", "okay", "here", "back",
                                                    "ready", "done", "sure", "tired", "new", "well",
                                                    "great", "sorry", "lost", "confused", "bored"};
            int common = 0;
            for (unsigned w = 0; w < sizeof not_names / sizeof not_names[0]; w++) {
                if (strcmp(name, not_names[w]) == 0) {
                    common = 1;
                }
            }
            if (*e || common) {
                continue;
            }
            if (name[0] >= 'a' && name[0] <= 'z') {
                name[0] = (char)(name[0] - 32);
            }
        }
        if (name[0] >= 'a' && name[0] <= 'z') {
            name[0] = (char)(name[0] - 32);
        }
        copy_str(note, cap, "The user's name is ", name);
        copy_str(note + strlen(note), cap - strlen(note), ".", 0);
        return 1;
    }
    const char *r = find_ci(text, "remember that ");
    if (!r) {
        r = find_ci(text, "remember: ");
    }
    if (!r && (r = find_ci(text, "remember ")) && r != text + 9) {
        r = 0; /* "remember" must open the message unless it says "that" */
    }
    if (r && *r) {
        copy_str(note, cap, "", r);
        return 1;
    }
    return 0;
}

/* The model is small and often answers "my name is John" without calling
   remember. Then the kernel saves the note through the same tool, shown on
   screen, so it is still there after /reset. */
static char last_reply[2048];

static void remember_fallback(const char *text) {
    char note[200], esc[420], call[480], result[256], name[32];
    if (turn_remembered || !note_from(text, note, sizeof note)) {
        return;
    }
    json_escape(esc, sizeof esc, note);
    copy_str(call, sizeof call, "{\"name\": \"remember\", \"arguments\": {\"note\": \"", esc);
    copy_str(call + strlen(call), sizeof call - strlen(call), "\"}}", 0);
    tools_call(call, strlen(call), result, sizeof result, name, sizeof name);
    console_set_color(COL_DIM);
    kprintf("[kernel: the model did not call remember; noted \"%s\" (%s)]\n", note, result);
    console_set_color(COL_FG);
}

static void agent_turn(const char *text) {
    uint32_t saved = temp_milli;
    turn_remembered = 0;
    last_reply[0] = 0;
    agent_turn_rounds(text);
    temp_milli = saved;
    remember_fallback(text);
}

/* The model sometimes writes a call without the <tool_call> tags: a bare
   {"name": ..., "arguments": {...}} in its reply. That is a call; run it. */
static void untagged_call(struct calls *c) {
    for (const char *p = c->reply; *p; p++) {
        struct json_val obj, nm, args;
        char name[40];
        if (*p != '{' || json_value(p, (uint32_t)strlen(p), &obj) != 0) {
            continue;
        }
        if (json_get(&obj, "name", &nm) == 0 && json_string(&nm, name, sizeof name) > 0 &&
            json_get(&obj, "arguments", &args) == 0 && args.p[0] == '{' && obj.len < CALL_CAP) {
            memcpy(c->text[0], obj.p, obj.len);
            c->text[0][obj.len] = 0;
            c->len[0] = obj.len;
            c->n = 1;
            return;
        }
        p += obj.len - 1;
    }
}

/* One tool call from the model, with the agent's own rules around the
   registry: a note about the user is kept in the third person (a note
   reading "I am John" is later read as the model's own name), standing
   instructions change only when the user asked for that, and after a saved
   note the model is told to answer instead of reaching for more tools. */
static void agent_call(const char *user, const char *json, uint32_t len, char *result,
                       uint32_t cap, char *name, uint32_t name_cap) {
    static char fixed[CALL_CAP + 256];
    struct json_val call, nm, args, v;
    char tool[32], note[200], esc[420];
    tool[0] = 0;
    if (json_value(json, len, &call) == 0 && json_get(&call, "name", &nm) == 0) {
        json_string(&nm, tool, sizeof tool);
    }
    if (strcmp(tool, "set_instructions") == 0 && !find_ci(user, "instruction")) {
        copy_str(name, name_cap, "set_instructions", 0);
        copy_str(result, cap,
                 "error: not done. set_instructions rewrites your standing instructions; use it only "
                 "when the user asks you to change your instructions. answer the user instead.", 0);
        return;
    }
    if (strcmp(tool, "remember") == 0 && json_get(&call, "arguments", &args) == 0 &&
        json_get(&args, "note", &v) == 0 && json_string(&v, note, sizeof note) > 0) {
        char third[200];
        if (note_from(note, third, sizeof third) && strncmp(third, "The user's name", 15) == 0) {
            json_escape(esc, sizeof esc, third);
            copy_str(fixed, sizeof fixed, "{\"name\": \"remember\", \"arguments\": {\"note\": \"", esc);
            copy_str(fixed + strlen(fixed), sizeof fixed - strlen(fixed), "\"}}", 0);
            json = fixed;
            len = (uint32_t)strlen(fixed);
        }
    }
    tools_call(json, len, result, cap, name, name_cap);
    if (strcmp(tool, "remember") == 0 && strncmp(result, "saved", 5) == 0) {
        copy_str(result + strlen(result), cap - (uint32_t)strlen(result),
                 ". no more tool calls are needed: answer the user in one short sentence.", 0);
    }
}

static void agent_turn_rounds(const char *text) {
    static uint64_t failed[AGENT_ROUNDS * 8];
    static char failed_why[AGENT_ROUNDS * 8][160];
    int nfailed = 0;
    static uint32_t ids[16384];
    static struct calls calls;
    static char result[8192];
    struct seq s = {ids, 0, 16384};
    tlog_len = 0;
    tlog_defined = tlog_called = 0;
    tlog_result[0] = 0;
    tl_raw("{\"source\": \"model\", \"turns\": [{\"role\": \"user\", \"content\": ");
    tl_str(text);
    tl_raw("}");
    tmpl(&s, "\n<|im_start|>user\n");
    plain(&s, text);
    tmpl(&s, ASSISTANT_OPEN);
    for (int round = 0; round < AGENT_ROUNDS; round++) {
        if (prefill(&s) != 0) {
            return;
        }
        int stopped = generate(&calls);
        console_putc('\n');
        stats(stopped);
        if (!stopped && calls.n == 0) {
            untagged_call(&calls);
        }
        if (stopped || calls.n == 0) {
            copy_str(last_reply, sizeof last_reply, calls.reply, 0);
            if (!stopped) {
                tl_emit(calls.reply);
            }
            return;
        }
        s.n = 0;
        tmpl(&s, "\n<|im_start|>user");
        int any_failed = 0;
        for (int i = 0; i < calls.n; i++) {
            char name[32];
            uint64_t h = fnv(calls.text[i], calls.len[i]);
            int seen = -1;
            for (int k = 0; k < nfailed; k++) {
                if (failed[k] == h) {
                    seen = k;
                }
            }
            if (seen >= 0) {
                copy_str(name, sizeof name, "repeat", 0);
                copy_str(result, sizeof result,
                         "error: this is the same call that already failed, unchanged. it failed "
                         "because: ", failed_why[seen]);
                copy_str(result + strlen(result), sizeof result - strlen(result),
                         "\nchange the listing before calling define_tool again.", 0);
            } else {
                agent_call(text, calls.text[i], calls.len[i], result, sizeof result, name, sizeof name);
            }
            if (strcmp(name, "remember") == 0 && strncmp(result, "saved", 5) == 0) {
                turn_remembered = 1;
            }
            if (strncmp(result, "error", 5) == 0) {
                any_failed = 1;
                if (seen < 0 && nfailed < AGENT_ROUNDS * 8) {
                    const char *w = result + 7; /* after "error: " */
                    const char *nl = strstr_(w, "example");
                    copy_str(failed_why[nfailed], sizeof failed_why[nfailed], "", nl ? nl : w);
                    failed[nfailed++] = h;
                }
            }
            show_call(name, calls.text[i], result);
            tl_raw(", {\"role\": \"assistant\", \"tool_call\": ");
            tl_raw(calls.text[i]); /* tools_call parsed it: it is JSON */
            tl_raw("}, {\"role\": \"tool\", \"content\": ");
            tl_str(result);
            tl_raw("}");
            if (strcmp(name, "define_tool") == 0 && strncmp(result, "defined", 7) == 0 &&
                strstr_(result, "examples passed")) {
                tlog_defined = 1;
            } else if (tlog_defined && strncmp(result, "result: ", 8) == 0) {
                tlog_called = 1;
                uint32_t k = 0;
                for (const char *p = result + 8; *p && *p != '\n' && k + 1 < sizeof tlog_result; p++) {
                    tlog_result[k++] = *p;
                }
                tlog_result[k] = 0;
            }
            tmpl(&s, "\n<tool_response>\n");
            plain(&s, result);
            tmpl(&s, "\n</tool_response>");
        }
        tmpl(&s, ASSISTANT_OPEN);
        if (any_failed && temp_milli < RETRY_TEMP) {
            temp_milli = RETRY_TEMP;
        }
    }
    console_set_color(COL_DIM);
    console_write("[stopped after 6 rounds of tool calls]\n");
    console_set_color(COL_FG);
}

void model_agent(void) {
    if (!ready()) {
        return;
    }
    static char line[1024];
    console_set_color(COL_DIM);
    console_write("agent: qwen3 with tools, including ones it writes. /reset restarts with every "
                  "tool it has defined, /tools lists them, esc on an empty line leaves.\n");
    console_set_color(COL_FG);
    if (agent_system() != 0) {
        return;
    }
    for (;;) {
        console_set_color(COL_GOOD);
        console_write("you> ");
        console_set_color(COL_FG);
        int n = shell_readline(line, sizeof line);
        if (n < 0 || strcmp(line, "/exit") == 0) {
            break;
        }
        if (strcmp(line, "/reset") == 0) {
            agent_system();
            continue;
        }
        if (strcmp(line, "/tools") == 0) {
            tools_print();
            continue;
        }
        if (n == 0) {
            continue;
        }
        agent_turn(line);
    }
}

/* toolcall JSON: run a tool call without the model (tests, and by hand). */
void model_toolcall(const char *json) {
    static char result[8192];
    char name[32];
    tools_call(json, (uint32_t)strlen(json), result, sizeof result, name, sizeof name);
    show_call(name, json, result);
}
