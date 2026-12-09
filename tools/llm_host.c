/* Host driver for kernel/llm: the same engine the kernel runs, on Linux.
     llm_host MODEL.bin tokenize "text"         ids, one line
     llm_host MODEL.bin generate "prompt" N     greedy, chat template, ids and text
     llm_host MODEL.bin raw ID,ID,... N         greedy from given ids
     llm_host MODEL.bin llbench                 greedy tokens for the kernel's llbench
   Prints per-token argmax logits too, for comparing against a reference. */

#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "llm.h"
#include "llm_internal.h"

void llm_parallel(uint32_t rows, void (*fn)(void *, uint32_t, uint32_t), void *ctx) {
    fn(ctx, 0, rows);
}

static void *xalloc(uint64_t n) {
    void *p = aligned_alloc(64, (n + 63) & ~63ull);
    if (p) {
        memset(p, 0, n);
    }
    return p;
}

static void xfree(void *p, uint64_t n) {
    (void)n;
    free(p);
}

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec / 1e9;
}

#define HOST_CTX 4096

/* Chat template shared with the kernel's llbench. Keep the two in step:
   im_start, "user\n", prompt, im_end, "\n", im_start, "assistant\n",
   think, "\n\n", think_end, "\n\n". */
static int chat_ids(struct llm *m, const struct llm_header *h, const char *prompt, uint32_t *ids) {
    int n = 0;
    ids[n++] = h->tok_im_start;
    n += llm_encode(m, "user\n", ids + n, HOST_CTX - n);
    n += llm_encode(m, prompt, ids + n, HOST_CTX - n);
    if (n >= HOST_CTX) {
        return -1;
    }
    ids[n++] = h->tok_im_end;
    n += llm_encode(m, "\n", ids + n, HOST_CTX - n);
    if (n >= HOST_CTX) {
        return -1;
    }
    ids[n++] = h->tok_im_start;
    n += llm_encode(m, "assistant\n", ids + n, HOST_CTX - n);
    if (n >= HOST_CTX) {
        return -1;
    }
    ids[n++] = h->tok_think;
    n += llm_encode(m, "\n\n", ids + n, HOST_CTX - n);
    if (n >= HOST_CTX) {
        return -1;
    }
    ids[n++] = h->tok_think_end;
    n += llm_encode(m, "\n\n", ids + n, HOST_CTX - n);
    if (n >= HOST_CTX) {
        return -1;
    }
    return n;
}

/* llbench prompt. Teacher-forced max abs logit along the packed tokens, and
   greedy mismatches when each path picks its own next token. */
static void ll_gap(struct llm *q8, struct llm *alt, const struct llm_header *h, const uint32_t *prompt,
                   int np, int *milli, int *mis, int *tot) {
    float maxd = 0.0f;
    int bad = 0, nmis = 0, ntot = 0;
    llm_prefill(q8, prompt, (uint32_t)np, 0);
    llm_prefill(alt, prompt, (uint32_t)np, 0);
    int pos = np;
    for (int s = 0; s < 65; s++) {
        uint32_t ta = llm_argmax(q8, 0);
        uint32_t tb = llm_argmax(alt, 0);
        ntot++;
        nmis += ta != tb;
        if (s + 1 == 65 || pos >= (int)llm_ctx_len(q8)) {
            break;
        }
        llm_forward(q8, ta, (uint32_t)pos);
        llm_forward(alt, tb, (uint32_t)pos);
        pos++;
    }
    llm_prefill(q8, prompt, (uint32_t)np, 0);
    llm_prefill(alt, prompt, (uint32_t)np, 0);
    pos = np;
    for (int s = 0; s < 65; s++) {
        for (uint32_t v = 0; v < h->vocab; v++) {
            float x = q8->logits[v], y = alt->logits[v];
            if (x != x || y != y) {
                bad = 1;
            }
            float d = x - y;
            if (d < 0.0f) {
                d = -d;
            }
            if (d > maxd) {
                maxd = d;
            }
        }
        if (s + 1 == 65 || pos >= (int)llm_ctx_len(q8)) {
            break;
        }
        uint32_t ta = llm_argmax(q8, 0);
        llm_forward(q8, ta, (uint32_t)pos);
        llm_forward(alt, ta, (uint32_t)pos);
        pos++;
    }
    *milli = bad ? -1 : (int)(maxd * 1000.0f + 0.5f);
    *mis = nmis;
    *tot = ntot;
}

int main(int argc, char **argv) {
    /* q4gatellbench uses the baked Q8 keep-list. q4llbench is every matrix. */
    if (argc >= 3 && strncmp(argv[2], "q4gate", 6) == 0) {
        llm_set_q4_gate(1);
        llm_set_quant(4);
        argv[2] += 6;
    } else if (argc >= 3 && strncmp(argv[2], "q4", 2) == 0) {
        llm_set_q4_gate(0);
        llm_set_quant(4);
        argv[2] += 2;
    }
    int llbench = argc >= 3 && strcmp(argv[2], "llbench") == 0;
    int quantcheck = argc >= 3 && strcmp(argv[2], "quantcheck") == 0;
    int tensorerr = argc >= 3 && strcmp(argv[2], "tensorerr") == 0;
    int gate = argc >= 3 && strcmp(argv[2], "gate") == 0;
    if (argc < 4 && !llbench && !quantcheck && !tensorerr && !gate) {
        fprintf(stderr, "usage: llm_host MODEL tokenize TEXT | generate PROMPT N | "
                        "sample PROMPT N TEMP_MILLI | raw IDS N | llbench | quantcheck | "
                        "tensorerr START END\n");
        return 2;
    }
    int fd = open(argv[1], O_RDONLY);
    struct stat st;
    if (fd < 0 || fstat(fd, &st) != 0) {
        perror(argv[1]);
        return 2;
    }
    /* Read into anonymous memory with transparent huge pages, the way the
       kernel sees the model (2 MiB identity pages), not mmap's 4 KiB file
       pages, whose TLB misses would understate the engine. */
    size_t cap = ((size_t)st.st_size + (2u << 20) - 1) & ~(size_t)((2u << 20) - 1);
    void *img = mmap(0, cap, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    madvise(img, cap, MADV_HUGEPAGE);
    for (size_t got = 0; got < (size_t)st.st_size;) {
        ssize_t r = read(fd, (char *)img + got, st.st_size - got);
        if (r <= 0) {
            perror("read");
            return 2;
        }
        got += (size_t)r;
    }
    struct llm_alloc a = {xalloc, xfree};
    struct llm *m;
    const char *why;
    /* Clamped to the rope table. 4096 is what a 4 GiB guest keeps: the KV
       cache is f16, so that context costs what 2048 floats used to. */
    if (llm_open(&m, img, st.st_size, HOST_CTX, 0, &a, &why) != 0) {
        fprintf(stderr, "llm_open: %s\n", why);
        return 1;
    }
    const struct llm_header *h = llm_info(m);
    static uint32_t ids[HOST_CTX];
    int n = 0;
    if (strcmp(argv[2], "tokenize") == 0) {
        n = llm_encode(m, argv[3], ids, HOST_CTX);
        for (int i = 0; i < n; i++) {
            printf("%u%s", ids[i], i + 1 < n ? " " : "\n");
        }
        return 0;
    }
    if (strcmp(argv[2], "bench") == 0) {
        /* bench N: llama-bench's pp128 and tgN. A 128-token prompt through
           batched prefill, then N greedy decode steps from position 0. */
        int steps = atoi(argv[3]);
        uint32_t prompt[128];
        for (int i = 0; i < 128; i++) {
            prompt[i] = 100 + 37 * i;
        }
#ifdef LLM_PROFILE
        extern uint64_t llm_prof[8];
        memset(llm_prof, 0, sizeof llm_prof);
#endif
        double p0 = now();
        llm_prefill(m, prompt, 128, 0);
        double p1 = now();
        printf("prefill %.1f tok/s\n", 128 / (p1 - p0));
#ifdef LLM_PROFILE
        {
            const char *nm[] = {"norm+quant+silu", "qkv", "attention", "wo", "ffn", "logits"};
            uint64_t tot = 0;
            for (int i = 0; i < 6; i++) {
                tot += llm_prof[i];
            }
            for (int i = 0; i < 6; i++) {
                printf("  %-16s %5.1f%%\n", nm[i], 100.0 * llm_prof[i] / tot);
            }
        }
#endif
#ifdef LLM_PROFILE
        extern uint64_t llm_prof[8];
        memset(llm_prof, 0, sizeof llm_prof);
#endif
        /* Decode from an empty context, as llama-bench's tg test does. */
        double t0 = now();
        uint32_t tok = prompt[0];
        for (int s = 0; s < steps; s++) {
            llm_forward(m, tok, (uint32_t)s);
            tok = llm_argmax(m, 0);
        }
        double t1 = now();
        printf("decode %.2f tok/s, %.1f ms/token, %.2f GB/s of weights\n", steps / (t1 - t0),
               (t1 - t0) * 1000 / steps, (double)st.st_size * steps / (t1 - t0) / 1e9);
#ifdef LLM_PROFILE
        const char *names[] = {"norm+quant", "qkv", "attention", "wo", "ffn", "logits", "", ""};
        uint64_t tot = 0;
        for (int i = 0; i < 6; i++) {
            tot += llm_prof[i];
        }
        for (int i = 0; i < 6; i++) {
            printf("  %-11s %5.1f%%\n", names[i], 100.0 * llm_prof[i] / tot);
        }
#endif
        return 0;
    }
    if (strcmp(argv[2], "prefillcheck") == 0) {
        /* Batched prefill must give the very same logits as one token at a
           time, at every batch boundary. */
        uint32_t n = (uint32_t)atoi(argv[3]);
        uint32_t *p = malloc(n * sizeof *p);
        for (uint32_t i = 0; i < n; i++) {
            p[i] = (200 + 53 * i) % h->vocab;
        }
        llm_prefill(m, p, n, 0);
        float *a = malloc(h->vocab * 4);
        memcpy(a, m->logits, h->vocab * 4);
        for (uint32_t i = 0; i < n; i++) {
            llm_forward(m, p[i], i);
        }
        uint32_t diff = 0;
        for (uint32_t i = 0; i < h->vocab; i++) {
            diff += a[i] != m->logits[i];
        }
        printf("prefillcheck %u tokens: %u of %u logits differ\n", n, diff, h->vocab);
        return diff != 0;
    }
    if (strcmp(argv[2], "llmtest") == 0) {
        /* The kernel's llmtest command, same output: greedy from raw ids. */
        int steps = atoi(argv[3]);
        for (char *p = argv[4]; *p;) {
            ids[n++] = (uint32_t)strtoul(p, &p, 10);
            if (*p == ',') {
                p++;
            }
        }
        llm_prefill(m, ids, (uint32_t)n, 0);
        printf("llmtest");
        for (int s = 0; s < steps; s++) {
            int32_t lm;
            uint32_t tok = llm_argmax(m, &lm);
            printf(" %u:%d", tok, lm);
            llm_forward(m, tok, n + s);
        }
        printf("\n");
        return 0;
    }
    if (gate) {
        /* gate sym|asym [drop i,i,...]. drop leaves those specs on packed Q8.
           The figure is the llbench gate: 65 greedy tokens and the teacher-forced
           max absolute logit. */
        if (argc < 4 || (strcmp(argv[3], "sym") != 0 && strcmp(argv[3], "asym") != 0 &&
                         strcmp(argv[3], "g16") != 0)) {
            fprintf(stderr, "usage: llm_host MODEL gate sym|asym|g16 [drop i,i,...]\n");
            return 2;
        }
        int nspec = 1 + (int)h->n_layers * 7;
        uint8_t on[256];
        memset(on, 1, sizeof on);
        if (argc >= 6 && strcmp(argv[4], "drop") == 0) {
            for (char *p = argv[5]; *p;) {
                int i = (int)strtol(p, &p, 10);
                if (i >= 0 && i < nspec) {
                    on[i] = 0;
                }
                if (*p == ',') {
                    p++;
                }
            }
        }
        llm_set_q4_asym(strcmp(argv[3], "asym") == 0);
        llm_set_q4_group(strcmp(argv[3], "g16") == 0 ? 16 : 32);
        llm_set_q4_keep(on, nspec);
        llm_set_quant(4);
        struct llm *q4;
        if (llm_open(&q4, img, st.st_size, HOST_CTX, 0, &a, &why) != 0) {
            fprintf(stderr, "llm_open q4: %s\n", why);
            return 1;
        }
        uint32_t prompt[HOST_CTX];
        int np = chat_ids(m, h, "The capital of France is", prompt);
        if (np < 0) {
            fprintf(stderr, "prompt does not fit\n");
            return 1;
        }
        int milli = 0, mis = 0, tot = 0;
        ll_gap(m, q4, h, prompt, np, &milli, &mis, &tot);
        printf("gate %s max_abs_milli %d greedy_mismatch %d/%d\n", argv[3], milli, mis, tot);
        llm_close(q4);
        llm_set_q4_asym(0);
        llm_set_q4_group(32);
        llm_set_q4_keep(0, 0);
        llm_set_quant(8);
        llm_close(m);
        return 0;
    }
    if (strcmp(argv[2], "spec") == 0) {
        /* Same greedy sequence as llbench. A 4-bit draft proposes k tokens and
           one packed batch checks them. */
        int k = argc >= 4 ? atoi(argv[3]) : 4;
        if (k < 1 || k > 8) {
            fprintf(stderr, "usage: llm_host MODEL spec K    K is 1..8\n");
            return 2;
        }
        llm_set_q4_asym(0);
        llm_set_q4_gate(0);
        llm_set_q4_keep(0, 0);
        llm_set_quant(4);
        struct llm *draft;
        if (llm_open(&draft, img, st.st_size, HOST_CTX, 0, &a, &why) != 0) {
            fprintf(stderr, "llm_open draft: %s\n", why);
            return 1;
        }
        uint32_t prompt[HOST_CTX];
        int np = chat_ids(m, h, "The capital of France is", prompt);
        if (np < 0) {
            fprintf(stderr, "prompt does not fit\n");
            return 1;
        }
        llm_prefill(m, prompt, (uint32_t)np, 0);
        llm_prefill(draft, prompt, (uint32_t)np, 0);
        uint32_t out[1 + 64];
        out[0] = llm_argmax(m, 0);
        uint32_t pos = (uint32_t)np;
        llm_forward(m, out[0], pos);
        llm_forward(draft, out[0], pos);
        pos++;
        int produced = 0, acc_n = 0, prop_n = 0;
        double t0 = now();
        while (produced < 64 && pos < llm_ctx_len(m)) {
            int room = 64 - produced;
            int kd = k < room ? k : room;
            uint32_t drafts[8], preds[8];
            for (int i = 0; i < kd; i++) {
                drafts[i] = llm_argmax(draft, 0);
                llm_forward(draft, drafts[i], pos + (uint32_t)i);
            }
            uint32_t pred = llm_argmax(m, 0);
            if (llm_forward_verify(m, drafts, (uint32_t)kd, pos, preds) != 0) {
                fprintf(stderr, "verify failed\n");
                return 1;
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
            if (acc < kd && produced < 64) {
                out[1 + produced] = fix;
                produced++;
                if (produced < 64 && pos + 1 < llm_ctx_len(m)) {
                    llm_forward(m, fix, pos);
                    llm_forward(draft, fix, pos);
                    pos++;
                }
            }
        }
        double dt = now() - t0;
        printf("spec k %d accept %d/%d decode %.2f tok/s\n", k, acc_n, prop_n, produced / dt);
        printf("llbench tokens");
        for (int i = 0; i < 1 + produced; i++) {
            printf(" %u", out[i]);
        }
        printf("\n");
        llm_close(draft);
        llm_set_quant(8);
        llm_close(m);
        return 0;
    }
    if (tensorerr) {
        /* Quantize one spec at a time (0 = tied embedding, then 7 per layer:
           q, k, v, o, gate, up, down) and report the llbench teacher-forced
           gap and greedy mismatches against the packed path. */
        if (argc < 5) {
            fprintf(stderr, "usage: llm_host MODEL tensorerr START END\n");
            return 2;
        }
        int start = atoi(argv[3]);
        int end = atoi(argv[4]);
        uint32_t prompt[HOST_CTX];
        int np = chat_ids(m, h, "The capital of France is", prompt);
        if (np < 0) {
            fprintf(stderr, "prompt does not fit\n");
            return 1;
        }
        const char *kinds[] = {"q", "k", "v", "o", "gate", "up", "down"};
        for (int idx = start; idx <= end; idx++) {
            uint8_t on[256];
            memset(on, 0, sizeof on);
            if (idx >= 0 && idx < 256) {
                on[idx] = 1;
            }
            llm_set_q4_asym(0);
            llm_set_q4_keep(on, 256);
            llm_set_quant(4);
            struct llm *q4;
            double t0 = now();
            if (llm_open(&q4, img, st.st_size, HOST_CTX, 0, &a, &why) != 0) {
                fprintf(stderr, "llm_open q4: %s\n", why);
                return 1;
            }
            int milli = 0, mis = 0, tot = 0;
            ll_gap(m, q4, h, prompt, np, &milli, &mis, &tot);
            const char *name = "embed";
            int layer = -1;
            if (idx > 0) {
                layer = (idx - 1) / 7;
                name = kinds[(idx - 1) % 7];
            }
            printf("tensorerr %d layer %d %s max_abs_milli %d greedy_mismatch %d/%d %.1fs\n", idx,
                   layer, name, milli, mis, tot, now() - t0);
            fflush(stdout);
            llm_close(q4);
        }
        llm_set_quant(8);
        llm_set_q4_keep(0, 0);
        llm_close(m);
        return 0;
    }
    if (quantcheck) {
        /* The packed image is already Q8. This compares an opt-in 4-bit
           requantization against that path on the fixed llmtest ids and the
           llbench prompt. Logits are teacher-forced along the Q8 tokens.
           Greedy counts are each path choosing its own next token. */
        struct llm *q4;
        llm_set_quant(4);
        if (llm_open(&q4, img, st.st_size, HOST_CTX, 0, &a, &why) != 0) {
            fprintf(stderr, "llm_open q4: %s\n", why);
            return 1;
        }
        float maxd = 0.0f;
        int bad = 0, mis = 0, tot = 0;
        /* A Q4 batch has to land on the same logits as Q4 one token at a time.
           The two loops accumulate in the same order, so this is a tight bound. */
        {
            uint32_t p[8];
            for (int i = 0; i < 8; i++) {
                p[i] = 10 + 3 * i;
            }
            llm_prefill(q4, p, 8, 0);
            float *saved = malloc((size_t)h->vocab * 4);
            memcpy(saved, q4->logits, (size_t)h->vocab * 4);
            for (int i = 0; i < 8; i++) {
                llm_forward(q4, p[i], (uint32_t)i);
            }
            for (uint32_t v = 0; v < h->vocab; v++) {
                float d = saved[v] - q4->logits[v];
                if (d < 0.0f) {
                    d = -d;
                }
                if (d > 0.002f) {
                    bad = 1;
                }
            }
            free(saved);
        }
        uint32_t fixed[8] = {1, 2, 3, 256, 257, 40, 41, 42};
        uint32_t prompt[HOST_CTX];
        int np = chat_ids(m, h, "The capital of France is", prompt);
        if (np < 0) {
            fprintf(stderr, "prompt does not fit\n");
            return 1;
        }
        struct {
            const uint32_t *ids;
            int n, steps;
        } runs[2] = {{fixed, 8, 24}, {prompt, np, 65}};
        for (int r = 0; r < 2; r++) {
            llm_prefill(m, runs[r].ids, (uint32_t)runs[r].n, 0);
            llm_prefill(q4, runs[r].ids, (uint32_t)runs[r].n, 0);
            int pos = runs[r].n;
            for (int s = 0; s < runs[r].steps; s++) {
                uint32_t ta = llm_argmax(m, 0);
                uint32_t tb = llm_argmax(q4, 0);
                tot++;
                mis += ta != tb;
                if (s + 1 == runs[r].steps || pos >= (int)llm_ctx_len(m)) {
                    break;
                }
                llm_forward(m, ta, (uint32_t)pos);
                llm_forward(q4, tb, (uint32_t)pos);
                pos++;
            }
            llm_prefill(m, runs[r].ids, (uint32_t)runs[r].n, 0);
            llm_prefill(q4, runs[r].ids, (uint32_t)runs[r].n, 0);
            pos = runs[r].n;
            for (int s = 0; s < runs[r].steps; s++) {
                for (uint32_t v = 0; v < h->vocab; v++) {
                    float x = m->logits[v], y = q4->logits[v];
                    if (x != x || y != y) {
                        bad = 1;
                    }
                    float d = x - y;
                    if (d < 0.0f) {
                        d = -d;
                    }
                    if (d > maxd) {
                        maxd = d;
                    }
                }
                if (s + 1 == runs[r].steps || pos >= (int)llm_ctx_len(m)) {
                    break;
                }
                uint32_t ta = llm_argmax(m, 0);
                llm_forward(m, ta, (uint32_t)pos);
                llm_forward(q4, ta, (uint32_t)pos);
                pos++;
            }
        }
        int milli = (int)(maxd * 1000.0f + 0.5f);
        printf("quantcheck max_abs_milli %d greedy_mismatch %d/%d\n", milli, mis, tot);
        llm_close(q4);
        llm_close(m);
        /* NaN, or a Q4 batch that drifted from Q4 one token at a time. The
           size of the gap against the default path is printed, not capped:
           the tiny model locks its own line in make test-llm. */
        return bad ? 1 : 0;
    }
    if (llbench) {
        /* Same prompt, seed, and step count as the kernel's llbench. The
           kernel prints the timings; this prints the greedy token ids. */
        n = chat_ids(m, h, "The capital of France is", ids);
        if (n < 0) {
            fprintf(stderr, "prompt does not fit in %d tokens\n", HOST_CTX);
            return 1;
        }
        llm_prefill(m, ids, (uint32_t)n, 0);
        enum { DECODE = 64 };
        uint32_t out[1 + DECODE];
        int k = 0;
        int pos = n;
        out[k++] = llm_argmax(m, 0);
        for (int s = 0; s < DECODE && pos < (int)llm_ctx_len(m); s++) {
            llm_forward(m, out[k - 1], (uint32_t)pos++);
            out[k++] = llm_argmax(m, 0);
        }
        printf("llbench tokens");
        for (int i = 0; i < k; i++) {
            printf(" %u", out[i]);
        }
        printf("\n");
        llm_close(m);
        return 0;
    }
    int steps = argc > 4 ? atoi(argv[4]) : 16;
    int sample = strcmp(argv[2], "sample") == 0;
    uint32_t temp_milli = sample && argc > 5 ? (uint32_t)atoi(argv[5]) : 0;
    uint64_t rng = (uint64_t)time(0) ^ (uint64_t)getpid() << 17;
    if (strcmp(argv[2], "generate") == 0 || sample) {
        n = chat_ids(m, h, argv[3], ids);
        if (n < 0) {
            fprintf(stderr, "prompt does not fit in %d tokens\n", HOST_CTX);
            return 1;
        }
    } else {
        for (char *p = argv[3]; *p;) {
            if (n >= HOST_CTX) {
                fprintf(stderr, "prompt does not fit in %d tokens\n", HOST_CTX);
                return 1;
            }
            ids[n++] = (uint32_t)strtoul(p, &p, 10);
            if (*p == ',') {
                p++;
            }
        }
    }
    printf("prompt");
    for (int i = 0; i < n; i++) {
        printf(" %u", ids[i]);
    }
    printf("\n");
    double t0 = now();
    llm_prefill(m, ids, (uint32_t)n, 0);
    double t1 = now();
    int pos = n;
    if (pos > (int)llm_ctx_len(m)) {
        fprintf(stderr, "prompt %d tokens exceeds context %u\n", pos, llm_ctx_len(m));
        return 1;
    }
    printf("gen");
    fflush(stdout);
    const char *why_stop = "cap";
    for (int s = 0; s < steps; s++) {
        if (pos >= (int)llm_ctx_len(m) || pos >= HOST_CTX) {
            break;
        }
        int32_t lm = 0;
        uint32_t tok = sample ? llm_sample(m, temp_milli, 20, 800, &rng) : llm_argmax(m, &lm);
        if (getenv("LLM_MARGIN")) {
            float best = m->logits[tok], second = -1e30f;
            for (uint32_t v = 0; v < h->vocab; v++) {
                if (v != tok && m->logits[v] > second) {
                    second = m->logits[v];
                }
            }
            printf(" %u(%.3f)", tok, best - second);
        } else {
            printf(" %u", tok);
        }
        fflush(stdout);
        if (tok == h->tok_im_end) {
            why_stop = "im_end";
            break;
        }
        if (tok == h->tok_endoftext) {
            why_stop = "eot";
            break;
        }
        llm_forward(m, tok, (uint32_t)pos);
        ids[pos] = tok;
        pos++;
    }
    double t2 = now();
    printf("\ntext ");
    for (int i = n; i < pos; i++) {
        uint32_t len;
        const uint8_t *b = llm_token_bytes(m, ids[i], &len);
        fwrite(b, 1, len, stdout);
    }
    printf("\nprefill %d tok %.1f tok/s, decode %d tok %.1f tok/s\n", n, n / (t1 - t0), pos - n,
           (pos - n) / (t2 - t1 > 0 ? t2 - t1 : 1));
    printf("stop %s\n", why_stop);
    llm_close(m);
    return 0;
}
