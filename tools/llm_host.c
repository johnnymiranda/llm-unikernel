/* Host driver for kernel/llm: the same engine the kernel runs, on Linux.
     llm_host MODEL.bin tokenize "text"         ids, one line
     llm_host MODEL.bin generate "prompt" N     greedy, chat template, ids and text
     llm_host MODEL.bin raw ID,ID,... N         greedy from given ids
   Prints per-token argmax logits too, for comparing against a reference. */

#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>

#include "llm.h"
#include "llm_internal.h"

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

int main(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: llm_host MODEL tokenize TEXT | generate PROMPT N | raw IDS N\n");
        return 2;
    }
    int fd = open(argv[1], O_RDONLY);
    struct stat st;
    if (fd < 0 || fstat(fd, &st) != 0) {
        perror(argv[1]);
        return 2;
    }
    void *img = mmap(0, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    struct llm_alloc a = {xalloc, xfree};
    struct llm *m;
    const char *why;
    if (llm_open(&m, img, st.st_size, 512, 0, &a, &why) != 0) {
        fprintf(stderr, "llm_open: %s\n", why);
        return 1;
    }
    const struct llm_header *h = llm_info(m);
    static uint32_t ids[4096];
    int n = 0;
    if (strcmp(argv[2], "tokenize") == 0) {
        n = llm_encode(m, argv[3], ids, 4096);
        for (int i = 0; i < n; i++) {
            printf("%u%s", ids[i], i + 1 < n ? " " : "\n");
        }
        return 0;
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
        for (int i = 0; i < n; i++) {
            llm_forward(m, ids[i], i);
        }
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
    int steps = argc > 4 ? atoi(argv[4]) : 16;
    if (strcmp(argv[2], "generate") == 0) {
        ids[n++] = h->tok_im_start;
        n += llm_encode(m, "user\n", ids + n, 4096 - n);
        n += llm_encode(m, argv[3], ids + n, 4096 - n);
        ids[n++] = h->tok_im_end;
        n += llm_encode(m, "\n", ids + n, 4096 - n);
        ids[n++] = h->tok_im_start;
        n += llm_encode(m, "assistant\n", ids + n, 4096 - n);
        ids[n++] = h->tok_think;
        n += llm_encode(m, "\n\n", ids + n, 4096 - n);
        ids[n++] = h->tok_think_end;
        n += llm_encode(m, "\n\n", ids + n, 4096 - n);
    } else {
        for (char *p = argv[3]; *p;) {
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
    for (int i = 0; i < n; i++) {
        llm_forward(m, ids[i], i);
    }
    double t1 = now();
    int pos = n;
    printf("gen");
    fflush(stdout);
    for (int s = 0; s < steps; s++) {
        int32_t lm;
        uint32_t tok = llm_argmax(m, &lm);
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
        if (tok == h->tok_im_end || tok == h->tok_endoftext) {
            break;
        }
        llm_forward(m, tok, pos++);
        ids[pos - 1] = tok;
    }
    double t2 = now();
    printf("\ntext ");
    for (int i = n; i < pos; i++) {
        uint32_t len;
        const uint8_t *b = llm_token_bytes(m, ids[i], &len);
        fwrite(b, 1, len, stdout);
    }
    printf("\nprefill %d tok %.1f tok/s, decode %d tok %.1f tok/s\n", n, n / (t1 - t0), pos - n,
           (pos - n) / (t2 - t1));
    llm_close(m);
    return 0;
}
