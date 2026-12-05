#ifndef LLM_UNIKERNEL_LLM_INTERNAL_H
#define LLM_UNIKERNEL_LLM_INTERNAL_H

#include <stdint.h>

#include "llm.h"
#include "string.h"

#define LLM_MAX_ALLOCS 16
#define LLM_TOP_K_MAX 64
#ifndef LLM_BATCH
#define LLM_BATCH 32 /* prompt tokens per weight pass */
#endif

struct llm {
    const uint8_t *base;
    const struct llm_header *h;
    const struct llm_layer *L;
    uint32_t ctx;
    float *x, *xb, *xb2, *q, *hb, *hb2, *att, *logits;
    int8_t *xq;
    float *xs;
    void *xa; /* matmat scratch: |x| per 32-byte block */
    uint16_t *kcache, *vcache; /* [layer][pos][kv_dim], IEEE half, as llama.cpp keeps them */
    struct llm_alloc a;
    struct {
        void *p;
        uint64_t bytes;
    } allocs[LLM_MAX_ALLOCS];
    int nallocs;
};

float llm_expf(float x);

#endif
