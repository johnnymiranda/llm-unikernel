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
/* KV is allocated in chunks of this many positions, the first time a
   position in the chunk is written. 32 chunks cover an 8192 context. */
#define LLM_KV_CHUNK 256u
#define LLM_KV_MAX_CHUNKS 32u

struct llm {
    const uint8_t *base;
    const struct llm_header *h;
    const struct llm_layer *L;
    uint32_t ctx;
    float *x, *xb, *xb2, *q, *hb, *hb2, *att, *logits;
    int8_t *xq;
    float *xs;
    void *xa; /* matmat scratch: |x| per 32-byte block */
    /* [layer * kv_nchunks + pos/LLM_KV_CHUNK]. Null until that chunk is written. */
    uint16_t **kchunk, **vchunk;
    uint32_t kv_nchunks;
    uint64_t kv_chunk_bytes;
    uint64_t kv_resident;
    struct llm_alloc a;
    /* 4: weights were requantized to 4 bits per value at open. 8: the packed
       Q8 image, which is the bit-identical path. */
    int quant_bits;
    void *q4;
    int nq4;
    float *vlogits; /* lazy, 8 * vocab, for a verifying prefill */
    struct {
        void *p;
        uint64_t bytes;
    } allocs[LLM_MAX_ALLOCS];
    int nallocs;
};

float llm_expf(float x);

/* Run fn on [0, rows) worth of independent outputs. The kernel splits that
   range across CPUs; the host runs it on the caller. */
void llm_parallel(uint32_t rows, void (*fn)(void *ctx, uint32_t begin, uint32_t end), void *ctx);

#endif
