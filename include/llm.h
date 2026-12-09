#ifndef LLM_UNIKERNEL_LLM_H
#define LLM_UNIKERNEL_LLM_H

#include <stdint.h>

/* The flat model image tools/pack_model.py writes from a Q8_0 GGUF, and the
   inference engine that reads it in place (it arrives as a boot module).

   Everything is little-endian. Offsets are from the start of the image and
   64-byte aligned. A Q8 matrix of R rows by C columns (C a multiple of 32)
   is f32 scales[R*C/32] at `off`, then int8 quants[R*C] at
   off + align64(R*C/32*4): row-major, one scale per 32 consecutive weights
   of a row. Vectors are f32. Weight = quant * scale, as in GGML's Q8_0. */

#define LLM_MAGIC 0x00385155584d4c4cull /* "LLMUXQ8\0" */
#define LLM_VERSION 1

struct llm_layer {
    uint64_t attn_norm, wq, wk, wv, q_norm, k_norm, wo; /* offsets */
    uint64_t ffn_norm, w_gate, w_up, w_down;
};

struct llm_header {
    uint64_t magic;
    uint32_t version;
    uint32_t header_size;
    uint64_t total_size;

    uint32_t dim, n_layers, n_heads, n_kv_heads, head_dim, hidden_dim, vocab;
    uint32_t rope_len;  /* positions in the rope table: the longest context */
    float rope_theta;   /* informational; the table is precomputed */
    float rms_eps;

    /* special tokens */
    uint32_t tok_endoftext, tok_im_start, tok_im_end, tok_think, tok_think_end;
    uint32_t pad0;

    uint64_t embed;     /* Q8 [vocab, dim]; also the output head (tied) */
    uint64_t out_norm;  /* f32 [dim] */
    uint64_t rope_cos;  /* f32 [rope_len][head_dim/2] */
    uint64_t rope_sin;
    uint64_t layers;    /* struct llm_layer [n_layers] */

    /* Tokenizer. tok_off: uint32 [vocab+1] into tok_bytes, the raw bytes of
       each token (byte-level BPE undone). merges: sorted by key
       (left << 32 | right), each {uint64 key; uint32 rank; uint32 result}.
       byte_tok: uint32 [256], the token for each single byte. */
    uint64_t tok_off, tok_bytes, merges, byte_tok;
    uint32_t n_merges;
    uint32_t pad1;
};

struct llm_merge {
    uint64_t key;
    uint32_t rank;
    uint32_t result;
};

/* ------------------------------------------------------------ engine API
   Integers and pointers only: callers are built without SSE. */

struct llm;

struct llm_alloc {
    void *(*alloc)(uint64_t bytes); /* zeroed, 64-byte aligned */
    void (*free)(void *p, uint64_t bytes);
};

/* Bind an image already in memory. ctx_len 0 picks the largest context that
   fits in `budget` bytes of KV cache (capped by the rope table). Returns 0
   or a negative error and sets *why. */
int llm_open(struct llm **out, const void *image, uint64_t size, uint32_t ctx_len,
             uint64_t budget, const struct llm_alloc *a, const char **why);
void llm_close(struct llm *m);
const struct llm_header *llm_info(const struct llm *m);
uint32_t llm_ctx_len(const struct llm *m);

/* Tokenizer. Returns the number of ids written (at most cap). */
int llm_encode(const struct llm *m, const char *text, uint32_t *ids, int cap);
/* The token whose bytes are exactly `text` (e.g. "<tool_call>"), or
   0xFFFFFFFF. A linear scan: look things up once. */
uint32_t llm_token_find(const struct llm *m, const char *text);
/* Raw bytes of a token; *len set. */
const uint8_t *llm_token_bytes(const struct llm *m, uint32_t id, uint32_t *len);

/* Run one token at position pos (0-based, < ctx_len) through the model,
   updating the KV cache. Logits are kept inside. */
void llm_forward(struct llm *m, uint32_t token, uint32_t pos);
/* Run n tokens (1..8) at pos..pos+n-1 in one weight pass. argmax_out[i] is the
   greedy token the logits predict after consuming ids[i]. The packed path's
   per-token argmax matches n llm_forward calls. */
int llm_forward_verify(struct llm *m, const uint32_t *ids, uint32_t n, uint32_t pos,
                       uint32_t *argmax_out);
/* The same for a run of n tokens at positions pos..pos+n-1, batched so a
   prompt reads each weight once per batch; logits for the last token. Gives
   the same logits as n llm_forward calls. */
void llm_prefill(struct llm *m, const uint32_t *ids, uint32_t n, uint32_t pos);
/* A saved stretch of the KV cache: positions [from, to) copied between the
   model and buf, which holds cap positions (llm_kv_bytes(m, cap) bytes).
   Restoring a prompt's keys and values is a memcpy, not a prefill. */
uint64_t llm_kv_bytes(const struct llm *m, uint32_t cap);
/* Bytes of KV actually resident. llm_open does not allocate the full cache. */
uint64_t llm_kv_resident(const struct llm *m);
void llm_kv_copy(struct llm *m, void *buf, uint32_t cap, uint32_t from, uint32_t to, int into_model);
/* Pick the next token from the last logits. temp_milli 0 is greedy;
   otherwise temperature temp_milli/1000 with top-k and top-p
   (top_p_milli/1000). rng is a caller-owned xorshift state. */
uint32_t llm_sample(struct llm *m, uint32_t temp_milli, uint32_t top_k, uint32_t top_p_milli,
                    uint64_t *rng);
/* For tests: the argmax and its logit * 1000, rounded. */
uint32_t llm_argmax(const struct llm *m, int32_t *logit_milli);
/* How many CPUs share a matvec. 1 (the default) runs every row on the caller,
   which is the bit-identical one-core loop. The kernel sets this after it
   brings processors up; the host leaves it at 1. */
void llm_set_parallel(int ncpus);
/* Call before llm_open. 8 (the default) reads the packed Q8 weights. 4 builds
   a second, 4-bit copy and runs that. The default path does not change. */
void llm_set_quant(int bits);
/* Call before llm_open, with quant 4. on[i] selects spec i (0 is the tied
   embedding, then 7 matrices per layer: q, k, v, o, gate, up, down). A null
   mask quantizes every matrix. Matrices left out stay on the packed Q8
   bytes. */
void llm_set_q4_keep(const uint8_t *on, int n);
/* Call before llm_open, with quant 4. Nonzero stores an fp16 scale and an
   fp16 minimum per 32 weights (codes 0..15). Zero is the symmetric scale. */
void llm_set_q4_asym(int on);
/* Call before llm_open, with quant 4. 16 uses a symmetric scale per 16
   weights. Anything else is the 32-weight block. Ignored when the asymmetric
   scale is on. */
void llm_set_q4_group(int group);
/* Call before llm_open, with quant 4. On the measured 0.6B shape, leaves the
   tensors in the baked list on packed Q8 so greedy llbench tokens match the
   packed path. Other shapes quantize every matrix. */
void llm_set_q4_gate(int on);

#endif
