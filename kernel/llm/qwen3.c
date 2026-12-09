/* Qwen3 inference: Q8_0 weights read in place from the packed
   image, f32 activations quantized to Q8 per 32-block for each matrix-vector
   product, AVX2 integer dot products, f32 attention with a KV cache.

   Built with AVX2/FMA (x86-64-v3) and SSE enabled; the rest of the kernel is
   general-registers-only, so nothing here takes or returns a float across
   the API in include/llm.h. Interrupt handlers never touch vector registers,
   so they need no FPU save. Freestanding: the only outside calls are the
   allocator callbacks and memset/memcpy. */

#define _MM_MALLOC_H_INCLUDED /* immintrin.h without mm_malloc.h's stdlib.h */
#include <immintrin.h>

#include "llm.h"
#include "llm_internal.h"

#define ALIGN64(x) (((x) + 63ull) & ~63ull)

/* -DLLM_PROFILE: cycle counts per stage, for tools/llm_host.c bench. */
#ifdef LLM_PROFILE
uint64_t llm_prof[8];
static inline uint64_t tsc(void) {
    uint32_t lo, hi;
    __asm__ volatile("rdtsc" : "=a"(lo), "=d"(hi));
    return ((uint64_t)hi << 32) | lo;
}
#define PROF_START uint64_t prof_t = tsc()
#define PROF(i) do { uint64_t prof_n = tsc(); llm_prof[i] += prof_n - prof_t; prof_t = prof_n; } while (0)
#else
#define PROF_START
#define PROF(i)
#endif

/* 1 runs every row on the caller. Above that, rows are split across CPUs.
   Each row is still the loop below, so the logits do not move. */
static int par_cpus = 1;
static int want_quant = 8;

void llm_set_parallel(int n) {
    par_cpus = n > 1 ? n : 1;
}

void llm_set_quant(int bits) {
    want_quant = bits == 4 ? 4 : 8;
}

/* Which of the spec-order matrices get a 4-bit copy. -1 means every matrix,
   which is what `quant 4` does. A mask quantizes only the entries that are
   set; the rest stay on the packed Q8 bytes. */
static uint8_t q4_keep[256];
static int q4_keep_n = -1;

void llm_set_q4_keep(const uint8_t *on, int n) {
    q4_keep_n = -1;
    if (!on || n <= 0) {
        return;
    }
    if (n > 256) {
        n = 256;
    }
    for (int i = 0; i < n; i++) {
        q4_keep[i] = on[i] ? 1 : 0;
    }
    for (int i = n; i < 256; i++) {
        q4_keep[i] = 0;
    }
    q4_keep_n = n;
}

static int q4_gate_active;
static int q4_kept_q8(int i);

static int q4_wanted(int i) {
    if (q4_gate_active) {
        return !q4_kept_q8(i);
    }
    if (q4_keep_n < 0) {
        return 1;
    }
    return i < q4_keep_n && q4_keep[i];
}

/* Nonzero: each 32-weight block stores fp16 scale and fp16 min, codes 0..15,
   value = min + code * scale. Zero: the symmetric scale, codes -8..7. */
static int q4_asym;

void llm_set_q4_asym(int on) {
    q4_asym = on ? 1 : 0;
}

/* 16: symmetric scale per 16 weights. 32 (the default): per 32. */
static int q4_group = 32;

void llm_set_q4_group(int group) {
    q4_group = group == 16 ? 16 : 32;
}

/* Spec indices that stay on packed Q8 when the gate is requested. Chosen by
   teacher-forced logit error on Qwen3-0.6B so the 65 llbench tokens match
   the packed path. Sorted for the lookup. */
static const uint16_t q4_q8_keep[] = {
    0, 1, 2, 3, 4, 5, 6, 7, 10, 12, 13, 14,
    15, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27,
    28, 29, 30, 31, 33, 34, 35, 36, 38, 40, 41, 42,
    47, 48, 49, 51, 52, 55, 57, 58, 59, 60, 62, 63,
    64, 66, 67, 69, 70, 71, 74, 75, 76, 78, 79, 80,
    82, 85, 87, 94, 98, 100, 106, 108, 111, 114, 115, 116,
    118, 119, 120, 122, 123, 126, 128, 129, 132, 133, 136, 139,
    142, 147, 149, 150, 155, 169, 176, 177, 180, 188, 190, 194,
    195, 196,
};
static int q4_gate_req;

void llm_set_q4_gate(int on) {
    q4_gate_req = on ? 1 : 0;
}

static int q4_kept_q8(int i) {
    int lo = 0;
    int hi = (int)(sizeof q4_q8_keep / sizeof q4_q8_keep[0]);
    while (lo < hi) {
        int mid = (lo + hi) / 2;
        if (q4_q8_keep[mid] == i) {
            return 1;
        }
        if (q4_q8_keep[mid] < i) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    return 0;
}

/* ------------------------------------------------------------ math */

float llm_expf(float x) {
    /* exp(x) = 2^n * exp(r), r = x - n ln2 in [-ln2/2, ln2/2]. Degree-6
       Taylor on r: relative error below 2e-7, plenty for softmax and SiLU. */
    if (x > 88.0f) {
        x = 88.0f;
    }
    if (x < -87.0f) {
        return 0.0f;
    }
    float n = __builtin_floorf(x * 1.44269504f + 0.5f);
    float r = x - n * 0.693145752f - n * 1.42860677e-6f;
    float p = 1.0f + r * (1.0f + r * (0.5f + r * (0.166666667f + r * (0.0416666667f +
              r * (0.00833333333f + r * 0.00138888889f)))));
    union {
        float f;
        int32_t i;
    } u;
    u.i = ((int32_t)n + 127) << 23;
    return p * u.f;
}

/* llm_expf on eight lanes: the same operations in the same order (no fused
   multiply-adds), so each lane equals the scalar result bit for bit. */
static inline __m256 exp8(__m256 x) {
    x = _mm256_min_ps(x, _mm256_set1_ps(88.0f));
    __m256 zero_mask = _mm256_cmp_ps(x, _mm256_set1_ps(-87.0f), _CMP_LT_OQ);
    __m256 n = _mm256_floor_ps(_mm256_add_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.44269504f)),
                                             _mm256_set1_ps(0.5f)));
    __m256 r = _mm256_sub_ps(_mm256_sub_ps(x, _mm256_mul_ps(n, _mm256_set1_ps(0.693145752f))),
                             _mm256_mul_ps(n, _mm256_set1_ps(1.42860677e-6f)));
    __m256 p = _mm256_add_ps(_mm256_set1_ps(0.00833333333f), _mm256_mul_ps(r, _mm256_set1_ps(0.00138888889f)));
    p = _mm256_add_ps(_mm256_set1_ps(0.0416666667f), _mm256_mul_ps(r, p));
    p = _mm256_add_ps(_mm256_set1_ps(0.166666667f), _mm256_mul_ps(r, p));
    p = _mm256_add_ps(_mm256_set1_ps(0.5f), _mm256_mul_ps(r, p));
    p = _mm256_add_ps(_mm256_set1_ps(1.0f), _mm256_mul_ps(r, p));
    p = _mm256_add_ps(_mm256_set1_ps(1.0f), _mm256_mul_ps(r, p));
    __m256i e = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvttps_epi32(n), _mm256_set1_epi32(127)), 23);
    return _mm256_andnot_ps(zero_mask, _mm256_mul_ps(p, _mm256_castsi256_ps(e)));
}

static float hsum8(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    lo = _mm_add_ps(lo, hi);
    lo = _mm_add_ps(lo, _mm_movehl_ps(lo, lo));
    lo = _mm_add_ss(lo, _mm_shuffle_ps(lo, lo, 1));
    return _mm_cvtss_f32(lo);
}

static float dot_f32(const float *a, const float *b, uint32_t n) {
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    uint32_t i = 0;
    for (; i + 16 <= n; i += 16) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), acc1);
    }
    float s = hsum8(_mm256_add_ps(acc0, acc1));
    for (; i < n; i++) {
        s += a[i] * b[i];
    }
    return s;
}

/* The KV cache holds halves: a 4096 context costs what 2048 did in floats.
   n is a multiple of 8 (head_dim % 16 == 0). */
static float dot_f16(const float *a, const uint16_t *b, uint32_t n) {
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    uint32_t i = 0;
    for (; i + 16 <= n; i += 16) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i),
                               _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(b + i))), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8),
                               _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(b + i + 8))), acc1);
    }
    for (; i < n; i += 8) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i),
                               _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(b + i))), acc0);
    }
    return hsum8(_mm256_add_ps(acc0, acc1));
}

static void axpy_f16(float *out, float w, const uint16_t *v, uint32_t n) {
    __m256 ww = _mm256_set1_ps(w);
    for (uint32_t i = 0; i < n; i += 8) {
        __m256 vv = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(v + i)));
        _mm256_storeu_ps(out + i, _mm256_fmadd_ps(ww, vv, _mm256_loadu_ps(out + i)));
    }
}

static void to_f16(uint16_t *dst, const float *src, uint64_t n) {
    for (uint64_t i = 0; i < n; i += 8) {
        _mm_storeu_si128((__m128i *)(dst + i),
                         _mm256_cvtps_ph(_mm256_loadu_ps(src + i), _MM_FROUND_TO_NEAREST_INT));
    }
}

static void rmsnorm(float *out, const float *x, const float *w, uint32_t n, float eps) {
    float ss = dot_f32(x, x, n) / (float)n + eps;
    float inv = 1.0f / __builtin_sqrtf(ss);
    for (uint32_t i = 0; i < n; i++) {
        out[i] = x[i] * inv * w[i];
    }
}

/* ------------------------------------------------------------ Q8 matvec */

/* x (n floats, n % 32 == 0) -> int8 quants and one scale per 32. */
static void quantize_q8(const float *x, uint32_t n, int8_t *q, float *s) {
    for (uint32_t b = 0; b < n / 32; b++) {
        const float *v = x + b * 32;
        __m256 amax = _mm256_setzero_ps();
        const __m256 sign = _mm256_set1_ps(-0.0f);
        for (int i = 0; i < 32; i += 8) {
            amax = _mm256_max_ps(amax, _mm256_andnot_ps(sign, _mm256_loadu_ps(v + i)));
        }
        __m128 m = _mm_max_ps(_mm256_castps256_ps128(amax), _mm256_extractf128_ps(amax, 1));
        m = _mm_max_ps(m, _mm_movehl_ps(m, m));
        m = _mm_max_ss(m, _mm_shuffle_ps(m, m, 1));
        float d = _mm_cvtss_f32(m) / 127.0f;
        float id = d > 0.0f ? 1.0f / d : 0.0f;
        /* GGML keeps this scale as fp16; round it the same way so the
           products match llama.cpp's, not just approximate them. */
        s[b] = _cvtsh_ss(_cvtss_sh(d, 0));
        __m256 mul = _mm256_set1_ps(id);
        __m256i i0 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(v), mul));
        __m256i i1 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(v + 8), mul));
        __m256i i2 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(v + 16), mul));
        __m256i i3 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(v + 24), mul));
        /* Pack 32-bit to 16 to 8; packs interleave 128-bit lanes, so fix
           the order with a permute. */
        __m256i p01 = _mm256_packs_epi32(i0, i1);
        __m256i p23 = _mm256_packs_epi32(i2, i3);
        __m256i p = _mm256_packs_epi16(p01, p23);
        p = _mm256_permutevar8x32_epi32(p, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
        _mm256_storeu_si256((__m256i *)(q + b * 32), p);
    }
}

/* maddubs multiplies unsigned by signed bytes, so the dot product of two
   signed blocks is |x| * (w with x's sign). |x| depends only on the
   activation, so it is computed once per matvec (xa); each weight block then
   costs one sign, one maddubs, one madd, one convert, and one FMA. */
static inline __m256 dot_block(const int8_t *w, __m256i xa, __m256i xv) {
    __m256i wv = _mm256_loadu_si256((const __m256i *)w);
    __m256i prod = _mm256_maddubs_epi16(xa, _mm256_sign_epi8(wv, xv));
    return _mm256_cvtepi32_ps(_mm256_madd_epi16(prod, _mm256_set1_epi16(1)));
}

#define MAX_BLOCKS 256 /* cols up to 8192 */

/* out[t*ldo + r] = sum_c W[r,c] * x_t[c] for n activation vectors x_t
   (quantized: xq + t*cols, xs + t*cols/32), against a packed Q8 matrix at
   `off`. xa is scratch for n*cols/32 blocks.

   Per row, two independent accumulators, which is what llama.cpp's
   ggml_vec_dot_q8_0_q8_0 does. Measured on a Ryzen 7 3800X, one core: this
   shape streams 16.4 GB/s of weights in decode (n = 1); four rows per pass
   sharing the activation loads managed only 11.8, and software prefetch made
   either slower. The hardware prefetcher wants one sequential stream. Extra
   CPUs take disjoint spans of rows and run this same loop; a row's sum does
   not depend on any other row.

   For a prompt (n up to LLM_BATCH), each 1 KiB row is read from memory once
   and reused from L1 for every token: prefill is bound by arithmetic, not by
   streaming the weights n times. */

static void mat_rows(void *v, uint32_t r0, uint32_t r1);
static void mat_rows2(void *v, uint32_t r0, uint32_t r1);

struct row_job {
    float *out;
    float *out_b;
    uint32_t ldo, cols, nb, n;
    const float *ws, *ws_b;
    const int8_t *wq, *wq_b;
    const int8_t *xq;
    const float *xs;
    const __m256i *xa;
};

__attribute__((always_inline)) static inline void mat_rows_body(void *v, uint32_t r0, uint32_t r1) {
    struct row_job *j = v;
    uint32_t cols = j->cols, nb = j->nb, n = j->n, ldo = j->ldo;
    const float *ws = j->ws;
    const int8_t *wq = j->wq;
    const int8_t *xq = j->xq;
    const float *xs = j->xs;
    const __m256i *xa = j->xa;
    float *out = j->out;
    for (uint32_t r = r0; r < r1; r++) {
        const int8_t *w = wq + (uint64_t)r * cols;
        const float *s = ws + (uint64_t)r * nb;
        uint32_t t = 0;
        /* Prompt: four tokens per pass share each weight block load. Each
           token keeps the even/odd block accumulators of the one-token loop
           below, in the same order, so a batch gives bit-identical logits. */
        for (; t + 4 <= n; t += 4) {
            const int8_t *x = xq + (uint64_t)t * cols;
            const float *d = xs + (uint64_t)t * nb;
            const __m256i *ax = xa + (uint64_t)t * nb;
            __m256 e0 = _mm256_setzero_ps(), e1 = e0, e2 = e0, e3 = e0;
            __m256 o0 = e0, o1 = e0, o2 = e0, o3 = e0;
#define TOK(k, b, acc)                                                                         \
    {                                                                                          \
        __m256i xv = _mm256_loadu_si256((const __m256i *)(x + (uint64_t)(k) * cols + (b) * 32)); \
        __m256i pr = _mm256_maddubs_epi16(ax[(k) * nb + (b)], _mm256_sign_epi8(wv, xv));          \
        __m256 f = _mm256_cvtepi32_ps(_mm256_madd_epi16(pr, _mm256_set1_epi16(1)));            \
        acc = _mm256_fmadd_ps(_mm256_set1_ps(s[b] * d[(k) * nb + (b)]), f, acc);                 \
    }
            uint32_t b = 0;
            for (; b + 2 <= nb; b += 2) {
                __m256i wv = _mm256_loadu_si256((const __m256i *)(w + b * 32));
                TOK(0, b, e0)
                TOK(1, b, e1)
                TOK(2, b, e2)
                TOK(3, b, e3)
                wv = _mm256_loadu_si256((const __m256i *)(w + b * 32 + 32));
                TOK(0, b + 1, o0)
                TOK(1, b + 1, o1)
                TOK(2, b + 1, o2)
                TOK(3, b + 1, o3)
            }
            for (; b < nb; b++) {
                __m256i wv = _mm256_loadu_si256((const __m256i *)(w + b * 32));
                TOK(0, b, e0)
                TOK(1, b, e1)
                TOK(2, b, e2)
                TOK(3, b, e3)
            }
#undef TOK
            out[(uint64_t)t * ldo + r] = hsum8(_mm256_add_ps(e0, o0));
            out[(uint64_t)(t + 1) * ldo + r] = hsum8(_mm256_add_ps(e1, o1));
            out[(uint64_t)(t + 2) * ldo + r] = hsum8(_mm256_add_ps(e2, o2));
            out[(uint64_t)(t + 3) * ldo + r] = hsum8(_mm256_add_ps(e3, o3));
        }
        for (; t < n; t++) {
            const int8_t *x = xq + (uint64_t)t * cols;
            const float *d = xs + (uint64_t)t * nb;
            const __m256i *ax = xa + (uint64_t)t * nb;
            __m256 a0 = _mm256_setzero_ps(), a1 = a0;
            uint32_t b = 0;
            for (; b + 2 <= nb; b += 2) {
                __m256i x0 = _mm256_loadu_si256((const __m256i *)(x + b * 32));
                __m256i x1 = _mm256_loadu_si256((const __m256i *)(x + b * 32 + 32));
                a0 = _mm256_fmadd_ps(_mm256_set1_ps(s[b] * d[b]), dot_block(w + b * 32, ax[b], x0), a0);
                a1 = _mm256_fmadd_ps(_mm256_set1_ps(s[b + 1] * d[b + 1]),
                                     dot_block(w + b * 32 + 32, ax[b + 1], x1), a1);
            }
            for (; b < nb; b++) {
                __m256i x0 = _mm256_loadu_si256((const __m256i *)(x + b * 32));
                a0 = _mm256_fmadd_ps(_mm256_set1_ps(s[b] * d[b]), dot_block(w + b * 32, ax[b], x0), a0);
            }
            out[(uint64_t)t * ldo + r] = hsum8(_mm256_add_ps(a0, a1));
        }
    }
}

static void mat_q4(float *out, uint32_t ldo, const struct llm *m, uint64_t off, uint32_t rows,
                   uint32_t cols, const int8_t *xq, const float *xs, uint32_t n, __m256i *xa);
struct q4ref;
static const struct q4ref *q4_get(const struct llm *m, uint64_t off);

static void matmat(float *out, uint32_t ldo, const struct llm *m, uint64_t off, uint32_t rows,
                   uint32_t cols, const int8_t *xq, const float *xs, uint32_t n, __m256i *xa) {
    if (m->quant_bits == 4 && q4_get(m, off)) {
        mat_q4(out, ldo, m, off, rows, cols, xq, xs, n, xa);
        return;
    }
    uint32_t nb = cols / 32;
    const float *ws = (const float *)(m->base + off);
    const int8_t *wq = (const int8_t *)(m->base + off + ALIGN64((uint64_t)rows * nb * 4));
    for (uint32_t i = 0; i < n * nb; i++) {
        __m256i xv = _mm256_loadu_si256((const __m256i *)(xq + (uint64_t)i * 32));
        xa[i] = _mm256_sign_epi8(xv, xv);
    }
    struct row_job job = {out, 0, ldo, cols, nb, n, ws, 0, wq, 0, xq, xs, xa};
    if (par_cpus > 1) {
        llm_parallel(rows, mat_rows, &job);
    } else {
        mat_rows_body(&job, 0, rows);
    }
}

/* Out of line so the parallel call has one copy. The one-CPU path inlines
   the body at the call site, which is the loop that was there before. */
static void mat_rows(void *v, uint32_t r0, uint32_t r1) {
    mat_rows_body(v, r0, r1);
}

/* Two matrices, one activation, n == 1. Gate and up share x, so each block's
   activation is loaded once and the two dots stay independent. Each matrix
   keeps the even/odd accumulators of the one-token loop, in that order. */
__attribute__((always_inline)) static inline void mat_rows2_body(void *v, uint32_t r0, uint32_t r1) {
    struct row_job *j = v;
    uint32_t cols = j->cols, nb = j->nb;
    const int8_t *xq = j->xq;
    const float *xs = j->xs;
    const __m256i *xa = j->xa;
    for (uint32_t r = r0; r < r1; r++) {
        const int8_t *wa = j->wq + (uint64_t)r * cols;
        const int8_t *wb = j->wq_b + (uint64_t)r * cols;
        const float *sa = j->ws + (uint64_t)r * nb;
        const float *sb = j->ws_b + (uint64_t)r * nb;
        __m256 ae = _mm256_setzero_ps(), ao = ae, be = ae, bo = ae;
        uint32_t b = 0;
        for (; b + 2 <= nb; b += 2) {
            __m256i x0 = _mm256_loadu_si256((const __m256i *)(xq + b * 32));
            __m256i x1 = _mm256_loadu_si256((const __m256i *)(xq + b * 32 + 32));
            float d0 = xs[b], d1 = xs[b + 1];
            ae = _mm256_fmadd_ps(_mm256_set1_ps(sa[b] * d0), dot_block(wa + b * 32, xa[b], x0), ae);
            be = _mm256_fmadd_ps(_mm256_set1_ps(sb[b] * d0), dot_block(wb + b * 32, xa[b], x0), be);
            ao = _mm256_fmadd_ps(_mm256_set1_ps(sa[b + 1] * d1), dot_block(wa + b * 32 + 32, xa[b + 1], x1), ao);
            bo = _mm256_fmadd_ps(_mm256_set1_ps(sb[b + 1] * d1), dot_block(wb + b * 32 + 32, xa[b + 1], x1), bo);
        }
        for (; b < nb; b++) {
            __m256i x0 = _mm256_loadu_si256((const __m256i *)(xq + b * 32));
            float d0 = xs[b];
            ae = _mm256_fmadd_ps(_mm256_set1_ps(sa[b] * d0), dot_block(wa + b * 32, xa[b], x0), ae);
            be = _mm256_fmadd_ps(_mm256_set1_ps(sb[b] * d0), dot_block(wb + b * 32, xa[b], x0), be);
        }
        j->out[r] = hsum8(_mm256_add_ps(ae, ao));
        j->out_b[r] = hsum8(_mm256_add_ps(be, bo));
    }
}

static void matmat2(float *out_a, float *out_b, const struct llm *m, uint64_t off_a, uint64_t off_b,
                    uint32_t rows, uint32_t cols, const int8_t *xq, const float *xs, __m256i *xa) {
    if (m->quant_bits == 4) {
        matmat(out_a, rows, m, off_a, rows, cols, xq, xs, 1, xa);
        matmat(out_b, rows, m, off_b, rows, cols, xq, xs, 1, xa);
        return;
    }
    uint32_t nb = cols / 32;
    const float *as = (const float *)(m->base + off_a);
    const float *bs = (const float *)(m->base + off_b);
    const int8_t *aq = (const int8_t *)(m->base + off_a + ALIGN64((uint64_t)rows * nb * 4));
    const int8_t *bq = (const int8_t *)(m->base + off_b + ALIGN64((uint64_t)rows * nb * 4));
    for (uint32_t i = 0; i < nb; i++) {
        __m256i xv = _mm256_loadu_si256((const __m256i *)(xq + (uint64_t)i * 32));
        xa[i] = _mm256_sign_epi8(xv, xv);
    }
    struct row_job job = {out_a, out_b, 0, cols, nb, 1, as, bs, aq, bq, xq, xs, xa};
    if (par_cpus > 1) {
        llm_parallel(rows, mat_rows2, &job);
    } else {
        mat_rows2_body(&job, 0, rows);
    }
}

static void mat_rows2(void *v, uint32_t r0, uint32_t r1) {
    mat_rows2_body(v, r0, r1);
}

/* One embedding row, dequantized. */
static void embed_row_q4(const struct llm *m, float *out, uint32_t token);

static void embed_row(const struct llm *m, float *out, uint32_t token) {
    if (m->quant_bits == 4 && q4_get(m, m->h->embed)) {
        embed_row_q4(m, out, token);
        return;
    }
    const struct llm_header *h = m->h;
    if (token >= h->vocab) {
        memset(out, 0, (uint64_t)h->dim * sizeof(float));
        return;
    }
    uint32_t nb = h->dim / 32;
    const float *ws = (const float *)(m->base + h->embed);
    const int8_t *wq = (const int8_t *)(m->base + h->embed + ALIGN64((uint64_t)h->vocab * nb * 4));
    for (uint32_t b = 0; b < nb; b++) {
        float s = ws[(uint64_t)token * nb + b];
        const int8_t *q = wq + (uint64_t)token * h->dim + b * 32;
        for (int i = 0; i < 32; i++) {
            out[b * 32 + i] = s * (float)q[i];
        }
    }
}

/* ------------------------------------------------------------ open */

static void *grab(struct llm *m, uint64_t bytes) {
    void *p = m->a.alloc(bytes);
    if (p && m->nallocs < LLM_MAX_ALLOCS) {
        m->allocs[m->nallocs].p = p;
        m->allocs[m->nallocs].bytes = bytes;
        m->nallocs++;
    }
    return p;
}

void llm_close(struct llm *m) {
    if (!m) {
        return;
    }
    if (m->kchunk && m->h) {
        uint64_t n = (uint64_t)m->h->n_layers * m->kv_nchunks;
        uint64_t bytes = m->kv_chunk_bytes;
        for (uint64_t i = 0; i < n; i++) {
            if (m->kchunk[i]) {
                m->a.free(m->kchunk[i], bytes);
            }
            if (m->vchunk && m->vchunk[i]) {
                m->a.free(m->vchunk[i], bytes);
            }
        }
    }
    struct llm_alloc a = m->a;
    for (int i = m->nallocs - 1; i >= 0; i--) {
        a.free(m->allocs[i].p, m->allocs[i].bytes);
    }
    a.free(m, sizeof *m);
}

/* One 4-bit copy of a Q8 matrix: nibble = quant + 8, quant in -8..7, one
   scale per 32 weights. The tied embedding (also the output head) keeps an
   fp32 scale. Every other matrix stores that scale as fp16 and rounds the
   codes against the fp16 value, so the output projection stays the wider
   one. Built once at open, off the default path. */
struct q4ref {
    uint64_t off;
    uint32_t rows, cols, nb;
    const void *scales;
    const uint8_t *nib;
    int half;
    int asym;
    int group; /* 16 or 32 */
};

static int q4_from_f(float x) {
    int n = (int)(x >= 0.0f ? x + 0.5f : x - 0.5f);
    if (n < -8) {
        n = -8;
    }
    if (n > 7) {
        n = 7;
    }
    return n;
}

static void pack_q4(void *ds, uint8_t *dn, const float *s8, const int8_t *q8, uint32_t rows,
                    uint32_t cols, int half) {
    uint32_t nb = cols / 32;
    for (uint32_t r = 0; r < rows; r++) {
        for (uint32_t b = 0; b < nb; b++) {
            const int8_t *q = q8 + ((uint64_t)r * cols + (uint64_t)b * 32);
            float s = s8[(uint64_t)r * nb + b];
            float amax = 0.0f;
            for (int i = 0; i < 32; i++) {
                float v = (float)q[i] * s;
                if (v < 0.0f) {
                    v = -v;
                }
                if (v > amax) {
                    amax = v;
                }
            }
            float d = amax / 7.0f;
            if (half) {
                uint16_t dh = (uint16_t)_cvtss_sh(d, 0);
                d = _cvtsh_ss(dh);
                ((uint16_t *)ds)[(uint64_t)r * nb + b] = dh;
            } else {
                ((float *)ds)[(uint64_t)r * nb + b] = d;
            }
            float id = d > 0.0f ? 1.0f / d : 0.0f;
            uint8_t *nib = dn + (((uint64_t)r * cols + (uint64_t)b * 32) / 2);
            for (int i = 0; i < 32; i += 2) {
                int n0 = q4_from_f((float)q[i] * s * id);
                int n1 = q4_from_f((float)q[i + 1] * s * id);
                nib[i / 2] = (uint8_t)((n0 + 8) | ((n1 + 8) << 4));
            }
        }
    }
}

/* Symmetric scale per 16 weights. Nibble order matches pack_q4. */
static void pack_q4_g16(void *ds, uint8_t *dn, const float *s8, const int8_t *q8, uint32_t rows,
                        uint32_t cols, int half) {
    uint32_t nb32 = cols / 32;
    uint32_t ng = cols / 16;
    for (uint32_t r = 0; r < rows; r++) {
        for (uint32_t g = 0; g < ng; g++) {
            const int8_t *q = q8 + ((uint64_t)r * cols + (uint64_t)g * 16);
            float s = s8[(uint64_t)r * nb32 + g / 2];
            float amax = 0.0f;
            for (int i = 0; i < 16; i++) {
                float v = (float)q[i] * s;
                if (v < 0.0f) {
                    v = -v;
                }
                if (v > amax) {
                    amax = v;
                }
            }
            float d = amax / 7.0f;
            if (half) {
                uint16_t dh = (uint16_t)_cvtss_sh(d, 0);
                d = _cvtsh_ss(dh);
                ((uint16_t *)ds)[(uint64_t)r * ng + g] = dh;
            } else {
                ((float *)ds)[(uint64_t)r * ng + g] = d;
            }
            float id = d > 0.0f ? 1.0f / d : 0.0f;
            uint8_t *nib = dn + ((uint64_t)r * cols + (uint64_t)g * 16) / 2;
            for (int i = 0; i < 16; i += 2) {
                int n0 = q4_from_f((float)q[i] * s * id);
                int n1 = q4_from_f((float)q[i + 1] * s * id);
                nib[i / 2] = (uint8_t)((n0 + 8) | ((n1 + 8) << 4));
            }
        }
    }
}

/* Codes 0..15. value = min + code * scale. Both scale and min are rounded to
   fp16 before the codes are chosen. */
static int q4_code_u(float x) {
    int n = (int)(x >= 0.0f ? x + 0.5f : x - 0.5f);
    if (n < 0) {
        n = 0;
    }
    if (n > 15) {
        n = 15;
    }
    return n;
}

static void pack_q4_asym(uint16_t *dm, uint8_t *dn, const float *s8, const int8_t *q8, uint32_t rows,
                         uint32_t cols) {
    uint32_t nb = cols / 32;
    for (uint32_t r = 0; r < rows; r++) {
        for (uint32_t b = 0; b < nb; b++) {
            const int8_t *q = q8 + ((uint64_t)r * cols + (uint64_t)b * 32);
            float s = s8[(uint64_t)r * nb + b];
            float minv = 0.0f, maxv = 0.0f;
            for (int i = 0; i < 32; i++) {
                float v = (float)q[i] * s;
                if (i == 0 || v < minv) {
                    minv = v;
                }
                if (i == 0 || v > maxv) {
                    maxv = v;
                }
            }
            float d = (maxv - minv) / 15.0f;
            float mn = minv;
            uint16_t dh = (uint16_t)_cvtss_sh(d, 0);
            uint16_t mh = (uint16_t)_cvtss_sh(mn, 0);
            d = _cvtsh_ss(dh);
            mn = _cvtsh_ss(mh);
            dm[((uint64_t)r * nb + b) * 2] = dh;
            dm[((uint64_t)r * nb + b) * 2 + 1] = mh;
            float id = d > 0.0f ? 1.0f / d : 0.0f;
            uint8_t *nib = dn + (((uint64_t)r * cols + (uint64_t)b * 32) / 2);
            for (int i = 0; i < 32; i += 2) {
                float v0 = (float)q[i] * s;
                float v1 = (float)q[i + 1] * s;
                int n0 = q4_code_u((v0 - mn) * id);
                int n1 = q4_code_u((v1 - mn) * id);
                nib[i / 2] = (uint8_t)(n0 | (n1 << 4));
            }
        }
    }
}

static const struct q4ref *q4_get(const struct llm *m, uint64_t off) {
    struct q4ref *t = m->q4;
    if (!t) {
        return 0;
    }
    for (int i = 0; i < m->nq4; i++) {
        if (t[i].off == off) {
            return &t[i];
        }
    }
    return 0;
}

static int build_q4(struct llm *m) {
    const struct llm_header *h = m->h;
    q4_gate_active = q4_gate_req && h->n_layers == 28 && h->dim == 1024 && h->vocab == 151936;
    enum { MAXM = 256 };
    if ((uint64_t)h->n_layers * 7u + 1u > MAXM) {
        return -1;
    }
    struct {
        uint64_t off;
        uint32_t rows, cols;
    } spec[MAXM];
    int ns = 0;
    spec[ns].off = h->embed;
    spec[ns].rows = h->vocab;
    spec[ns].cols = h->dim;
    ns++;
    uint32_t q_dim = h->n_heads * h->head_dim;
    uint32_t kv_dim = h->n_kv_heads * h->head_dim;
    for (uint32_t l = 0; l < h->n_layers; l++) {
        const struct llm_layer *L = &m->L[l];
        uint64_t offs[7] = {L->wq, L->wk, L->wv, L->wo, L->w_gate, L->w_up, L->w_down};
        uint32_t rows[7] = {q_dim, kv_dim, kv_dim, h->dim, h->hidden_dim, h->hidden_dim, h->dim};
        uint32_t cols[7] = {h->dim, h->dim, h->dim, q_dim, h->dim, h->dim, h->hidden_dim};
        for (int k = 0; k < 7; k++) {
            spec[ns].off = offs[k];
            spec[ns].rows = rows[k];
            spec[ns].cols = cols[k];
            ns++;
        }
    }
    int nkeep = 0;
    for (int i = 0; i < ns; i++) {
        nkeep += q4_wanted(i);
    }
    if (nkeep == 0) {
        m->q4 = 0;
        m->nq4 = 0;
        return 0;
    }
    int g16 = q4_group == 16 && !q4_asym;
    uint64_t bytes = ALIGN64((uint64_t)nkeep * sizeof(struct q4ref));
    for (int i = 0; i < ns; i++) {
        if (!q4_wanted(i)) {
            continue;
        }
        uint32_t ng = g16 ? spec[i].cols / 16 : spec[i].cols / 32;
        int half = !q4_asym && spec[i].off != h->embed;
        int scale_b = q4_asym ? 4 : (half ? 2 : 4);
        bytes += ALIGN64((uint64_t)spec[i].rows * ng * (uint32_t)scale_b);
        bytes += ALIGN64((uint64_t)spec[i].rows * (spec[i].cols / 2));
    }
    uint8_t *arena = grab(m, bytes);
    if (!arena) {
        return -1;
    }
    struct q4ref *tab = (struct q4ref *)arena;
    uint64_t at = ALIGN64((uint64_t)nkeep * sizeof(struct q4ref));
    int kept = 0;
    for (int i = 0; i < ns; i++) {
        if (!q4_wanted(i)) {
            continue;
        }
        uint32_t nb32 = spec[i].cols / 32;
        uint32_t ng = g16 ? spec[i].cols / 16 : nb32;
        int half = !q4_asym && spec[i].off != h->embed;
        int scale_b = q4_asym ? 4 : (half ? 2 : 4);
        void *scales = arena + at;
        at += ALIGN64((uint64_t)spec[i].rows * ng * (uint32_t)scale_b);
        uint8_t *nib = arena + at;
        at += ALIGN64((uint64_t)spec[i].rows * (spec[i].cols / 2));
        uint64_t q8_off = spec[i].off;
        const float *s8 = (const float *)(m->base + q8_off);
        const int8_t *q8 =
            (const int8_t *)(m->base + q8_off + ALIGN64((uint64_t)spec[i].rows * nb32 * 4));
        if (q4_asym) {
            pack_q4_asym(scales, nib, s8, q8, spec[i].rows, spec[i].cols);
        } else if (g16) {
            pack_q4_g16(scales, nib, s8, q8, spec[i].rows, spec[i].cols, half);
        } else {
            pack_q4(scales, nib, s8, q8, spec[i].rows, spec[i].cols, half);
        }
        tab[kept].off = spec[i].off;
        tab[kept].rows = spec[i].rows;
        tab[kept].cols = spec[i].cols;
        tab[kept].nb = ng;
        tab[kept].scales = scales;
        tab[kept].nib = nib;
        tab[kept].half = half;
        tab[kept].asym = q4_asym;
        tab[kept].group = g16 ? 16 : 32;
        kept++;
    }
    m->q4 = tab;
    m->nq4 = kept;
    return 0;
}

static inline __m256i q4_load(const uint8_t *nib) {
    __m128i n = _mm_loadu_si128((const __m128i *)nib);
    const __m128i mask = _mm_set1_epi8(0x0f);
    const __m128i bias = _mm_set1_epi8(8);
    __m128i lo = _mm_sub_epi8(_mm_and_si128(n, mask), bias);
    __m128i hi = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(n, 4), mask), bias);
    return _mm256_set_m128i(_mm_unpackhi_epi8(lo, hi), _mm_unpacklo_epi8(lo, hi));
}

static inline __m256 q4_dotreg(__m256i qv, __m256i xa, __m256i xv) {
    __m256i prod = _mm256_maddubs_epi16(xa, _mm256_sign_epi8(qv, xv));
    return _mm256_cvtepi32_ps(_mm256_madd_epi16(prod, _mm256_set1_epi16(1)));
}

static void q4_rows(void *v, uint32_t r0, uint32_t r1) {
    struct row_job *j = v;
    uint32_t cols = j->cols, nb = j->nb, n = j->n, ldo = j->ldo;
    const float *sc = j->ws;
    const uint8_t *nib = (const uint8_t *)j->wq;
    const int8_t *xq = j->xq;
    const float *xs = j->xs;
    const __m256i *xa = j->xa;
    float *out = j->out;
    for (uint32_t r = r0; r < r1; r++) {
        const uint8_t *nr = nib + ((uint64_t)r * cols) / 2;
        const float *s = sc + (uint64_t)r * nb;
        if (n == 1) {
            __m256 e = _mm256_setzero_ps(), o = e;
            uint32_t b = 0;
            for (; b + 2 <= nb; b += 2) {
                __m256i x0 = _mm256_loadu_si256((const __m256i *)(xq + b * 32));
                __m256i x1 = _mm256_loadu_si256((const __m256i *)(xq + b * 32 + 32));
                __m256i q0 = q4_load(nr + (uint64_t)b * 16);
                __m256i q1 = q4_load(nr + (uint64_t)b * 16 + 16);
                e = _mm256_fmadd_ps(_mm256_set1_ps(s[b] * xs[b]), q4_dotreg(q0, xa[b], x0), e);
                o = _mm256_fmadd_ps(_mm256_set1_ps(s[b + 1] * xs[b + 1]), q4_dotreg(q1, xa[b + 1], x1), o);
            }
            for (; b < nb; b++) {
                __m256i x0 = _mm256_loadu_si256((const __m256i *)(xq + b * 32));
                __m256i q0 = q4_load(nr + (uint64_t)b * 16);
                e = _mm256_fmadd_ps(_mm256_set1_ps(s[b] * xs[b]), q4_dotreg(q0, xa[b], x0), e);
            }
            out[r] = hsum8(_mm256_add_ps(e, o));
            continue;
        }
        /* Same even/odd accumulators as the one-token loop, so a batch stays
           close to one token at a time. The weight row is still read once. */
        __m256 e[32], o[32];
        for (uint32_t t = 0; t < n; t++) {
            e[t] = _mm256_setzero_ps();
            o[t] = e[t];
        }
        uint32_t b = 0;
        for (; b + 2 <= nb; b += 2) {
            __m256i q0 = q4_load(nr + (uint64_t)b * 16);
            __m256i q1 = q4_load(nr + (uint64_t)b * 16 + 16);
            for (uint32_t t = 0; t < n; t++) {
                const int8_t *x = xq + (uint64_t)t * cols + b * 32;
                __m256i x0 = _mm256_loadu_si256((const __m256i *)x);
                __m256i x1 = _mm256_loadu_si256((const __m256i *)(x + 32));
                float d0 = s[b] * xs[(uint64_t)t * nb + b];
                float d1 = s[b + 1] * xs[(uint64_t)t * nb + b + 1];
                e[t] = _mm256_fmadd_ps(_mm256_set1_ps(d0), q4_dotreg(q0, xa[(uint64_t)t * nb + b], x0), e[t]);
                o[t] = _mm256_fmadd_ps(_mm256_set1_ps(d1),
                                       q4_dotreg(q1, xa[(uint64_t)t * nb + b + 1], x1), o[t]);
            }
        }
        for (; b < nb; b++) {
            __m256i q0 = q4_load(nr + (uint64_t)b * 16);
            for (uint32_t t = 0; t < n; t++) {
                const int8_t *x = xq + (uint64_t)t * cols + b * 32;
                __m256i x0 = _mm256_loadu_si256((const __m256i *)x);
                float d0 = s[b] * xs[(uint64_t)t * nb + b];
                e[t] = _mm256_fmadd_ps(_mm256_set1_ps(d0), q4_dotreg(q0, xa[(uint64_t)t * nb + b], x0), e[t]);
            }
        }
        for (uint32_t t = 0; t < n; t++) {
            out[(uint64_t)t * ldo + r] = hsum8(_mm256_add_ps(e[t], o[t]));
        }
    }
}

/* Same arithmetic as q4_rows. Scales are fp16 and are widened once per row,
   so the nibble walk does not also stream them. */
static void q4_rows_h(void *v, uint32_t r0, uint32_t r1) {
    struct row_job *j = v;
    uint32_t cols = j->cols, nb = j->nb, n = j->n, ldo = j->ldo;
    const uint16_t *sc = (const uint16_t *)j->ws;
    const uint8_t *nib = (const uint8_t *)j->wq;
    const int8_t *xq = j->xq;
    const float *xs = j->xs;
    const __m256i *xa = j->xa;
    float *out = j->out;
    for (uint32_t r = r0; r < r1; r++) {
        const uint8_t *nr = nib + ((uint64_t)r * cols) / 2;
        const uint16_t *hs = sc + (uint64_t)r * nb;
        float sd[MAX_BLOCKS];
        uint32_t sb = 0;
        for (; sb + 8 <= nb; sb += 8) {
            _mm256_storeu_ps(sd + sb, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(hs + sb))));
        }
        for (; sb < nb; sb++) {
            sd[sb] = _cvtsh_ss(hs[sb]);
        }
        const float *s = sd;
        if (n == 1) {
            __m256 e = _mm256_setzero_ps(), o = e;
            uint32_t b = 0;
            for (; b + 2 <= nb; b += 2) {
                __m256i x0 = _mm256_loadu_si256((const __m256i *)(xq + b * 32));
                __m256i x1 = _mm256_loadu_si256((const __m256i *)(xq + b * 32 + 32));
                __m256i q0 = q4_load(nr + (uint64_t)b * 16);
                __m256i q1 = q4_load(nr + (uint64_t)b * 16 + 16);
                e = _mm256_fmadd_ps(_mm256_set1_ps(s[b] * xs[b]), q4_dotreg(q0, xa[b], x0), e);
                o = _mm256_fmadd_ps(_mm256_set1_ps(s[b + 1] * xs[b + 1]), q4_dotreg(q1, xa[b + 1], x1), o);
            }
            for (; b < nb; b++) {
                __m256i x0 = _mm256_loadu_si256((const __m256i *)(xq + b * 32));
                __m256i q0 = q4_load(nr + (uint64_t)b * 16);
                e = _mm256_fmadd_ps(_mm256_set1_ps(s[b] * xs[b]), q4_dotreg(q0, xa[b], x0), e);
            }
            out[r] = hsum8(_mm256_add_ps(e, o));
            continue;
        }
        __m256 e[32], o[32];
        for (uint32_t t = 0; t < n; t++) {
            e[t] = _mm256_setzero_ps();
            o[t] = e[t];
        }
        uint32_t b = 0;
        for (; b + 2 <= nb; b += 2) {
            __m256i q0 = q4_load(nr + (uint64_t)b * 16);
            __m256i q1 = q4_load(nr + (uint64_t)b * 16 + 16);
            for (uint32_t t = 0; t < n; t++) {
                const int8_t *x = xq + (uint64_t)t * cols + b * 32;
                __m256i x0 = _mm256_loadu_si256((const __m256i *)x);
                __m256i x1 = _mm256_loadu_si256((const __m256i *)(x + 32));
                float d0 = s[b] * xs[(uint64_t)t * nb + b];
                float d1 = s[b + 1] * xs[(uint64_t)t * nb + b + 1];
                e[t] = _mm256_fmadd_ps(_mm256_set1_ps(d0), q4_dotreg(q0, xa[(uint64_t)t * nb + b], x0), e[t]);
                o[t] = _mm256_fmadd_ps(_mm256_set1_ps(d1),
                                       q4_dotreg(q1, xa[(uint64_t)t * nb + b + 1], x1), o[t]);
            }
        }
        for (; b < nb; b++) {
            __m256i q0 = q4_load(nr + (uint64_t)b * 16);
            for (uint32_t t = 0; t < n; t++) {
                const int8_t *x = xq + (uint64_t)t * cols + b * 32;
                __m256i x0 = _mm256_loadu_si256((const __m256i *)x);
                float d0 = s[b] * xs[(uint64_t)t * nb + b];
                e[t] = _mm256_fmadd_ps(_mm256_set1_ps(d0), q4_dotreg(q0, xa[(uint64_t)t * nb + b], x0), e[t]);
            }
        }
        for (uint32_t t = 0; t < n; t++) {
            out[(uint64_t)t * ldo + r] = hsum8(_mm256_add_ps(e[t], o[t]));
        }
    }
}

static inline __m128i q4_load16(const uint8_t *nib) {
    __m128i n = _mm_loadl_epi64((const __m128i *)nib);
    const __m128i mask = _mm_set1_epi8(0x0f);
    const __m128i bias = _mm_set1_epi8(8);
    __m128i lo = _mm_sub_epi8(_mm_and_si128(n, mask), bias);
    __m128i hi = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(n, 4), mask), bias);
    return _mm_unpacklo_epi8(lo, hi);
}

static inline __m128 q4_dot16(__m128i qv, __m128i xa, __m128i xv) {
    __m128i prod = _mm_maddubs_epi16(xa, _mm_sign_epi8(qv, xv));
    return _mm_cvtepi32_ps(_mm_madd_epi16(prod, _mm_set1_epi16(1)));
}

static float hsum4(__m128 v) {
    v = _mm_add_ps(v, _mm_movehl_ps(v, v));
    v = _mm_add_ss(v, _mm_shuffle_ps(v, v, 1));
    return _mm_cvtss_f32(v);
}

/* One scale per 16 weights. Two groups share an activation block of 32, so
   the even group and the odd group accumulate apart, the same way the
   32-wide loop keeps a batch next to one token. */
static void q4_rows_g16(void *v, uint32_t r0, uint32_t r1) {
    struct row_job *j = v;
    uint32_t cols = j->cols, ng = j->nb, n = j->n, ldo = j->ldo;
    uint32_t ab = ng / 2;
    const uint8_t *nib = (const uint8_t *)j->wq;
    const int8_t *xq = j->xq;
    const float *xs = j->xs;
    const __m256i *xa = j->xa;
    float *out = j->out;
    for (uint32_t r = r0; r < r1; r++) {
        const uint8_t *nr = nib + ((uint64_t)r * cols) / 2;
        float sd[MAX_BLOCKS];
        if (j->ws_b) {
            const uint16_t *hs = (const uint16_t *)j->ws + (uint64_t)r * ng;
            uint32_t g = 0;
            for (; g + 8 <= ng; g += 8) {
                _mm256_storeu_ps(sd + g, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(hs + g))));
            }
            for (; g < ng; g++) {
                sd[g] = _cvtsh_ss(hs[g]);
            }
        } else {
            const float *sc = j->ws + (uint64_t)r * ng;
            for (uint32_t g = 0; g < ng; g++) {
                sd[g] = sc[g];
            }
        }
        if (n == 1) {
            __m128 e = _mm_setzero_ps(), o = e;
            for (uint32_t b = 0; b < ab; b++) {
                __m256i xv = _mm256_loadu_si256((const __m256i *)(xq + b * 32));
                __m256i xabs = xa[b];
                float d0 = sd[b * 2] * xs[b];
                float d1 = sd[b * 2 + 1] * xs[b];
                e = _mm_fmadd_ps(_mm_set1_ps(d0),
                                 q4_dot16(q4_load16(nr + (uint64_t)b * 16), _mm256_castsi256_si128(xabs),
                                          _mm256_castsi256_si128(xv)),
                                 e);
                o = _mm_fmadd_ps(_mm_set1_ps(d1),
                                 q4_dot16(q4_load16(nr + (uint64_t)b * 16 + 8),
                                          _mm256_extracti128_si256(xabs, 1), _mm256_extracti128_si256(xv, 1)),
                                 o);
            }
            out[r] = hsum4(e) + hsum4(o);
            continue;
        }
        __m128 e[32], o[32];
        for (uint32_t t = 0; t < n; t++) {
            e[t] = _mm_setzero_ps();
            o[t] = e[t];
        }
        for (uint32_t b = 0; b < ab; b++) {
            __m128i q0 = q4_load16(nr + (uint64_t)b * 16);
            __m128i q1 = q4_load16(nr + (uint64_t)b * 16 + 8);
            for (uint32_t t = 0; t < n; t++) {
                const int8_t *x = xq + (uint64_t)t * cols + b * 32;
                __m256i xv = _mm256_loadu_si256((const __m256i *)x);
                __m256i xabs = xa[(uint64_t)t * ab + b];
                float xs0 = xs[(uint64_t)t * ab + b];
                e[t] = _mm_fmadd_ps(_mm_set1_ps(sd[b * 2] * xs0),
                                    q4_dot16(q0, _mm256_castsi256_si128(xabs), _mm256_castsi256_si128(xv)), e[t]);
                o[t] = _mm_fmadd_ps(
                    _mm_set1_ps(sd[b * 2 + 1] * xs0),
                    q4_dot16(q1, _mm256_extracti128_si256(xabs, 1), _mm256_extracti128_si256(xv, 1)), o[t]);
            }
        }
        for (uint32_t t = 0; t < n; t++) {
            out[(uint64_t)t * ldo + r] = hsum4(e[t]) + hsum4(o[t]);
        }
    }
}

static inline __m256i q4_load_u(const uint8_t *nib) {
    __m128i n = _mm_loadu_si128((const __m128i *)nib);
    const __m128i mask = _mm_set1_epi8(0x0f);
    __m128i lo = _mm_and_si128(n, mask);
    __m128i hi = _mm_and_si128(_mm_srli_epi16(n, 4), mask);
    return _mm256_set_m128i(_mm_unpackhi_epi8(lo, hi), _mm_unpacklo_epi8(lo, hi));
}

static inline __m256 q4_dot_u(__m256i qv, const int8_t *x) {
    __m256i xv = _mm256_loadu_si256((const __m256i *)x);
    __m256i prod = _mm256_maddubs_epi16(qv, xv);
    return _mm256_cvtepi32_ps(_mm256_madd_epi16(prod, _mm256_set1_epi16(1)));
}

static int32_t isum32(const int8_t *x) {
    int32_t s = 0;
    for (int i = 0; i < 32; i++) {
        s += x[i];
    }
    return s;
}

/* One forward at a time. The row split only reads it. */
static int32_t q4_ysum[32 * MAX_BLOCKS];

/* value = min + code * scale. The unsigned dot is code*activation; the min
   term is min * sum(activation), subtracted as a scalar so the nibble walk
   stays one madd. */
static void q4_rows_a(void *v, uint32_t r0, uint32_t r1) {
    struct row_job *j = v;
    uint32_t cols = j->cols, nb = j->nb, n = j->n, ldo = j->ldo;
    const uint16_t *dm = (const uint16_t *)(const void *)j->ws;
    const uint8_t *nib = (const uint8_t *)j->wq;
    const int8_t *xq = j->xq;
    const float *xs = j->xs;
    const int32_t *ys = (const int32_t *)(const void *)j->ws_b;
    float *out = j->out;
    for (uint32_t r = r0; r < r1; r++) {
        const uint8_t *nr = nib + ((uint64_t)r * cols) / 2;
        const uint16_t *hs = dm + (uint64_t)r * nb * 2;
        float sd[MAX_BLOCKS], sm[MAX_BLOCKS];
        for (uint32_t b = 0; b < nb; b++) {
            sd[b] = _cvtsh_ss(hs[b * 2]);
            sm[b] = _cvtsh_ss(hs[b * 2 + 1]);
        }
        if (n == 1) {
            __m256 e = _mm256_setzero_ps(), o = e;
            float bias = 0.0f;
            uint32_t b = 0;
            for (; b + 2 <= nb; b += 2) {
                float d0 = sd[b] * xs[b];
                float d1 = sd[b + 1] * xs[b + 1];
                e = _mm256_fmadd_ps(_mm256_set1_ps(d0), q4_dot_u(q4_load_u(nr + (uint64_t)b * 16), xq + b * 32), e);
                o = _mm256_fmadd_ps(_mm256_set1_ps(d1),
                                    q4_dot_u(q4_load_u(nr + (uint64_t)b * 16 + 16), xq + b * 32 + 32), o);
                bias += sm[b] * xs[b] * (float)ys[b] + sm[b + 1] * xs[b + 1] * (float)ys[b + 1];
            }
            for (; b < nb; b++) {
                float d0 = sd[b] * xs[b];
                e = _mm256_fmadd_ps(_mm256_set1_ps(d0), q4_dot_u(q4_load_u(nr + (uint64_t)b * 16), xq + b * 32), e);
                bias += sm[b] * xs[b] * (float)ys[b];
            }
            out[r] = hsum8(_mm256_add_ps(e, o)) + bias;
            continue;
        }
        __m256 e[32], o[32];
        float bias[32];
        for (uint32_t t = 0; t < n; t++) {
            e[t] = _mm256_setzero_ps();
            o[t] = e[t];
            bias[t] = 0.0f;
        }
        uint32_t b = 0;
        for (; b + 2 <= nb; b += 2) {
            __m256i q0 = q4_load_u(nr + (uint64_t)b * 16);
            __m256i q1 = q4_load_u(nr + (uint64_t)b * 16 + 16);
            for (uint32_t t = 0; t < n; t++) {
                const int8_t *x = xq + (uint64_t)t * cols + b * 32;
                float xs0 = xs[(uint64_t)t * nb + b];
                float xs1 = xs[(uint64_t)t * nb + b + 1];
                e[t] = _mm256_fmadd_ps(_mm256_set1_ps(sd[b] * xs0), q4_dot_u(q0, x), e[t]);
                o[t] = _mm256_fmadd_ps(_mm256_set1_ps(sd[b + 1] * xs1), q4_dot_u(q1, x + 32), o[t]);
                bias[t] += sm[b] * xs0 * (float)ys[(uint64_t)t * nb + b] +
                           sm[b + 1] * xs1 * (float)ys[(uint64_t)t * nb + b + 1];
            }
        }
        for (; b < nb; b++) {
            __m256i q0 = q4_load_u(nr + (uint64_t)b * 16);
            for (uint32_t t = 0; t < n; t++) {
                const int8_t *x = xq + (uint64_t)t * cols + b * 32;
                float xs0 = xs[(uint64_t)t * nb + b];
                e[t] = _mm256_fmadd_ps(_mm256_set1_ps(sd[b] * xs0), q4_dot_u(q0, x), e[t]);
                bias[t] += sm[b] * xs0 * (float)ys[(uint64_t)t * nb + b];
            }
        }
        for (uint32_t t = 0; t < n; t++) {
            out[(uint64_t)t * ldo + r] = hsum8(_mm256_add_ps(e[t], o[t])) + bias[t];
        }
    }
}

/* Out of line on purpose. Inlining this into the Q8 product pulls that
   loop out of the forward pass and slows the default path. */
__attribute__((noinline)) static void mat_q4(float *out, uint32_t ldo, const struct llm *m, uint64_t off,
                   uint32_t rows, uint32_t cols, const int8_t *xq, const float *xs, uint32_t n,
                   __m256i *xa) {
    const struct q4ref *q = q4_get(m, off);
    if (!q || n > 32) {
        memset(out, 0, (uint64_t)n * rows * sizeof(float));
        return;
    }
    uint32_t nb = cols / 32;
    if (q->asym) {
        for (uint32_t t = 0; t < n; t++) {
            for (uint32_t b = 0; b < nb; b++) {
                q4_ysum[(uint64_t)t * nb + b] = isum32(xq + ((uint64_t)t * cols + b * 32));
            }
        }
        struct row_job job = {out, 0, ldo, cols, nb, n, q->scales, (const float *)(const void *)q4_ysum,
                              (const int8_t *)q->nib, 0, xq, xs, 0};
        if (par_cpus > 1) {
            llm_parallel(rows, q4_rows_a, &job);
        } else {
            q4_rows_a(&job, 0, rows);
        }
        return;
    }
    for (uint32_t i = 0; i < n * nb; i++) {
        __m256i xv = _mm256_loadu_si256((const __m256i *)(xq + (uint64_t)i * 32));
        xa[i] = _mm256_sign_epi8(xv, xv);
    }
    /* ws_b is only a half-scale flag on the 16-wide path. The 32-wide loops
       do not read it. */
    struct row_job job = {out, 0, ldo, cols, q->nb, n, q->scales,
                          q->group == 16 && q->half ? (const float *)(const void *)1 : 0,
                          (const int8_t *)q->nib, 0, xq, xs, xa};
    void (*fn)(void *, uint32_t, uint32_t) =
        q->group == 16 ? q4_rows_g16 : (q->half ? q4_rows_h : q4_rows);
    if (par_cpus > 1) {
        llm_parallel(rows, fn, &job);
    } else if (q->group == 16) {
        q4_rows_g16(&job, 0, rows);
    } else if (q->half) {
        q4_rows_h(&job, 0, rows);
    } else {
        q4_rows(&job, 0, rows);
    }
}

__attribute__((noinline)) static void embed_row_q4(const struct llm *m, float *out, uint32_t token) {
    const struct llm_header *h = m->h;
    const struct q4ref *q = q4_get(m, h->embed);
    if (!q || token >= h->vocab) {
        memset(out, 0, (uint64_t)h->dim * sizeof(float));
        return;
    }
    uint32_t nb = h->dim / 32;
    const uint8_t *nr = q->nib + ((uint64_t)token * h->dim) / 2;
    if (q->group == 16) {
        uint32_t ng = q->nb;
        const float *s = (const float *)q->scales + (uint64_t)token * ng;
        for (uint32_t g = 0; g < ng; g++) {
            uint8_t bytes[8];
            _mm_storel_epi64((__m128i *)bytes, _mm_loadl_epi64((const __m128i *)(nr + (uint64_t)g * 8)));
            float sc = s[g];
            for (int i = 0; i < 8; i++) {
                out[g * 16 + i * 2] = sc * (float)((int)(bytes[i] & 0x0f) - 8);
                out[g * 16 + i * 2 + 1] = sc * (float)((int)(bytes[i] >> 4) - 8);
            }
        }
        return;
    }
    if (q->asym) {
        const uint16_t *dm = (const uint16_t *)q->scales + (uint64_t)token * nb * 2;
        for (uint32_t b = 0; b < nb; b++) {
            uint8_t bytes[16];
            _mm_storeu_si128((__m128i *)bytes, _mm_loadu_si128((const __m128i *)(nr + (uint64_t)b * 16)));
            float d = _cvtsh_ss(dm[b * 2]);
            float mn = _cvtsh_ss(dm[b * 2 + 1]);
            for (int i = 0; i < 16; i++) {
                out[b * 32 + i * 2] = d * (float)(bytes[i] & 0x0f) + mn;
                out[b * 32 + i * 2 + 1] = d * (float)(bytes[i] >> 4) + mn;
            }
        }
        return;
    }
    const float *s = (const float *)q->scales + (uint64_t)token * nb;
    for (uint32_t b = 0; b < nb; b++) {
        uint8_t bytes[16];
        _mm_storeu_si128((__m128i *)bytes, _mm_loadu_si128((const __m128i *)(nr + (uint64_t)b * 16)));
        float sc = s[b];
        for (int i = 0; i < 16; i++) {
            out[b * 32 + i * 2] = sc * (float)((int)(bytes[i] & 0x0f) - 8);
            out[b * 32 + i * 2 + 1] = sc * (float)((int)(bytes[i] >> 4) - 8);
        }
    }
}

int llm_open(struct llm **out, const void *image, uint64_t size, uint32_t ctx_len,
             uint64_t budget, const struct llm_alloc *a, const char **why) {
    const struct llm_header *h = image;
    *out = 0;
    if (size < sizeof *h || h->magic != LLM_MAGIC) {
        *why = "not a packed model (bad magic); build it with tools/pack_model.py";
        return -1;
    }
    if (h->version != LLM_VERSION) {
        *why = "packed model version does not match this kernel";
        return -1;
    }
    if (h->total_size > size) {
        *why = "packed model is truncated";
        return -1;
    }
    if (h->n_kv_heads == 0 || h->n_heads == 0 || h->head_dim == 0 || h->dim == 0 ||
        h->hidden_dim == 0 || h->vocab == 0 || h->rope_len == 0) {
        *why = "model shape is not supported";
        return -1;
    }
    if (h->dim % 32 || h->hidden_dim % 32 || h->head_dim % 16 || h->n_heads % h->n_kv_heads ||
        (uint64_t)h->n_heads * h->head_dim % 32) {
        *why = "model shape is not supported";
        return -1;
    }
    uint64_t kv_dim = (uint64_t)h->n_kv_heads * h->head_dim;
    uint64_t per_pos = (uint64_t)h->n_layers * kv_dim * 2 * sizeof(uint16_t);
    if (kv_dim > h->hidden_dim) {
        *why = "model shape is not supported"; /* K, V scratch lives in hb, hb2 */
        return -1;
    }
    if (ctx_len == 0) {
        ctx_len = h->rope_len;
        while (ctx_len > 64 && per_pos * ctx_len > budget) {
            ctx_len /= 2;
        }
    }
    if (ctx_len > h->rope_len) {
        ctx_len = h->rope_len;
    }
    if (ctx_len > LLM_KV_MAX_CHUNKS * LLM_KV_CHUNK) {
        ctx_len = LLM_KV_MAX_CHUNKS * LLM_KV_CHUNK;
    }
    struct llm *m = a->alloc(sizeof *m);
    if (!m) {
        *why = "out of memory";
        return -1;
    }
    memset(m, 0, sizeof *m);
    m->a = *a;
    m->base = image;
    m->h = h;
    m->L = (const struct llm_layer *)(m->base + h->layers);
    m->ctx = ctx_len;
    uint32_t q_dim = h->n_heads * h->head_dim;
    uint32_t big = h->hidden_dim > q_dim ? h->hidden_dim : q_dim;
    if (h->dim > big) {
        big = h->dim;
    }
    if (big / 32 > MAX_BLOCKS) {
        a->free(m, sizeof *m);
        *why = "model rows are too long for this engine";
        return -1;
    }
    /* Activations for a batch of LLM_BATCH prompt tokens. */
    uint64_t B = LLM_BATCH;
    m->x = grab(m, B * h->dim * 4);
    m->xb = grab(m, B * big * 4);
    m->xb2 = grab(m, B * h->dim * 4);
    m->q = grab(m, B * q_dim * 4);
    m->hb = grab(m, B * h->hidden_dim * 4);
    m->hb2 = grab(m, B * h->hidden_dim * 4);
    m->att = grab(m, (uint64_t)ctx_len * 4);
    m->logits = grab(m, (uint64_t)h->vocab * 4);
    m->xq = grab(m, B * big);
    m->xs = grab(m, B * big / 32 * 4);
    m->xa = grab(m, B * big / 32 * 32);
    /* The cache is not allocated here. A chunk of LLM_KV_CHUNK positions is
       taken the first time a token lands in it, so a 4096 context costs the
       positions actually written. */
    m->kv_nchunks = (ctx_len + LLM_KV_CHUNK - 1) / LLM_KV_CHUNK;
    m->kv_chunk_bytes = (uint64_t)LLM_KV_CHUNK * kv_dim * sizeof(uint16_t);
    uint64_t nptr = (uint64_t)h->n_layers * m->kv_nchunks * sizeof(uint16_t *);
    m->kchunk = grab(m, nptr);
    m->vchunk = grab(m, nptr);
    if (!m->x || !m->xb || !m->xb2 || !m->q || !m->hb || !m->hb2 || !m->att || !m->logits ||
        !m->xq || !m->xs || !m->xa || !m->kchunk || !m->vchunk) {
        llm_close(m);
        *why = "out of memory for the KV cache and activations";
        return -1;
    }
    if (want_quant == 4 && build_q4(m) != 0) {
        llm_close(m);
        *why = "out of memory for the 4-bit weights";
        return -1;
    }
    m->quant_bits = want_quant == 4 ? 4 : 8;
    *out = m;
    return 0;
}

const struct llm_header *llm_info(const struct llm *m) {
    return m->h;
}

uint32_t llm_ctx_len(const struct llm *m) {
    return m->ctx;
}

/* ------------------------------------------------------------ forward */

static void rope(float *v, const float *cs, const float *sn, uint32_t half) {
    for (uint32_t i = 0; i < half; i++) {
        float a = v[i], b = v[i + half];
        v[i] = a * cs[i] - b * sn[i];
        v[i + half] = a * sn[i] + b * cs[i];
    }
}

static int kv_ensure(struct llm *m, uint32_t layer, uint32_t pos) {
    uint32_t ci = pos / LLM_KV_CHUNK;
    uint64_t idx = (uint64_t)layer * m->kv_nchunks + ci;
    if (m->kchunk[idx]) {
        return 0;
    }
    uint64_t bytes = m->kv_chunk_bytes;
    void *k = m->a.alloc(bytes);
    void *v = m->a.alloc(bytes);
    if (!k || !v) {
        if (k) {
            m->a.free(k, bytes);
        }
        if (v) {
            m->a.free(v, bytes);
        }
        return -1;
    }
    m->kchunk[idx] = k;
    m->vchunk[idx] = v;
    m->kv_resident += bytes * 2;
    return 0;
}

/* Store n tokens of K and V starting at pos. A step can cross one chunk. */
static int kv_write(struct llm *m, uint32_t layer, uint32_t pos, uint32_t n, const float *kc,
                    const float *vc, uint64_t kv_dim) {
    uint32_t done = 0;
    while (done < n) {
        uint32_t p = pos + done;
        uint32_t slot = p % LLM_KV_CHUNK;
        uint32_t npos = LLM_KV_CHUNK - slot;
        if (npos > n - done) {
            npos = n - done;
        }
        if (kv_ensure(m, layer, p) != 0) {
            return -1;
        }
        uint64_t idx = (uint64_t)layer * m->kv_nchunks + p / LLM_KV_CHUNK;
        to_f16(m->kchunk[idx] + (uint64_t)slot * kv_dim, kc + (uint64_t)done * kv_dim,
               (uint64_t)npos * kv_dim);
        to_f16(m->vchunk[idx] + (uint64_t)slot * kv_dim, vc + (uint64_t)done * kv_dim,
               (uint64_t)npos * kv_dim);
        done += npos;
    }
    return 0;
}

static const uint16_t *kv_at(uint16_t *const *tab, const struct llm *m, uint32_t layer, uint32_t pos,
                             uint64_t kv_dim, uint32_t kvh, uint32_t hd) {
    uint16_t *base = tab[(uint64_t)layer * m->kv_nchunks + pos / LLM_KV_CHUNK];
    return base + (uint64_t)(pos % LLM_KV_CHUNK) * kv_dim + (uint64_t)kvh * hd;
}

/* Run n <= LLM_BATCH tokens at positions pos..pos+n-1 through the model,
   writing their K and V into the cache; logits for the last one. Decode is
   n = 1; a prompt goes through in batches, so each weight row is read once
   per batch instead of once per token. The arithmetic per token is the same
   either way, so batching does not change a single logit. */
static void forward_batch(struct llm *m, const uint32_t *ids, uint32_t n, uint32_t pos,
                          uint32_t *argmax_out) {
    if (n == 0 || pos >= m->ctx) {
        return;
    }
    if (pos + n > m->ctx) {
        n = m->ctx - pos;
    }
    const struct llm_header *h = m->h;
    uint32_t dim = h->dim, hd = h->head_dim, half = hd / 2, hid = h->hidden_dim;
    uint32_t kv_dim = h->n_kv_heads * hd, q_dim = h->n_heads * hd;
    uint32_t group = h->n_heads / h->n_kv_heads;
    float eps = h->rms_eps;
    float scale = 1.0f / __builtin_sqrtf((float)hd);
    const float *rcos = (const float *)(m->base + h->rope_cos);
    const float *rsin = (const float *)(m->base + h->rope_sin);

    PROF_START;
    for (uint32_t t = 0; t < n; t++) {
        embed_row(m, m->x + (uint64_t)t * dim, ids[t]);
    }
    for (uint32_t l = 0; l < h->n_layers; l++) {
        const struct llm_layer *L = &m->L[l];
        /* K and V come out in floats (hb, hb2 are free until the
           feed-forward), are normed and roped there, then stored as halves. */
        float *kc = m->hb, *vc = m->hb2;

        for (uint32_t t = 0; t < n; t++) {
            rmsnorm(m->xb + (uint64_t)t * dim, m->x + (uint64_t)t * dim,
                    (const float *)(m->base + L->attn_norm), dim, eps);
            quantize_q8(m->xb + (uint64_t)t * dim, dim, m->xq + (uint64_t)t * dim,
                        m->xs + (uint64_t)t * (dim / 32));
        }
        PROF(0);
        matmat(m->q, q_dim, m, L->wq, q_dim, dim, m->xq, m->xs, n, m->xa);
        matmat(kc, kv_dim, m, L->wk, kv_dim, dim, m->xq, m->xs, n, m->xa);
        matmat(vc, kv_dim, m, L->wv, kv_dim, dim, m->xq, m->xs, n, m->xa);
        PROF(1);

        const float *qn = (const float *)(m->base + L->q_norm);
        const float *kn = (const float *)(m->base + L->k_norm);
        for (uint32_t t = 0; t < n; t++) {
            const float *cs = rcos + (uint64_t)(pos + t) * half;
            const float *sn = rsin + (uint64_t)(pos + t) * half;
            float *qt = m->q + (uint64_t)t * q_dim;
            float *kt = kc + (uint64_t)t * kv_dim;
            for (uint32_t hh = 0; hh < h->n_heads; hh++) {
                rmsnorm(qt + hh * hd, qt + hh * hd, qn, hd, eps);
                rope(qt + hh * hd, cs, sn, half);
            }
            for (uint32_t hh = 0; hh < h->n_kv_heads; hh++) {
                rmsnorm(kt + hh * hd, kt + hh * hd, kn, hd, eps);
                rope(kt + hh * hd, cs, sn, half);
            }
        }
        if (kv_write(m, l, pos, n, kc, vc, kv_dim) != 0) {
            return;
        }

        /* Causal attention: token t sees positions 0..pos+t. */
        for (uint32_t t = 0; t < n; t++) {
            uint32_t p = pos + t;
            float *o = m->xb + (uint64_t)t * q_dim;
            memset(o, 0, q_dim * sizeof(float));
            for (uint32_t hh = 0; hh < h->n_heads; hh++) {
                const float *qh = m->q + (uint64_t)t * q_dim + hh * hd;
                uint32_t kvh = hh / group;
                float mx = -3.0e38f;
                for (uint32_t s = 0; s <= p; s++) {
                    const uint16_t *k = kv_at(m->kchunk, m, l, s, kv_dim, kvh, hd);
                    float a = dot_f16(qh, k, hd) * scale;
                    m->att[s] = a;
                    if (a > mx) {
                        mx = a;
                    }
                }
                float sum = 0.0f;
                uint32_t s = 0;
                for (; s + 8 <= p + 1; s += 8) {
                    __m256 e = exp8(_mm256_sub_ps(_mm256_loadu_ps(m->att + s), _mm256_set1_ps(mx)));
                    _mm256_storeu_ps(m->att + s, e);
                }
                for (; s <= p; s++) {
                    m->att[s] = llm_expf(m->att[s] - mx);
                }
                for (s = 0; s <= p; s++) {
                    sum += m->att[s];
                }
                float inv = 1.0f / sum;
                for (uint32_t s = 0; s <= p; s++) {
                    const uint16_t *v = kv_at(m->vchunk, m, l, s, kv_dim, kvh, hd);
                    axpy_f16(o + hh * hd, m->att[s] * inv, v, hd);
                }
            }
            quantize_q8(o, q_dim, m->xq + (uint64_t)t * q_dim, m->xs + (uint64_t)t * (q_dim / 32));
        }
        PROF(2);
        matmat(m->xb2, dim, m, L->wo, dim, q_dim, m->xq, m->xs, n, m->xa);
        PROF(3);
        for (uint64_t i = 0; i < (uint64_t)n * dim; i++) {
            m->x[i] += m->xb2[i];
        }

        /* SwiGLU feed-forward. */
        for (uint32_t t = 0; t < n; t++) {
            rmsnorm(m->xb + (uint64_t)t * dim, m->x + (uint64_t)t * dim,
                    (const float *)(m->base + L->ffn_norm), dim, eps);
            quantize_q8(m->xb + (uint64_t)t * dim, dim, m->xq + (uint64_t)t * dim,
                        m->xs + (uint64_t)t * (dim / 32));
        }
        PROF(0);
        if (n == 1) {
            matmat2(m->hb, m->hb2, m, L->w_gate, L->w_up, hid, dim, m->xq, m->xs, m->xa);
        } else {
            matmat(m->hb, hid, m, L->w_gate, hid, dim, m->xq, m->xs, n, m->xa);
            matmat(m->hb2, hid, m, L->w_up, hid, dim, m->xq, m->xs, n, m->xa);
        }
        PROF(4);
        {
            /* SiLU(gate) * up, eight at a time (hid is a multiple of 32). */
            const __m256 one = _mm256_set1_ps(1.0f), neg = _mm256_set1_ps(-0.0f);
            for (uint64_t i = 0; i < (uint64_t)n * hid; i += 8) {
                __m256 g = _mm256_loadu_ps(m->hb + i);
                __m256 sg = _mm256_div_ps(g, _mm256_add_ps(one, exp8(_mm256_xor_ps(g, neg))));
                _mm256_storeu_ps(m->hb + i, _mm256_mul_ps(sg, _mm256_loadu_ps(m->hb2 + i)));
            }
        }
        for (uint32_t t = 0; t < n; t++) {
            quantize_q8(m->hb + (uint64_t)t * hid, hid, m->xq + (uint64_t)t * hid,
                        m->xs + (uint64_t)t * (hid / 32));
        }
        PROF(0);
        matmat(m->xb2, dim, m, L->w_down, dim, hid, m->xq, m->xs, n, m->xa);
        PROF(4);
        for (uint64_t i = 0; i < (uint64_t)n * dim; i++) {
            m->x[i] += m->xb2[i];
        }
    }
    const float *on = (const float *)(m->base + h->out_norm);
    if (argmax_out && m->vlogits) {
        for (uint32_t t = 0; t < n; t++) {
            float *hidd = m->xb + (uint64_t)t * dim;
            rmsnorm(hidd, m->x + (uint64_t)t * dim, on, dim, eps);
            quantize_q8(hidd, dim, m->xq + (uint64_t)t * dim, m->xs + (uint64_t)t * (dim / 32));
        }
        PROF(0);
        matmat(m->vlogits, h->vocab, m, h->embed, h->vocab, dim, m->xq, m->xs, n, m->xa);
        PROF(5);
        for (uint32_t t = 0; t < n; t++) {
            const float *row = m->vlogits + (uint64_t)t * h->vocab;
            uint32_t best = 0;
            for (uint32_t i = 1; i < h->vocab; i++) {
                if (row[i] > row[best]) {
                    best = i;
                }
            }
            argmax_out[t] = best;
        }
        memcpy(m->logits, m->vlogits + (uint64_t)(n - 1) * h->vocab, (uint64_t)h->vocab * 4);
        return;
    }
    float *last = m->x + (uint64_t)(n - 1) * dim;
    rmsnorm(last, last, on, dim, eps);
    quantize_q8(last, dim, m->xq, m->xs);
    PROF(0);
    matmat(m->logits, h->vocab, m, h->embed, h->vocab, dim, m->xq, m->xs, 1, m->xa);
    PROF(5);
}

void llm_forward(struct llm *m, uint32_t token, uint32_t pos) {
    forward_batch(m, &token, 1, pos, 0);
}

int llm_forward_verify(struct llm *m, const uint32_t *ids, uint32_t n, uint32_t pos,
                       uint32_t *argmax_out) {
    if (!m || !ids || !argmax_out || n == 0 || n > 8 || pos >= m->ctx || pos + n > m->ctx) {
        return -1;
    }
    if (!m->vlogits) {
        m->vlogits = grab(m, 8ull * m->h->vocab * 4);
        if (!m->vlogits) {
            return -1;
        }
    }
    forward_batch(m, ids, n, pos, argmax_out);
    return 0;
}

void llm_prefill(struct llm *m, const uint32_t *ids, uint32_t n, uint32_t pos) {
    while (n > 0) {
        uint32_t k = n > LLM_BATCH ? LLM_BATCH : n;
        forward_batch(m, ids, k, pos, 0);
        ids += k;
        pos += k;
        n -= k;
    }
}

/* ------------------------------------------------------------ sampling */

uint32_t llm_argmax(const struct llm *m, int32_t *logit_milli) {
    uint32_t best = 0;
    for (uint32_t i = 1; i < m->h->vocab; i++) {
        if (m->logits[i] > m->logits[best]) {
            best = i;
        }
    }
    if (logit_milli) {
        float v = m->logits[best] * 1000.0f;
        *logit_milli = (int32_t)(v >= 0 ? v + 0.5f : v - 0.5f);
    }
    return best;
}

static uint64_t xorshift(uint64_t *s) {
    uint64_t x = *s ? *s : 0x9E3779B97F4A7C15ull;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *s = x;
    return x;
}

uint32_t llm_sample(struct llm *m, uint32_t temp_milli, uint32_t top_k, uint32_t top_p_milli,
                    uint64_t *rng) {
    if (temp_milli == 0 || top_k <= 1) {
        return llm_argmax(m, 0);
    }
    if (top_k > LLM_TOP_K_MAX) {
        top_k = LLM_TOP_K_MAX;
    }
    /* Top-k by insertion into a small sorted list. */
    uint32_t idx[LLM_TOP_K_MAX];
    float val[LLM_TOP_K_MAX];
    uint32_t n = 0;
    for (uint32_t i = 0; i < m->h->vocab; i++) {
        float v = m->logits[i];
        if (n == top_k && v <= val[n - 1]) {
            continue;
        }
        uint32_t j = n < top_k ? n++ : n - 1;
        while (j > 0 && val[j - 1] < v) {
            val[j] = val[j - 1];
            idx[j] = idx[j - 1];
            j--;
        }
        val[j] = v;
        idx[j] = i;
    }
    float t = (float)temp_milli / 1000.0f;
    float p[LLM_TOP_K_MAX], sum = 0.0f;
    for (uint32_t i = 0; i < n; i++) {
        p[i] = llm_expf((val[i] - val[0]) / t);
        sum += p[i];
    }
    /* Top-p: keep the smallest prefix whose mass reaches top_p. */
    float top_p = top_p_milli ? (float)top_p_milli / 1000.0f : 1.0f;
    float cum = 0.0f;
    uint32_t keep = n;
    for (uint32_t i = 0; i < n; i++) {
        cum += p[i] / sum;
        if (cum >= top_p) {
            keep = i + 1;
            break;
        }
    }
    float kept = 0.0f;
    for (uint32_t i = 0; i < keep; i++) {
        kept += p[i];
    }
    float r = (float)(xorshift(rng) >> 40) / (float)(1ull << 24) * kept;
    for (uint32_t i = 0; i < keep; i++) {
        r -= p[i];
        if (r <= 0.0f) {
            return idx[i];
        }
    }
    return idx[keep - 1];
}

uint64_t llm_kv_bytes(const struct llm *m, uint32_t cap) {
    uint64_t kv_dim = (uint64_t)m->h->n_kv_heads * m->h->head_dim;
    return 2ull * m->h->n_layers * cap * kv_dim * sizeof(uint16_t);
}

uint64_t llm_kv_resident(const struct llm *m) {
    return m->kv_resident;
}

void llm_kv_copy(struct llm *m, void *buf, uint32_t cap, uint32_t from, uint32_t to, int into_model) {
    uint64_t kv_dim = (uint64_t)m->h->n_kv_heads * m->h->head_dim;
    if (to > cap || to > m->ctx || from >= to) {
        return;
    }
    uint16_t *b = buf;
    for (uint32_t l = 0; l < m->h->n_layers; l++) {
        uint32_t pos = from;
        while (pos < to) {
            uint32_t slot = pos % LLM_KV_CHUNK;
            uint32_t npos = LLM_KV_CHUNK - slot;
            if (npos > to - pos) {
                npos = to - pos;
            }
            uint64_t bytes = (uint64_t)npos * kv_dim * sizeof(uint16_t);
            uint64_t idx = (uint64_t)l * m->kv_nchunks + pos / LLM_KV_CHUNK;
            uint16_t *bk = b + ((uint64_t)l * cap + pos) * kv_dim;
            uint16_t *bv = b + ((uint64_t)(m->h->n_layers + l) * cap + pos) * kv_dim;
            if (into_model) {
                if (kv_ensure(m, l, pos) != 0) {
                    return;
                }
                memcpy(m->kchunk[idx] + (uint64_t)slot * kv_dim, bk, bytes);
                memcpy(m->vchunk[idx] + (uint64_t)slot * kv_dim, bv, bytes);
            } else if (!m->kchunk[idx]) {
                /* A chunk never written is the zeros the old full cache held. */
                memset(bk, 0, bytes);
                memset(bv, 0, bytes);
            } else {
                memcpy(bk, m->kchunk[idx] + (uint64_t)slot * kv_dim, bytes);
                memcpy(bv, m->vchunk[idx] + (uint64_t)slot * kv_dim, bytes);
            }
            pos += npos;
        }
    }
}
