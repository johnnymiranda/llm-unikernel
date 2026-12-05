/* Qwen3 inference on one core: Q8_0 weights read in place from the packed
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

/* out += w * v, n floats */
static void axpy(float *out, float w, const float *v, uint32_t n) {
    __m256 ww = _mm256_set1_ps(w);
    uint32_t i = 0;
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_ps(out + i, _mm256_fmadd_ps(ww, _mm256_loadu_ps(v + i), _mm256_loadu_ps(out + i)));
    }
    for (; i < n; i++) {
        out[i] += w * v[i];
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

static inline __m256 dot_block(const int8_t *w, const int8_t *x) {
    __m256i wv = _mm256_loadu_si256((const __m256i *)w);
    __m256i xv = _mm256_loadu_si256((const __m256i *)x);
    /* maddubs wants unsigned * signed: |w| * (x with w's sign). */
    __m256i prod = _mm256_maddubs_epi16(_mm256_sign_epi8(wv, wv), _mm256_sign_epi8(xv, wv));
    return _mm256_cvtepi32_ps(_mm256_madd_epi16(prod, _mm256_set1_epi16(1)));
}

/* out[r] = sum_c W[r,c] * x[c] for a packed Q8 matrix at `off`. */
static void matvec(const struct llm *m, float *out, uint64_t off, uint32_t rows, uint32_t cols,
                   const int8_t *xq, const float *xs) {
    uint32_t nb = cols / 32;
    const float *ws = (const float *)(m->base + off);
    const int8_t *wq = (const int8_t *)(m->base + off + ALIGN64((uint64_t)rows * nb * 4));
    uint32_t r = 0;
    for (; r + 2 <= rows; r += 2) {
        const int8_t *w0 = wq + (uint64_t)r * cols, *w1 = w0 + cols;
        const float *s0 = ws + (uint64_t)r * nb, *s1 = s0 + nb;
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        for (uint32_t b = 0; b < nb; b++) {
            __m256 x = _mm256_set1_ps(xs[b]);
            a0 = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_set1_ps(s0[b]), x), dot_block(w0 + b * 32, xq + b * 32), a0);
            a1 = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_set1_ps(s1[b]), x), dot_block(w1 + b * 32, xq + b * 32), a1);
        }
        out[r] = hsum8(a0);
        out[r + 1] = hsum8(a1);
    }
    for (; r < rows; r++) {
        const int8_t *w0 = wq + (uint64_t)r * cols;
        const float *s0 = ws + (uint64_t)r * nb;
        __m256 a0 = _mm256_setzero_ps();
        for (uint32_t b = 0; b < nb; b++) {
            a0 = _mm256_fmadd_ps(_mm256_set1_ps(s0[b] * xs[b]), dot_block(w0 + b * 32, xq + b * 32), a0);
        }
        out[r] = hsum8(a0);
    }
}

/* One embedding row, dequantized. */
static void embed_row(const struct llm *m, float *out, uint32_t token) {
    const struct llm_header *h = m->h;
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
    struct llm_alloc a = m->a;
    for (int i = m->nallocs - 1; i >= 0; i--) {
        a.free(m->allocs[i].p, m->allocs[i].bytes);
    }
    a.free(m, sizeof *m);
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
    if (h->dim % 32 || h->hidden_dim % 32 || h->head_dim % 16 || h->n_heads % h->n_kv_heads ||
        (uint64_t)h->n_heads * h->head_dim % 32) {
        *why = "model shape is not supported";
        return -1;
    }
    uint64_t kv_dim = (uint64_t)h->n_kv_heads * h->head_dim;
    uint64_t per_pos = (uint64_t)h->n_layers * kv_dim * 2 * sizeof(float);
    if (ctx_len == 0) {
        ctx_len = h->rope_len;
        while (ctx_len > 64 && per_pos * ctx_len > budget) {
            ctx_len /= 2;
        }
    }
    if (ctx_len > h->rope_len) {
        ctx_len = h->rope_len;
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
    m->x = grab(m, h->dim * 4);
    m->xb = grab(m, big * 4);
    m->xb2 = grab(m, h->dim * 4);
    m->q = grab(m, q_dim * 4);
    m->hb = grab(m, h->hidden_dim * 4);
    m->hb2 = grab(m, h->hidden_dim * 4);
    m->att = grab(m, (uint64_t)ctx_len * 4);
    m->logits = grab(m, (uint64_t)h->vocab * 4);
    m->xq = grab(m, big);
    m->xs = grab(m, big / 32 * 4);
    m->kcache = grab(m, per_pos / 2 * ctx_len);
    m->vcache = grab(m, per_pos / 2 * ctx_len);
    if (!m->x || !m->xb || !m->xb2 || !m->q || !m->hb || !m->hb2 || !m->att || !m->logits ||
        !m->xq || !m->xs || !m->kcache || !m->vcache) {
        llm_close(m);
        *why = "out of memory for the KV cache and activations";
        return -1;
    }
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

void llm_forward(struct llm *m, uint32_t token, uint32_t pos) {
    const struct llm_header *h = m->h;
    uint32_t dim = h->dim, hd = h->head_dim, half = hd / 2;
    uint32_t kv_dim = h->n_kv_heads * hd, q_dim = h->n_heads * hd;
    uint32_t group = h->n_heads / h->n_kv_heads;
    float eps = h->rms_eps;
    float scale = 1.0f / __builtin_sqrtf((float)hd);
    const float *cs = (const float *)(m->base + h->rope_cos) + (uint64_t)pos * half;
    const float *sn = (const float *)(m->base + h->rope_sin) + (uint64_t)pos * half;

    embed_row(m, m->x, token);
    for (uint32_t l = 0; l < h->n_layers; l++) {
        const struct llm_layer *L = &m->L[l];
        float *kc = m->kcache + ((uint64_t)l * m->ctx + pos) * kv_dim;
        float *vc = m->vcache + ((uint64_t)l * m->ctx + pos) * kv_dim;

        rmsnorm(m->xb, m->x, (const float *)(m->base + L->attn_norm), dim, eps);
        quantize_q8(m->xb, dim, m->xq, m->xs);
        matvec(m, m->q, L->wq, q_dim, dim, m->xq, m->xs);
        matvec(m, kc, L->wk, kv_dim, dim, m->xq, m->xs);
        matvec(m, vc, L->wv, kv_dim, dim, m->xq, m->xs);

        const float *qn = (const float *)(m->base + L->q_norm);
        const float *kn = (const float *)(m->base + L->k_norm);
        for (uint32_t hh = 0; hh < h->n_heads; hh++) {
            rmsnorm(m->q + hh * hd, m->q + hh * hd, qn, hd, eps);
            rope(m->q + hh * hd, cs, sn, half);
        }
        for (uint32_t hh = 0; hh < h->n_kv_heads; hh++) {
            rmsnorm(kc + hh * hd, kc + hh * hd, kn, hd, eps);
            rope(kc + hh * hd, cs, sn, half);
        }

        /* Attention, one query head at a time over positions 0..pos. */
        memset(m->xb, 0, q_dim * sizeof(float));
        for (uint32_t hh = 0; hh < h->n_heads; hh++) {
            const float *qh = m->q + hh * hd;
            uint32_t kvh = hh / group;
            float mx = -3.0e38f;
            for (uint32_t t = 0; t <= pos; t++) {
                const float *k = m->kcache + ((uint64_t)l * m->ctx + t) * kv_dim + kvh * hd;
                float s = dot_f32(qh, k, hd) * scale;
                m->att[t] = s;
                if (s > mx) {
                    mx = s;
                }
            }
            float sum = 0.0f;
            for (uint32_t t = 0; t <= pos; t++) {
                m->att[t] = llm_expf(m->att[t] - mx);
                sum += m->att[t];
            }
            float inv = 1.0f / sum;
            float *o = m->xb + hh * hd;
            for (uint32_t t = 0; t <= pos; t++) {
                const float *v = m->vcache + ((uint64_t)l * m->ctx + t) * kv_dim + kvh * hd;
                axpy(o, m->att[t] * inv, v, hd);
            }
        }
        quantize_q8(m->xb, q_dim, m->xq, m->xs);
        matvec(m, m->xb2, L->wo, dim, q_dim, m->xq, m->xs);
        for (uint32_t i = 0; i < dim; i++) {
            m->x[i] += m->xb2[i];
        }

        /* SwiGLU feed-forward. */
        rmsnorm(m->xb, m->x, (const float *)(m->base + L->ffn_norm), dim, eps);
        quantize_q8(m->xb, dim, m->xq, m->xs);
        matvec(m, m->hb, L->w_gate, h->hidden_dim, dim, m->xq, m->xs);
        matvec(m, m->hb2, L->w_up, h->hidden_dim, dim, m->xq, m->xs);
        for (uint32_t i = 0; i < h->hidden_dim; i++) {
            float g = m->hb[i];
            m->hb[i] = g / (1.0f + llm_expf(-g)) * m->hb2[i];
        }
        quantize_q8(m->hb, h->hidden_dim, m->xq, m->xs);
        matvec(m, m->xb2, L->w_down, dim, h->hidden_dim, m->xq, m->xs);
        for (uint32_t i = 0; i < dim; i++) {
            m->x[i] += m->xb2[i];
        }
    }
    rmsnorm(m->x, m->x, (const float *)(m->base + h->out_norm), dim, eps);
    quantize_q8(m->x, dim, m->xq, m->xs);
    matvec(m, m->logits, h->embed, h->vocab, dim, m->xq, m->xs);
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
