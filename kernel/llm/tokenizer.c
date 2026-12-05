/* Qwen2's byte-level BPE. Pre-tokenize with the rules of the "qwen2"
   pre-tokenizer regex (by hand: no regex engine here), then merge each piece
   from single bytes up, lowest merge rank first.

     (?i:'s|'t|'re|'ve|'m|'ll|'d) | [^\r\n\p{L}\p{N}]?\p{L}+ | \p{N}
     | ?[^\s\p{L}\p{N}]+[\r\n]* | \s*[\r\n]+ | \s+(?!\S) | \s+

   \p{L} is approximated as ASCII letters plus every byte >= 0x80, which
   keeps UTF-8 letters together; \p{N} as ASCII digits. For the prompts this
   kernel sees (English and assembly) that is the same split. */

#include "llm_internal.h"

#define PIECE_MAX 512

static int is_letter(uint8_t c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c >= 0x80;
}

static int is_digit(uint8_t c) {
    return c >= '0' && c <= '9';
}

static int is_space(uint8_t c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f';
}

static int is_nl(uint8_t c) {
    return c == '\n' || c == '\r';
}

static uint8_t lower(uint8_t c) {
    return (c >= 'A' && c <= 'Z') ? (uint8_t)(c + 32) : c;
}

/* Length of the pre-token starting at s[0] (n bytes left), at least 1. */
static uint32_t pretoken(const uint8_t *s, uint32_t n) {
    /* contractions */
    if (s[0] == '\'' && n >= 2) {
        uint8_t a = lower(s[1]);
        uint8_t b = n >= 3 ? lower(s[2]) : 0;
        if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l')) {
            return 3;
        }
        if (a == 's' || a == 't' || a == 'm' || a == 'd') {
            return 2;
        }
    }
    /* [^\r\n\p{L}\p{N}]?\p{L}+ */
    {
        uint32_t i = 0;
        if (!is_letter(s[0]) && !is_nl(s[0]) && !is_digit(s[0]) && n > 1 && is_letter(s[1])) {
            i = 1;
        }
        if (i < n && is_letter(s[i])) {
            while (i < n && is_letter(s[i])) {
                i++;
            }
            return i;
        }
    }
    /* \p{N} */
    if (is_digit(s[0])) {
        return 1;
    }
    /*  ?[^\s\p{L}\p{N}]+[\r\n]* */
    {
        uint32_t i = s[0] == ' ' ? 1 : 0;
        uint32_t start = i;
        while (i < n && !is_space(s[i]) && !is_letter(s[i]) && !is_digit(s[i])) {
            i++;
        }
        if (i > start) {
            while (i < n && is_nl(s[i])) {
                i++;
            }
            return i;
        }
    }
    /* whitespace: \s*[\r\n]+ | \s+(?!\S) | \s+ */
    uint32_t k = 0;
    while (k < n && is_space(s[k])) {
        k++;
    }
    if (k > 0) {
        uint32_t last_nl = 0;
        for (uint32_t i = 0; i < k; i++) {
            if (is_nl(s[i])) {
                last_nl = i + 1;
            }
        }
        if (last_nl) {
            return last_nl;
        }
        if (k == n || k == 1) {
            return k;
        }
        return k - 1; /* leave one space to lead the next word */
    }
    return 1;
}

static int find_merge(const struct llm *m, uint32_t left, uint32_t right, uint32_t *rank,
                      uint32_t *result) {
    const struct llm_merge *mg = (const struct llm_merge *)(m->base + m->h->merges);
    uint64_t key = ((uint64_t)left << 32) | right;
    uint32_t lo = 0, hi = m->h->n_merges;
    while (lo < hi) {
        uint32_t mid = (lo + hi) / 2;
        if (mg[mid].key < key) {
            lo = mid + 1;
        } else if (mg[mid].key > key) {
            hi = mid;
        } else {
            *rank = mg[mid].rank;
            *result = mg[mid].result;
            return 1;
        }
    }
    return 0;
}

static int bpe(const struct llm *m, const uint8_t *s, uint32_t n, uint32_t *ids, int cap) {
    static uint32_t piece[PIECE_MAX];
    const uint32_t *byte_tok = (const uint32_t *)(m->base + m->h->byte_tok);
    if (n > PIECE_MAX) {
        n = PIECE_MAX;
    }
    for (uint32_t i = 0; i < n; i++) {
        piece[i] = byte_tok[s[i]];
    }
    uint32_t len = n;
    while (len > 1) {
        uint32_t best = 0xFFFFFFFFu, at = 0, res = 0;
        for (uint32_t i = 0; i + 1 < len; i++) {
            uint32_t r, out;
            if (find_merge(m, piece[i], piece[i + 1], &r, &out) && r < best) {
                best = r;
                at = i;
                res = out;
            }
        }
        if (best == 0xFFFFFFFFu) {
            break;
        }
        piece[at] = res;
        memmove(&piece[at + 1], &piece[at + 2], (len - at - 2) * sizeof piece[0]);
        len--;
    }
    int k = 0;
    for (uint32_t i = 0; i < len && k < cap; i++) {
        ids[k++] = piece[i];
    }
    return k;
}

int llm_encode(const struct llm *m, const char *text, uint32_t *ids, int cap) {
    const uint8_t *s = (const uint8_t *)text;
    uint32_t n = 0;
    while (s[n]) {
        n++;
    }
    int k = 0;
    uint32_t i = 0;
    while (i < n && k < cap) {
        uint32_t len = pretoken(s + i, n - i);
        k += bpe(m, s + i, len, ids + k, cap - k);
        i += len;
    }
    return k;
}

const uint8_t *llm_token_bytes(const struct llm *m, uint32_t id, uint32_t *len) {
    const uint32_t *off = (const uint32_t *)(m->base + m->h->tok_off);
    if (id >= m->h->vocab) {
        *len = 0;
        return 0;
    }
    *len = off[id + 1] - off[id];
    return m->base + m->h->tok_bytes + off[id];
}

uint32_t llm_token_find(const struct llm *m, const char *text) {
    uint32_t n = 0;
    while (text[n]) {
        n++;
    }
    const uint32_t *off = (const uint32_t *)(m->base + m->h->tok_off);
    const uint8_t *bytes = m->base + m->h->tok_bytes;
    for (uint32_t id = 0; id < m->h->vocab; id++) {
        if (off[id + 1] - off[id] == n && memcmp(bytes + off[id], text, n) == 0) {
            return id;
        }
    }
    return 0xFFFFFFFFu;
}
