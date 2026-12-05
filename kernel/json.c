/* Just enough JSON to read a model's tool call: find a key in an object,
   read a string (with escapes) or an integer. No allocation; values are
   spans into the input. Malformed input fails rather than guessing. */

#include "json.h"

static const char *ws(const char *p, const char *e) {
    while (p < e && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) {
        p++;
    }
    return p;
}

/* Skip one value starting at p; return the byte after it, or 0. */
static const char *skip(const char *p, const char *e, int depth) {
    p = ws(p, e);
    if (p >= e || depth > 32) {
        return 0;
    }
    if (*p == '"') {
        for (p++; p < e; p++) {
            if (*p == '\\') {
                p++;
            } else if (*p == '"') {
                return p + 1;
            }
        }
        return 0;
    }
    if (*p == '{' || *p == '[') {
        char close = *p == '{' ? '}' : ']';
        int is_obj = *p == '{';
        p = ws(p + 1, e);
        if (p < e && *p == close) {
            return p + 1;
        }
        for (;;) {
            if (is_obj) {
                p = skip(p, e, depth + 1); /* key */
                if (!p) {
                    return 0;
                }
                p = ws(p, e);
                if (p >= e || *p != ':') {
                    return 0;
                }
                p++;
            }
            p = skip(p, e, depth + 1);
            if (!p) {
                return 0;
            }
            p = ws(p, e);
            if (p < e && *p == ',') {
                p++;
                continue;
            }
            if (p < e && *p == close) {
                return p + 1;
            }
            return 0;
        }
    }
    const char *s = p;
    while (p < e && *p != ',' && *p != '}' && *p != ']' && *p != ' ' && *p != '\n' &&
           *p != '\r' && *p != '\t') {
        p++;
    }
    return p > s ? p : 0;
}

int json_value(const char *p, uint32_t len, struct json_val *out) {
    const char *e = p + len;
    const char *s = ws(p, e);
    const char *t = skip(s, e, 0);
    if (!t) {
        return -1;
    }
    out->p = s;
    out->len = (uint32_t)(t - s);
    return 0;
}

int json_get(const struct json_val *obj, const char *key, struct json_val *out) {
    const char *p = obj->p, *e = obj->p + obj->len;
    p = ws(p, e);
    if (p >= e || *p != '{') {
        return -1;
    }
    p = ws(p + 1, e);
    if (p < e && *p == '}') {
        return -1;
    }
    while (p < e) {
        const char *k = ws(p, e);
        const char *ke = skip(k, e, 0);
        if (!ke || *k != '"') {
            return -1;
        }
        /* Compare the raw key (keys we look up have no escapes). */
        uint32_t klen = (uint32_t)(ke - k - 2), i = 0;
        int match = 1;
        for (; key[i] && i < klen; i++) {
            if (k[1 + i] != key[i]) {
                match = 0;
                break;
            }
        }
        if (key[i] || i != klen) {
            match = 0;
        }
        p = ws(ke, e);
        if (p >= e || *p != ':') {
            return -1;
        }
        const char *v = ws(p + 1, e);
        const char *ve = skip(v, e, 0);
        if (!ve) {
            return -1;
        }
        if (match) {
            out->p = v;
            out->len = (uint32_t)(ve - v);
            return 0;
        }
        p = ws(ve, e);
        if (p < e && *p == ',') {
            p++;
            continue;
        }
        return -1;
    }
    return -1;
}

int json_string(const struct json_val *v, char *buf, uint32_t cap) {
    if (v->len < 2 || v->p[0] != '"' || cap == 0) {
        return -1;
    }
    uint32_t n = 0;
    for (uint32_t i = 1; i + 1 < v->len; i++) {
        char c = v->p[i];
        if (c == '\\' && i + 2 < v->len) {
            char d = v->p[++i];
            switch (d) {
            case 'n':
                c = '\n';
                break;
            case 't':
                c = '\t';
                break;
            case 'r':
                c = '\r';
                break;
            case 'b':
                c = '\b';
                break;
            case 'f':
                c = '\f';
                break;
            case 'u': {
                uint32_t cp = 0;
                for (int k = 0; k < 4 && i + 1 < v->len; k++) {
                    char h = v->p[++i];
                    cp = cp * 16 + (uint32_t)(h >= 'a' ? h - 'a' + 10 : h >= 'A' ? h - 'A' + 10 : h - '0');
                }
                c = cp < 0x80 ? (char)cp : '?';
                break;
            }
            default:
                c = d; /* \" \\ \/ */
            }
        }
        if (n + 1 >= cap) {
            return -1;
        }
        buf[n++] = c;
    }
    buf[n] = 0;
    return (int)n;
}

int json_int(const struct json_val *v, int64_t *out) {
    const char *p = v->p, *e = v->p + v->len;
    int neg = 0;
    if (p < e && *p == '"') { /* models often quote numbers */
        p++;
        e--;
    }
    if (p < e && *p == '-') {
        neg = 1;
        p++;
    }
    if (p >= e || *p < '0' || *p > '9') {
        return -1;
    }
    int64_t x = 0;
    while (p < e && *p >= '0' && *p <= '9') {
        x = x * 10 + (*p++ - '0');
    }
    *out = neg ? -x : x;
    return 0;
}

int json_index(const struct json_val *arr, uint32_t i, struct json_val *out) {
    const char *p = arr->p, *e = arr->p + arr->len;
    p = ws(p, e);
    if (p >= e || *p != '[') {
        return -1;
    }
    p = ws(p + 1, e);
    for (uint32_t k = 0; p < e && *p != ']'; k++) {
        const char *v = ws(p, e);
        const char *ve = skip(v, e, 0);
        if (!ve) {
            return -1;
        }
        if (k == i) {
            out->p = v;
            out->len = (uint32_t)(ve - v);
            return 0;
        }
        p = ws(ve, e);
        if (p < e && *p == ',') {
            p++;
        }
    }
    return -1;
}
