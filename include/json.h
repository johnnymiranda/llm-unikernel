#ifndef LLM_UNIKERNEL_JSON_H
#define LLM_UNIKERNEL_JSON_H

#include <stdint.h>

/* A span of the input holding one JSON value. */
struct json_val {
    const char *p;
    uint32_t len;
};

/* The first value in p[0..len). 0 or -1. */
int json_value(const char *p, uint32_t len, struct json_val *out);
/* obj must be an object; finds `key`. 0 or -1. */
int json_get(const struct json_val *obj, const char *key, struct json_val *out);
/* Element i of an array. 0 or -1. */
int json_index(const struct json_val *arr, uint32_t i, struct json_val *out);
/* Unescaped string into buf (NUL-terminated); its length, or -1. */
int json_string(const struct json_val *v, char *buf, uint32_t cap);
/* An integer (bare or quoted). 0 or -1. */
int json_int(const struct json_val *v, int64_t *out);

#endif
