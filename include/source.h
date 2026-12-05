#ifndef LLM_UNIKERNEL_SOURCE_H
#define LLM_UNIKERNEL_SOURCE_H

#include <stdint.h>

/* The kernel's own source, embedded at build time (scripts/embed_source.py). */
struct source_file {
    const char *path;
    const char *text;
    uint32_t len;
};

extern const struct source_file source_files[];
extern const int source_file_count;

#endif
