#ifndef LLM_UNIKERNEL_GUEST_H
#define LLM_UNIKERNEL_GUEST_H

#include <stdint.h>

#include "sandbox.h"

/* A listing in the dialect, assembled in the kernel and run in ring 3. */

enum guest_stage {
    GUEST_STAGE_ASSEMBLE = 1, /* did not assemble, or failed the scan */
    GUEST_STAGE_RUN = 2,      /* ran; see result.exit */
    GUEST_STAGE_MEMORY = 3,   /* no room for the assembler's buffers */
};

struct guest_report {
    int stage;
    uint32_t line;    /* source line of the error or fault, 0 if unknown */
    char message[160];
    uint32_t code_len, data_len;
    struct guest_result result;
};

struct guest_prog {
    const char *name;
    const char *about;
    const char *src;
};

/* Built from the guest directory by scripts/embed_guest.py. */
extern const struct guest_prog guest_progs[];
extern const int guest_prog_count;

int guest_run(const char *src, struct guest_report *rep);
void guest_print_report(const char *name, const char *src, const struct guest_report *rep);
void guest_source_line(const char *src, uint32_t n, char *buf, int cap);
const struct guest_prog *guest_find(const char *name);
void guest_command(const char *name);
void guest_list(void);

#endif
