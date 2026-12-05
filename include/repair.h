#ifndef LLM_UNIKERNEL_REPAIR_H
#define LLM_UNIKERNEL_REPAIR_H

#include <stdint.h>

#define REPAIR_ROUNDS 6    /* runs, including the first */
#define REPAIR_FRAMES 300  /* a guest that vsyncs this often without a fault is run_ok */

struct patch {
    uint32_t line; /* 0: the line the failure names */
    char text[120];
};

/* Produces the patch for a failed round from the prompt the model would see.
   Returns 0 with *out filled, or -1 if it has nothing. */
typedef int (*patch_fn)(void *ctx, int round, const char *prompt, uint32_t fault_line,
                        struct patch *out);

struct scripted {
    struct patch *patches;
    int n;
    int next;
};

struct repair_summary {
    int rounds;
    int patches;
    int fixed;
};

/* Run the loop on a listing. With next == 0, the listing's own `;patch`
   lines are the script. */
int repair_run(const char *name, const char *about, const char *listing, patch_fn next,
               void *ctx, struct repair_summary *sum);
struct guest_report;
/* A failed tool run, as text for the model: what failed, where, a hint,
   and to call define_tool again. */
void repair_describe(const char *src, const struct guest_report *r, char *out, uint32_t cap);

int repair_scripted(void *ctx, int round, const char *prompt, uint32_t fault_line,
                    struct patch *out);

#endif
