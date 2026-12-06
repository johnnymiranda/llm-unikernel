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
/* Same, ending a guest that reaches `frames` vsyncs (0 = no limit). */
int guest_run_limited(const char *src, uint64_t frames, struct guest_report *rep);
/* Same, with rdi/rsi/rdx set to args at entry. result.ret is the rdi the
   guest passed to halt_guest. */
int guest_run_args(const char *src, const uint64_t args[3], uint64_t frames,
                   struct guest_report *rep);
/* Read a listing from the console input until a line ".end"; it becomes
   program "user". Returns its line count, or -1. */
int guest_load_user(void);
void guest_print_report(const char *name, const char *src, const struct guest_report *rep);
void guest_source_line(const char *src, uint32_t n, char *buf, int cap);
const struct guest_prog *guest_find(const char *name);
void guest_command(const char *name);
/* Run `name` and end it after `frames` vsyncs (the run_ok cap). */
void guest_command_frames(const char *name, uint64_t frames);
void guest_list(void);
void guest_repair_command(const char *name);

#endif
