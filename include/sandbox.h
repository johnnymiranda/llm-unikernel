#ifndef LLM_UNIKERNEL_SANDBOX_H
#define LLM_UNIKERNEL_SANDBOX_H

#include <stdint.h>

/* Run one assembled guest in ring 3. The arch maps the windows from
   include/abi.h (code RX, data and stack RW+NX, trampolines RX), enters
   with iretq, serves int 0x80 through `service`, and comes back when the
   guest calls halt_guest, faults, or goes 2 seconds without vsync. */

struct guest_image {
    const uint8_t *code;
    uint32_t code_len;
    const uint8_t *data;
    uint32_t data_len;
    uint64_t entry;
    uint64_t args[3]; /* rdi, rsi, rdx at entry */
};

enum guest_exit {
    GUEST_HALT = 0,
    GUEST_FAULT = 1,
    GUEST_TIMEOUT = 2,
    GUEST_NO_MEMORY = 3,
    GUEST_STOPPED = 4, /* the user pressed Esc */
    GUEST_FRAMES = 5,  /* reached the frame limit without a fault: run_ok */
};

struct guest_result {
    int exit;
    uint64_t vector; /* GUEST_FAULT: exception vector */
    uint64_t err;    /* error code, 0 if the vector has none */
    uint64_t cr2;    /* page faults */
    uint64_t rip;
    uint64_t vsyncs;
    uint64_t ticks; /* run time in 100 Hz ticks */
    uint64_t ret;   /* rdi when the guest called halt_guest: its result */
};

/* Called on every int 0x80. Returns the guest's rax. Sets *stop to end the
   guest with `stop_reason` (a guest_exit). */
typedef uint64_t (*guest_service_fn)(uint64_t id, const uint64_t args[5], int *stop);

/* frame_limit: end the guest with GUEST_FRAMES at that many vsyncs; 0 = none. */
int sandbox_run(const struct guest_image *img, guest_service_fn service, uint64_t frame_limit,
                struct guest_result *res);

/* Inside a service: wait for the next timer tick with interrupts on, and
   reset the no-vsync watchdog. */
void sandbox_vsync(void);

const char *sandbox_vector_name(uint64_t vec);
uint32_t sandbox_rand(void);

#endif
