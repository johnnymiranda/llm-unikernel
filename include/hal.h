#ifndef LLM_UNIKERNEL_HAL_H
#define LLM_UNIKERNEL_HAL_H

#include <stdint.h>

/* Arch implements these. kernel/ does not touch ports, the IDT, or page tables.
   An aarch64 port would provide the same functions and nothing in kernel/ would move. */

void hal_serial_init(void);
void hal_serial_putc(char c);
void hal_interrupts_init(void);

/* ASCII from the PS/2 keyboard, or a byte from the serial port. -1 if none. */
int hal_poll_char(void);

/* 1 if the 8042 answered the boot probe. A missing controller is 0, and the
   keyboard IRQ stays masked. Valid only after hal_interrupts_init. */
int hal_i8042_present(void);

/* 100 Hz. The PIT until the local APIC timer is calibrated, then the APIC. */
uint64_t hal_ticks(void);
const char *hal_timer_name(void);
void hal_reboot(void);

/* Turn on SSE, and AVX when the CPU and firmware allow it. Returns
   HAL_FPU_* bits. Only code built for it (the model engine) uses them;
   interrupt handlers never touch vector registers. */
#define HAL_FPU_SSE 1
#define HAL_FPU_AVX2_FMA 2
int hal_fpu_init(void);
/* Identity-map RAM above the boot map (4 GiB), up to HAL_MAP_LIMIT. 0 on
   success. */
#define HAL_MAP_LIMIT 0x1000000000ull /* 64 GiB */
int hal_map_ram(uint64_t base, uint64_t length);
void hal_halt(void) __attribute__((noreturn));

#endif
