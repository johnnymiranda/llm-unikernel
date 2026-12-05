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

/* 100 Hz. The PIT until the local APIC timer is calibrated, then the APIC. */
uint64_t hal_ticks(void);
const char *hal_timer_name(void);
void hal_reboot(void);
void hal_halt(void) __attribute__((noreturn));

#endif
