#include "hal.h"
#include "x86.h"

void hal_serial_init(void) {
    serial_init();
}

void hal_serial_putc(char c) {
    serial_putc(c);
}

void hal_interrupts_init(void) {
    gdt_init();
    idt_init();
    ps2_init();
    irq_init();
}

int hal_poll_char(void) {
    int c = ps2_poll_ascii();
    if (c >= 0) {
        return c;
    }
    return serial_poll();
}

const char *hal_timer_name(void) {
    return timer_source()[0] == 'l' ? "lapic timer" : "pit irq0";
}

uint64_t hal_ticks(void) {
    return timer_ticks;
}

void hal_reboot(void) {
    for (int i = 0; i < 100000; i++) {
        if ((inb(0x64) & 0x02) == 0) {
            break;
        }
    }
    outb(0x64, 0xFE);
    hal_halt();
}

void hal_halt(void) {
    for (;;) {
        __asm__ volatile("cli; hlt");
    }
}
