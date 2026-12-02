#include "x86.h"

volatile uint64_t pit_ticks;

static void pic_remap(void) {
    outb(0x20, 0x11);
    io_wait();
    outb(0xA0, 0x11);
    io_wait();
    outb(0x21, 0x20);
    io_wait();
    outb(0xA1, 0x28);
    io_wait();
    outb(0x21, 0x04);
    io_wait();
    outb(0xA1, 0x02);
    io_wait();
    outb(0x21, 0x01);
    io_wait();
    outb(0xA1, 0x01);
    io_wait();
    /* Timer (IRQ0) and keyboard (IRQ1). Everything else stays masked. */
    outb(0x21, 0xFC);
    outb(0xA1, 0xFF);
}

static void pit_init(void) {
    uint16_t div = (uint16_t)(1193182u / 100u);
    outb(0x43, 0x36);
    outb(0x40, (uint8_t)(div & 0xFF));
    outb(0x40, (uint8_t)((div >> 8) & 0xFF));
}

void pic_eoi(int irq) {
    if (irq >= 8) {
        outb(0xA0, 0x20);
    }
    outb(0x20, 0x20);
}

void irq_init(void) {
    pic_remap();
    pit_init();
    ps2_drain();
    __asm__ volatile("sti");
}
