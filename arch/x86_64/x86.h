#ifndef LLM_UNIKERNEL_X86_H
#define LLM_UNIKERNEL_X86_H

#include <stdint.h>

static inline void outb(uint16_t port, uint8_t val) {
    __asm__ volatile("outb %0, %1" : : "a"(val), "Nd"(port));
}

static inline uint8_t inb(uint16_t port) {
    uint8_t v;
    __asm__ volatile("inb %1, %0" : "=a"(v) : "Nd"(port));
    return v;
}

static inline void io_wait(void) {
    outb(0x80, 0);
}

/* Identity-map [phys, phys+length) with 2 MiB pages so the framebuffer (and,
   later, a high module) is writable. Returns 0 on success. */
int arch_map_physical(uint64_t phys, uint64_t length);

struct isr_frame {
    uint64_t r15, r14, r13, r12, r11, r10, r9, r8;
    uint64_t rdi, rsi, rbp, rbx, rdx, rcx, rax;
    uint64_t vec, err, rip, cs, rflags;
};

void isr_dispatch(struct isr_frame *frame);

void serial_init(void);
void serial_putc(char c);
int serial_poll(void);

void ps2_init(void);
void ps2_drain(void);
void ps2_push_scancode(uint8_t sc);
int ps2_poll_ascii(void);

void idt_init(void);
void irq_init(void);
void pic_eoi(int irq);

extern volatile uint64_t pit_ticks;

#endif
