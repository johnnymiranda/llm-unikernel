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

static inline void outl(uint16_t port, uint32_t val) {
    __asm__ volatile("outl %0, %1" : : "a"(val), "Nd"(port));
}

static inline uint32_t inl(uint16_t port) {
    uint32_t v;
    __asm__ volatile("inl %1, %0" : "=a"(v) : "Nd"(port));
    return v;
}

/* Identity-map [phys, phys+length) with 2 MiB pages so the framebuffer (and,
   later, a high module) is writable. Returns 0 on success. */
int arch_map_physical(uint64_t phys, uint64_t length);

struct boot_info;
void boot_reserve(struct boot_info *bi, uint64_t base, uint64_t length, const char *what);

static inline void cpuid(uint32_t leaf, uint32_t sub, uint32_t *a, uint32_t *b, uint32_t *c,
                         uint32_t *d) {
    __asm__ volatile("cpuid" : "=a"(*a), "=b"(*b), "=c"(*c), "=d"(*d) : "a"(leaf), "c"(sub));
}

static inline uint64_t rdmsr(uint32_t msr) {
    uint32_t lo, hi;
    __asm__ volatile("rdmsr" : "=a"(lo), "=d"(hi) : "c"(msr));
    return ((uint64_t)hi << 32) | lo;
}

static inline void wrmsr(uint32_t msr, uint64_t v) {
    __asm__ volatile("wrmsr" : : "c"(msr), "a"((uint32_t)v), "d"((uint32_t)(v >> 32)));
}

/* The stub's pushes, then the CPU's. In long mode the CPU always pushes
   SS:RSP, so rsp and ss are valid for every trap. */
struct isr_frame {
    uint64_t r15, r14, r13, r12, r11, r10, r9, r8;
    uint64_t rdi, rsi, rbp, rbx, rdx, rcx, rax;
    uint64_t vec, err, rip, cs, rflags, rsp, ss;
};

void gdt_init(void);
void sandbox_trap(struct isr_frame *f);
void sandbox_tick(struct isr_frame *f);
void sandbox_stop_request(struct isr_frame *f);

void isr_dispatch(struct isr_frame *frame);

void serial_init(void);
void serial_putc(char c);
int serial_poll(void);

void ps2_init(void);
/* Bounded probe. 1 if the controller answered, 0 if it did not. Safe to
   call once, before sti. A second call returns the first result. */
int ps2_probe(void);
int ps2_present(void);
/* Command byte after a successful probe. Only meaningful when present. */
uint8_t ps2_config(void);
void ps2_drain(void);
void ps2_push_scancode(uint8_t sc);
int ps2_poll_ascii(void);

void idt_init(void);
void irq_init(void);
void pic_eoi(int irq);
void pic_mask_timer(void);

/* Local APIC timer. apic_timer_init calibrates against the PIT (which must
   be ticking) and takes over hal_ticks. Returns 0 on success. */
int apic_timer_init(void);
void apic_eoi(void);
const char *timer_source(void);
uint32_t apic_counts_per_tick(void);

#define VEC_APIC_TIMER 64
#define VEC_APIC_SPURIOUS 0xFF

extern volatile uint64_t timer_ticks;

#endif
