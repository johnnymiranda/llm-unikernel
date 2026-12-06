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

int hal_fpu_init(void) {
    uint32_t a, b, c, d;
    uint64_t cr0, cr4;
    __asm__ volatile("mov %%cr0, %0" : "=r"(cr0));
    cr0 &= ~(1ull << 2); /* EM: no x87 emulation */
    cr0 |= 1ull << 1;    /* MP */
    __asm__ volatile("mov %0, %%cr0" : : "r"(cr0));
    __asm__ volatile("mov %%cr4, %0" : "=r"(cr4));
    cr4 |= (1ull << 9) | (1ull << 10); /* OSFXSR, OSXMMEXCPT */
    cpuid(1, 0, &a, &b, &c, &d);
    int have_xsave = (c >> 26) & 1, have_avx = (c >> 28) & 1, have_fma = (c >> 12) & 1;
    if (have_xsave) {
        cr4 |= 1ull << 18; /* OSXSAVE */
    }
    __asm__ volatile("mov %0, %%cr4" : : "r"(cr4));
    __asm__ volatile("fninit");
    int flags = HAL_FPU_SSE;
    if (have_xsave && have_avx) {
        /* XCR0 = x87 | SSE | AVX */
        __asm__ volatile("xsetbv" : : "c"(0), "a"(7u), "d"(0u));
        cpuid(0, 0, &a, &b, &c, &d);
        if (a >= 7) {
            cpuid(7, 0, &a, &b, &c, &d);
            if (((b >> 5) & 1) && have_fma) {
                flags |= HAL_FPU_AVX2_FMA;
            }
        }
    }
    return flags;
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

int hal_map_ram(uint64_t base, uint64_t length) {
    if (base + length > HAL_MAP_LIMIT) {
        return -1;
    }
    return arch_map_physical(base, length);
}

int hal_map_window(uint64_t virt, uint64_t phys, uint64_t length) {
    if (virt < HAL_MAP_LIMIT) {
        return -1; /* would cover the identity map */
    }
    return arch_map_window(virt, phys, length);
}

void hal_cover_guest_alias(int cover) {
    arch_cover_guest_alias(cover);
}
