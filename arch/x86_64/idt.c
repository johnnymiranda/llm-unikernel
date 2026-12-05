#include "hal.h"
#include "x86.h"

_Static_assert(sizeof(struct isr_frame) == 22 * 8, "isr frame size");

struct idt_entry {
    uint16_t off0;
    uint16_t sel;
    uint8_t ist;
    uint8_t type;
    uint16_t off1;
    uint32_t off2;
    uint32_t zero;
} __attribute__((packed));

static struct idt_entry idt[256];

extern void *isr_stub_table[256];

static void set_gate(int vec, void *handler, int dpl) {
    uint64_t off = (uint64_t)handler;
    idt[vec].off0 = (uint16_t)off;
    idt[vec].sel = 0x08;
    idt[vec].ist = 0;
    idt[vec].type = (uint8_t)(0x8E | (dpl << 5));
    idt[vec].off1 = (uint16_t)(off >> 16);
    idt[vec].off2 = (uint32_t)(off >> 32);
    idt[vec].zero = 0;
}

void idt_init(void) {
    for (int i = 0; i < 256; i++) {
        /* Only int 0x80 is callable from ring 3. */
        set_gate(i, isr_stub_table[i], i == 0x80 ? 3 : 0);
    }
    struct {
        uint16_t limit;
        uint64_t base;
    } __attribute__((packed)) idtr = {
        (uint16_t)(sizeof idt - 1),
        (uint64_t)(uintptr_t)idt,
    };
    __asm__ volatile("lidt %0" : : "m"(idtr));
}

static const char *exception_name(uint64_t vec) {
    static const char *names[] = {
        "DE", "DB", "NMI", "BP", "OF", "BR", "UD", "NM",
        "DF", "CSO", "TS", "NP", "SS", "GP", "PF", "15",
        "MF", "AC", "MC", "XF", "VE", "CP", "22", "23",
        "24", "25", "26", "27", "HV", "VC", "SX", "31",
    };
    if (vec < 32) {
        return names[vec];
    }
    return "?";
}

static void hex64(uint64_t v) {
    static const char *digits = "0123456789abcdef";
    for (int i = 15; i >= 0; i--) {
        hal_serial_putc(digits[(v >> (i * 4)) & 0xF]);
    }
}

void isr_dispatch(struct isr_frame *frame) {
    if (frame->vec == VEC_APIC_TIMER) {
        timer_ticks++;
        apic_eoi();
        sandbox_tick(frame);
        return;
    }
    if (frame->vec == 0x80) {
        sandbox_trap(frame);
        return;
    }
    if (frame->vec < 32 && (frame->cs & 3) == 3) {
        sandbox_trap(frame); /* does not return while a guest runs */
    }
    if (frame->vec == VEC_APIC_SPURIOUS) {
        return; /* no EOI for a spurious vector */
    }
    if (frame->vec >= 32 && frame->vec < 48) {
        int irq = (int)frame->vec - 32;
        if (irq == 7) {
            outb(0x20, 0x0B);
            if ((inb(0x20) & 0x80) == 0) {
                return;
            }
        }
        if (irq == 0) {
            timer_ticks++;
            pic_eoi(irq);
            sandbox_tick(frame);
            return;
        }
        if (irq == 1) {
            uint8_t sc = inb(0x60);
            ps2_push_scancode(sc);
            pic_eoi(irq);
            if (sc == 0x01) { /* Esc */
                sandbox_stop_request(frame);
            }
            return;
        }
        pic_eoi(irq);
        return;
    }

    uint64_t cr2 = 0;
    if (frame->vec == 14) {
        __asm__ volatile("mov %%cr2, %0" : "=r"(cr2));
    }
    const char *msg = "\r\nllm-unikernel: exception ";
    while (*msg) {
        hal_serial_putc(*msg++);
    }
    msg = exception_name(frame->vec);
    while (*msg) {
        hal_serial_putc(*msg++);
    }
    msg = " err=";
    while (*msg) {
        hal_serial_putc(*msg++);
    }
    hex64(frame->err);
    msg = " rip=";
    while (*msg) {
        hal_serial_putc(*msg++);
    }
    hex64(frame->rip);
    if (frame->vec == 14) {
        msg = " cr2=";
        while (*msg) {
            hal_serial_putc(*msg++);
        }
        hex64(cr2);
    }
    hal_serial_putc('\r');
    hal_serial_putc('\n');
    hal_halt();
}
