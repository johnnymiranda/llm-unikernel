#include "x86.h"

/* Local APIC timer behind hal_ticks. The 8259 stays for IRQ1 (the 8042
   keyboard): firmware leaves LINT0 in ExtINT mode, so PIC interrupts still
   reach the CPU with the APIC software-enabled. Only the timer moves. */

#define APIC_BASE_MSR 0x1B
#define REG_TPR 0x80
#define REG_EOI 0xB0
#define REG_SVR 0xF0
#define REG_LVT_TIMER 0x320
#define REG_INIT_COUNT 0x380
#define REG_CUR_COUNT 0x390
#define REG_DIVIDE 0x3E0

#define LVT_MASKED (1u << 16)
#define LVT_PERIODIC (1u << 17)

static volatile uint32_t *apic;
static uint32_t counts_per_tick;
static const char *source = "pit";

static uint32_t rd(uint32_t reg) {
    return apic[reg / 4];
}

static void wr(uint32_t reg, uint32_t v) {
    apic[reg / 4] = v;
}

void apic_eoi(void) {
    wr(REG_EOI, 0);
}

const char *timer_source(void) {
    return source;
}

uint32_t apic_counts_per_tick(void) {
    return counts_per_tick;
}

static int wait_ticks(uint64_t n) {
    uint64_t start = timer_ticks;
    for (uint64_t spin = 0; timer_ticks - start < n; spin++) {
        if (spin > 2000000000ull) {
            return -1;
        }
        __asm__ volatile("pause");
    }
    return 0;
}

int apic_timer_init(void) {
    uint32_t a, b, c, d;
    cpuid(1, 0, &a, &b, &c, &d);
    if (!(d & (1u << 9))) {
        return -1;
    }
    uint64_t base_msr = rdmsr(APIC_BASE_MSR);
    uint64_t base = base_msr & 0xFFFFF000ull;
    if (base >= 0x100000000ull) {
        return -1; /* outside the identity map */
    }
    wrmsr(APIC_BASE_MSR, base_msr | (1u << 11));
    apic = (volatile uint32_t *)(uintptr_t)base;

    wr(REG_TPR, 0);
    wr(REG_SVR, 0x100 | VEC_APIC_SPURIOUS);
    wr(REG_DIVIDE, 0x3); /* divide by 16 */
    wr(REG_LVT_TIMER, LVT_MASKED | VEC_APIC_TIMER);

    /* Count down from the top across 10 PIT ticks (100 ms). Start on a tick
       edge so the window is whole ticks. */
    if (wait_ticks(1) != 0) {
        return -1;
    }
    wr(REG_INIT_COUNT, 0xFFFFFFFFu);
    if (wait_ticks(10) != 0) {
        wr(REG_INIT_COUNT, 0);
        return -1;
    }
    uint32_t elapsed = 0xFFFFFFFFu - rd(REG_CUR_COUNT);
    wr(REG_INIT_COUNT, 0);
    counts_per_tick = elapsed / 10;
    if (counts_per_tick < 100) {
        return -1;
    }

    __asm__ volatile("cli");
    pic_mask_timer();
    wr(REG_LVT_TIMER, LVT_PERIODIC | VEC_APIC_TIMER);
    wr(REG_INIT_COUNT, counts_per_tick);
    source = "lapic";
    __asm__ volatile("sti");
    return 0;
}
