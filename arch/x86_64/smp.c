/* Application processors. The BSP copies a real-mode trampoline to physical
   0x8000 and sends INIT-SIPI-SIPI. Each AP loads the BSP's CR3 and MTRRs, turns
   on AVX, and waits. A matvec then hands each CPU a contiguous span of rows.
   One CPU, or an AP that never arrives, leaves the caller on the BSP. */

#include "ap_blob.h"
#include "bootinfo.h"
#include "console.h"
#include "hal.h"
#include "mem.h"
#include "string.h"
#include "x86.h"

#define MAX_CPU 16
#define AP_STACK_PAGES 8u
#define TRAMP 0x8000u
#define OFF_CR3 0x20u
#define OFF_STACK 0x28u
#define OFF_ENTRY 0x30u
#define OFF_MAGIC 0x38u
#define TRAMP_MAGIC 0x41505452u

#define MSR_MTRRCAP 0xFEu
#define MSR_MTRR_DEF 0x2FFu
#define MSR_MTRR_BASE0 0x200u

static const uint32_t mtrr_fixed_msr[11] = {0x250, 0x258, 0x259, 0x268, 0x269, 0x26A,
                                            0x26B, 0x26C, 0x26D, 0x26E, 0x26F};

struct mtrr_save {
    int have;
    uint32_t nvar;
    int fixed;
    uint64_t def;
    uint64_t base[16];
    uint64_t mask[16];
    uint64_t fix[11];
};

static struct mtrr_save mtrr;
static uint32_t ncpus = 1;
static uint32_t nap;
static volatile uint32_t ap_up;
static volatile uint32_t boot_slot;
static volatile uint32_t *apic;

struct ap_job {
    void (*fn)(void *, uint32_t, uint32_t);
    void *ctx;
    uint32_t begin[MAX_CPU];
    uint32_t end[MAX_CPU];
    uint32_t seq;
    uint32_t done;
};

static struct ap_job job;

int hal_ncpus(void) {
    return (int)ncpus;
}

static uint64_t rdtsc(void) {
    uint32_t lo, hi;
    __asm__ volatile("rdtsc" : "=a"(lo), "=d"(hi));
    return ((uint64_t)hi << 32) | lo;
}

static void delay_cycles(uint64_t cycles) {
    uint64_t t0 = rdtsc();
    for (uint32_t i = 0; i < 10000000u; i++) {
        __asm__ volatile("pause");
        if (rdtsc() - t0 >= cycles) {
            return;
        }
    }
}

static uint32_t apic_rd(uint32_t reg) {
    return apic[reg / 4];
}

static void apic_wr(uint32_t reg, uint32_t v) {
    apic[reg / 4] = v;
}

static int apic_map(void) {
    uint32_t a, b, c, d;
    cpuid(1, 0, &a, &b, &c, &d);
    if (!(d & (1u << 9))) {
        return -1;
    }
    uint64_t msr = rdmsr(0x1B);
    if (msr & (1ull << 10)) {
        return -1; /* x2APIC MMIO is off; this path sends xAPIC IPIs */
    }
    uint64_t base = msr & 0xFFFFF000ull;
    if (base == 0 || base >= 0x100000000ull) {
        return -1;
    }
    wrmsr(0x1B, msr | (1ull << 11));
    apic = (volatile uint32_t *)(uintptr_t)base;
    apic_wr(0x80, 0);
    apic_wr(0xF0, 0x100 | 0xFFu);
    return 0;
}

static int ipi(uint32_t dest, uint32_t low) {
    for (uint32_t n = 0; n < 1000000u; n++) {
        if ((apic_rd(0x300) & (1u << 12)) == 0) {
            break;
        }
        __asm__ volatile("pause");
    }
    apic_wr(0x310, dest << 24);
    apic_wr(0x300, low & ~(1u << 12));
    for (uint32_t n = 0; n < 1000000u; n++) {
        if ((apic_rd(0x300) & (1u << 12)) == 0) {
            return 0;
        }
        __asm__ volatile("pause");
    }
    return -1;
}

static void mtrr_read(void) {
    uint32_t a, b, c, d;
    cpuid(1, 0, &a, &b, &c, &d);
    if (!(d & (1u << 12))) {
        return;
    }
    uint64_t cap = rdmsr(MSR_MTRRCAP);
    mtrr.nvar = (uint32_t)(cap & 0xFF);
    if (mtrr.nvar > 16) {
        mtrr.nvar = 16;
    }
    mtrr.fixed = (cap & (1ull << 8)) != 0;
    mtrr.def = rdmsr(MSR_MTRR_DEF);
    for (uint32_t i = 0; i < mtrr.nvar; i++) {
        mtrr.base[i] = rdmsr(MSR_MTRR_BASE0 + i * 2);
        mtrr.mask[i] = rdmsr(MSR_MTRR_BASE0 + i * 2 + 1);
    }
    if (mtrr.fixed) {
        for (int i = 0; i < 11; i++) {
            mtrr.fix[i] = rdmsr(mtrr_fixed_msr[i]);
        }
    }
    mtrr.have = 1;
}

static void cache_off(void) {
    uint64_t cr0;
    __asm__ volatile("mov %%cr0, %0" : "=r"(cr0));
    cr0 |= 1ull << 30;
    cr0 &= ~(1ull << 29);
    __asm__ volatile("mov %0, %%cr0" : : "r"(cr0) : "memory");
    __asm__ volatile("wbinvd" ::: "memory");
}

static void cache_on(void) {
    uint64_t cr0;
    __asm__ volatile("wbinvd" ::: "memory");
    __asm__ volatile("mov %%cr0, %0" : "=r"(cr0));
    cr0 &= ~((1ull << 30) | (1ull << 29));
    __asm__ volatile("mov %0, %%cr0" : : "r"(cr0) : "memory");
}

static void tlb_flush(void) {
    uint64_t cr3;
    __asm__ volatile("mov %%cr3, %0" : "=r"(cr3));
    __asm__ volatile("mov %0, %%cr3" : : "r"(cr3) : "memory");
}

/* INIT leaves MTRRs disabled, and a disabled MTRR set means uncached. Copy
   the BSP's ranges or the AP's half of a matvec never hits cache. */
static void mtrr_load(void) {
    if (!mtrr.have) {
        return;
    }
    cache_off();
    tlb_flush();
    wrmsr(MSR_MTRR_DEF, mtrr.def & ~(1ull << 11));
    __asm__ volatile("wbinvd" ::: "memory");
    for (uint32_t i = 0; i < mtrr.nvar; i++) {
        wrmsr(MSR_MTRR_BASE0 + i * 2, mtrr.base[i]);
        wrmsr(MSR_MTRR_BASE0 + i * 2 + 1, mtrr.mask[i]);
    }
    if (mtrr.fixed) {
        for (int i = 0; i < 11; i++) {
            wrmsr(mtrr_fixed_msr[i], mtrr.fix[i]);
        }
    }
    wrmsr(MSR_MTRR_DEF, mtrr.def);
    tlb_flush();
    cache_on();
}

static int checksum(const uint8_t *p, uint32_t n) {
    uint8_t s = 0;
    for (uint32_t i = 0; i < n; i++) {
        s = (uint8_t)(s + p[i]);
    }
    return s == 0;
}

static int sig(const uint8_t *p, char a, char b, char c, char d) {
    return p[0] == a && p[1] == b && p[2] == c && p[3] == d;
}

static const uint8_t *sdt_madt(uint64_t phys, int wide) {
    if (phys < 0x1000 || phys >= 0x100000000ull) {
        return 0;
    }
    const uint8_t *t = (const uint8_t *)(uintptr_t)phys;
    if (!(wide ? sig(t, 'X', 'S', 'D', 'T') : sig(t, 'R', 'S', 'D', 'T'))) {
        return 0;
    }
    uint32_t len = *(const uint32_t *)(t + 4);
    if (len < 36 || len > 0x10000 || phys + len >= 0x100000000ull || !checksum(t, len)) {
        return 0;
    }
    uint32_t step = wide ? 8u : 4u;
    for (uint32_t off = 36; off + step <= len; off += step) {
        uint64_t e = wide ? *(const uint64_t *)(t + off) : *(const uint32_t *)(t + off);
        if (e < 0x1000 || e >= 0x100000000ull) {
            continue;
        }
        const uint8_t *s = (const uint8_t *)(uintptr_t)e;
        uint32_t sl = *(const uint32_t *)(s + 4);
        if (sl < 44 || sl > 0x10000 || e + sl >= 0x100000000ull) {
            continue;
        }
        if (sig(s, 'A', 'P', 'I', 'C') && checksum(s, sl)) {
            return s;
        }
    }
    return 0;
}

static const uint8_t *madt_from_rsdp(const uint8_t *rsdp) {
    if (!rsdp || !sig(rsdp, 'R', 'S', 'D', ' ') || rsdp[4] != 'P' || rsdp[5] != 'T' || rsdp[6] != 'R' ||
        rsdp[7] != ' ') {
        return 0;
    }
    if (!checksum(rsdp, 20)) {
        return 0;
    }
    if (rsdp[15] >= 2) {
        uint32_t len = *(const uint32_t *)(rsdp + 20);
        uint64_t xsdt = *(const uint64_t *)(rsdp + 24);
        if (len >= 36 && len < 4096 && checksum(rsdp, len)) {
            const uint8_t *m = sdt_madt(xsdt, 1);
            if (m) {
                return m;
            }
        }
    }
    return sdt_madt(*(const uint32_t *)(rsdp + 16), 0);
}

static const uint8_t *scan_rsdp(uint64_t start, uint64_t end) {
    if (end > 0x100000ull) {
        end = 0x100000ull;
    }
    start &= ~15ull;
    for (uint64_t p = start; p + 36 <= end; p += 16) {
        const uint8_t *m = madt_from_rsdp((const uint8_t *)(uintptr_t)p);
        if (m) {
            return m;
        }
    }
    return 0;
}

/* The EBDA segment is a 16-bit word at physical 0x40E. A C load of that
   constant is a pointer below 4 KiB, which the compiler rejects as out of
   bounds. The address goes in a register so the load is just a mov. */
static uint16_t bda_ebda_seg(void) {
    uint16_t seg;
    uintptr_t addr = 0x40E;
    __asm__ volatile("movzwl (%1), %k0" : "=r"(seg) : "r"(addr) : "memory");
    return seg;
}

static const uint8_t *find_madt(void) {
    if (g_boot && g_boot->acpi_rsdp) {
        const uint8_t *m = madt_from_rsdp((const uint8_t *)(uintptr_t)g_boot->acpi_rsdp);
        if (m) {
            return m;
        }
    }
    uint32_t ebda = (uint32_t)bda_ebda_seg() << 4;
    if (ebda >= 0x80000 && ebda < 0xA0000) {
        const uint8_t *m = scan_rsdp(ebda, ebda + 1024);
        if (m) {
            return m;
        }
    }
    return scan_rsdp(0xE0000, 0x100000);
}

/* Jumped to, not called. The trampoline leaves RSP 8 below a 16-byte
   alignment, which is what a C function expects on entry. */
static void ap_main(void) {
    __asm__ volatile("cli");
    uint64_t msr = rdmsr(0x1B);
    wrmsr(0x1B, msr | (1ull << 11));
    uint64_t base = msr & 0xFFFFF000ull;
    if (base && base < 0x100000000ull) {
        volatile uint32_t *a = (volatile uint32_t *)(uintptr_t)base;
        a[0x80 / 4] = 0xF0;
        a[0x350 / 4] = 1u << 16;
        a[0x360 / 4] = 1u << 16;
    }
    mtrr_load();
    hal_fpu_init();
    uint32_t slot = boot_slot;
    __atomic_fetch_add(&ap_up, 1, __ATOMIC_RELEASE);
    uint32_t seen = 0;
    for (;;) {
        uint32_t s = __atomic_load_n(&job.seq, __ATOMIC_ACQUIRE);
        if (s == seen) {
            __asm__ volatile("pause");
            continue;
        }
        seen = s;
        job.fn(job.ctx, job.begin[slot], job.end[slot]);
        __atomic_fetch_add(&job.done, 1, __ATOMIC_RELEASE);
    }
}

static int wait_up(uint32_t target) {
    uint64_t t0 = rdtsc();
    for (uint32_t i = 0; i < 20000000u; i++) {
        if (__atomic_load_n(&ap_up, __ATOMIC_ACQUIRE) >= target) {
            return 1;
        }
        __asm__ volatile("pause");
        if (rdtsc() - t0 > 200000000ull) {
            break;
        }
    }
    return __atomic_load_n(&ap_up, __ATOMIC_ACQUIRE) >= target;
}

static int start_ap(uint32_t dest, uint32_t slot) {
    void *stack = page_alloc(AP_STACK_PAGES);
    if (!stack) {
        return -1;
    }
    uint64_t top = (uint64_t)(uintptr_t)stack + (uint64_t)AP_STACK_PAGES * PAGE_SIZE;
    top = (top & ~15ull) - 8;
    uint64_t cr3;
    __asm__ volatile("mov %%cr3, %0" : "=r"(cr3));
    *(volatile uint32_t *)(uintptr_t)(TRAMP + OFF_CR3) = (uint32_t)cr3;
    *(volatile uint64_t *)(uintptr_t)(TRAMP + OFF_STACK) = top;
    *(volatile uint64_t *)(uintptr_t)(TRAMP + OFF_ENTRY) = (uint64_t)(uintptr_t)ap_main;
    boot_slot = slot;
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
    uint32_t before = __atomic_load_n(&ap_up, __ATOMIC_ACQUIRE);
    if (ipi(dest, 0xC500) != 0) {
        return -1;
    }
    delay_cycles(40000000ull);
    ipi(dest, 0x8500);
    delay_cycles(2000000ull);
    if (ipi(dest, 0x600 | (TRAMP >> 12)) != 0) {
        return -1;
    }
    if (wait_up(before + 1)) {
        return 0;
    }
    if (ipi(dest, 0x600 | (TRAMP >> 12)) != 0) {
        return -1;
    }
    return wait_up(before + 1) ? 0 : -1;
}

void hal_smp_init(void) {
    if (apic_map() != 0) {
        kprintf("smp        1 cpu\n");
        return;
    }
    if (ap_blob_len < 0x40 || ap_blob_len > 0x1000) {
        kprintf("smp        1 cpu\n");
        return;
    }
    memcpy((void *)(uintptr_t)TRAMP, ap_blob, ap_blob_len);
    if (*(volatile uint32_t *)(uintptr_t)(TRAMP + OFF_MAGIC) != TRAMP_MAGIC) {
        kprintf("smp        1 cpu\n");
        return;
    }
    mtrr_read();
    uint32_t bsp = (apic_rd(0x20) >> 24) & 0xFFu;
    const uint8_t *madt = find_madt();
    uint8_t ids[MAX_CPU];
    uint32_t nids = 0;
    if (madt) {
        uint32_t len = *(const uint32_t *)(madt + 4);
        const uint8_t *e = madt + 44;
        const uint8_t *end = madt + len;
        while (e + 2 <= end && nids < MAX_CPU) {
            uint8_t type = e[0];
            uint8_t elen = e[1];
            if (elen < 2 || e + elen > end) {
                break;
            }
            if (type == 0 && elen >= 8) {
                uint32_t id = e[3];
                uint32_t flags = *(const uint32_t *)(e + 4);
                if ((flags & 1u) && id != bsp) {
                    ids[nids++] = (uint8_t)id;
                }
            }
            e += elen;
        }
    }
    for (uint32_t i = 0; i < nids && nap < MAX_CPU - 1; i++) {
        if (start_ap(ids[i], nap) == 0) {
            nap++;
        }
    }
    ncpus = nap + 1;
    kprintf("smp        %u cpu%s\n", ncpus, ncpus == 1 ? "" : "s");
}

void llm_parallel(uint32_t rows, void (*fn)(void *, uint32_t, uint32_t), void *ctx) {
    if (nap == 0 || rows < 32) {
        fn(ctx, 0, rows);
        return;
    }
    uint32_t n = nap + 1;
    uint32_t chunk = rows / n;
    if (chunk >= 32) {
        chunk &= ~15u;
    }
    if (chunk == 0 || chunk * nap >= rows) {
        fn(ctx, 0, rows);
        return;
    }
    uint32_t at = 0;
    for (uint32_t i = 0; i < nap; i++) {
        job.begin[i] = at;
        at += chunk;
        job.end[i] = at;
    }
    job.fn = fn;
    job.ctx = ctx;
    __atomic_store_n(&job.done, 0, __ATOMIC_RELAXED);
    __atomic_store_n(&job.seq, job.seq + 1, __ATOMIC_RELEASE);
    fn(ctx, at, rows);
    while (__atomic_load_n(&job.done, __ATOMIC_ACQUIRE) != nap) {
        __asm__ volatile("pause");
    }
}
