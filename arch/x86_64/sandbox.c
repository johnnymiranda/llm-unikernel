/* Ring-3 sandbox: GDT with user segments and a TSS, the guest window's page
   tables, entry, the int 0x80 gate, faults, and the no-vsync watchdog.

   The window lives in the gigabyte at 0x40000000, which the boot tables
   identity-map with 2 MiB pages. While a guest runs, the first two of those
   PDEs (0x40000000-0x403FFFFF) point at 4 KiB page tables for the guest
   instead; afterwards the identity entries come back. A module that sits
   in those physical frames is not read through this alias: it has its own
   virtual range (MODULE_WINDOW), mapped before any guest exists. Every
   kernel mapping stays supervisor-only:
   U/S is set on the two upper-level entries that lead to the guest tables,
   but the kernel's 2 MiB PDEs never had it, so the guest cannot reach
   kernel memory through the identity map. */

#include "abi.h"
#include "mem.h"
#include "sandbox.h"
#include "string.h"
#include "x86.h"

extern uint64_t pml4[512];
extern uint64_t pdpt[512];
extern uint64_t pd[4][512];

uint64_t sandbox_enter(uint64_t rip, uint64_t rsp, const uint64_t args[3]);
void sandbox_leave(uint64_t code) __attribute__((noreturn));

#define PTE_P (1ull << 0)
#define PTE_W (1ull << 1)
#define PTE_U (1ull << 2)
#define PTE_PS (1ull << 7)
#define PTE_NX (1ull << 63)

#define SEL_KCODE 0x08
#define SEL_KDATA 0x10
#define SEL_UDATA 0x1B
#define SEL_UCODE 0x23
#define SEL_TSS 0x28

#define WATCHDOG_TICKS 200 /* 2 s at 100 Hz without vsync */

struct tss {
    uint32_t reserved0;
    uint64_t rsp0, rsp1, rsp2;
    uint64_t reserved1;
    uint64_t ist[7];
    uint64_t reserved2;
    uint16_t reserved3;
    uint16_t iomap;
} __attribute__((packed));

static uint64_t gdt[7];
static struct tss tss;
static uint8_t trap_stack[16384] __attribute__((aligned(16)));
static int have_nx;

/* State of the running guest. */
static volatile int guest_active;
static volatile uint64_t last_progress;
static guest_service_fn service_fn;
static struct guest_result *result;
static uint64_t start_ticks;
static uint64_t frame_limit;
static uint32_t rng = 0x9E3779B9u;

void gdt_init(void) {
    uint64_t base = (uint64_t)(uintptr_t)&tss;
    uint64_t limit = sizeof tss - 1;
    gdt[0] = 0;
    gdt[1] = 0x00AF9A000000FFFFull; /* kernel code64 */
    gdt[2] = 0x00CF92000000FFFFull; /* kernel data */
    gdt[3] = 0x00CFF2000000FFFFull; /* user data, DPL 3 */
    gdt[4] = 0x00AFFA000000FFFFull; /* user code64, DPL 3 */
    gdt[5] = (limit & 0xFFFF) | ((base & 0xFFFFFF) << 16) | (0x89ull << 40) |
             (((limit >> 16) & 0xF) << 48) | (((base >> 24) & 0xFF) << 56);
    gdt[6] = base >> 32;
    memset(&tss, 0, sizeof tss);
    tss.rsp0 = (uint64_t)(uintptr_t)(trap_stack + sizeof trap_stack);
    tss.iomap = sizeof tss; /* no I/O bitmap: every port faults in ring 3 */

    struct {
        uint16_t limit;
        uint64_t base;
    } __attribute__((packed)) gdtr = {sizeof gdt - 1, (uint64_t)(uintptr_t)gdt};
    __asm__ volatile("lgdt %0" : : "m"(gdtr));
    __asm__ volatile(
        "pushq %0\n"
        "leaq 1f(%%rip), %%rax\n"
        "pushq %%rax\n"
        "lretq\n"
        "1:\n"
        "movw %w1, %%ax\n"
        "movw %%ax, %%ds\n"
        "movw %%ax, %%es\n"
        "movw %%ax, %%ss\n"
        : : "i"(SEL_KCODE), "r"(SEL_KDATA) : "rax", "memory");
    __asm__ volatile("ltr %w0" : : "r"((uint16_t)SEL_TSS));

    /* NX before any guest PTE carries it; SMEP and SMAP when the CPU has
       them, so the kernel neither runs nor touches guest pages by mistake. */
    uint32_t a, b, c, d;
    cpuid(0x80000001u, 0, &a, &b, &c, &d);
    if (d & (1u << 20)) {
        wrmsr(0xC0000080u, rdmsr(0xC0000080u) | (1ull << 11));
        have_nx = 1;
    }
    cpuid(0, 0, &a, &b, &c, &d);
    if (a >= 7) {
        cpuid(7, 0, &a, &b, &c, &d);
        uint64_t cr4;
        __asm__ volatile("mov %%cr4, %0" : "=r"(cr4));
        if (b & (1u << 7)) {
            cr4 |= 1ull << 20;
        }
        if (b & (1u << 20)) {
            cr4 |= 1ull << 21;
        }
        __asm__ volatile("mov %0, %%cr4" : : "r"(cr4));
    }
}

const char *sandbox_vector_name(uint64_t vec) {
    static const char *names[] = {
        "DE", "DB", "NMI", "BP", "OF", "BR", "UD", "NM", "DF", "CSO", "TS", "NP",
        "SS", "GP", "PF", "15", "MF", "AC", "MC", "XF",
    };
    return vec < sizeof names / sizeof names[0] ? names[vec] : "?";
}

static void reload_cr3(void) {
    uint64_t cr3;
    __asm__ volatile("mov %%cr3, %0" : "=r"(cr3));
    __asm__ volatile("mov %0, %%cr3" : : "r"(cr3) : "memory");
}

/* ------------------------------------------------------------ guest pages */

struct guest_mem {
    uint64_t *pt0; /* 0x40000000-0x401FFFFF: code, data */
    uint64_t *pt1; /* 0x40200000-0x403FFFFF: stack, trampolines */
    uint8_t *code, *data, *stack, *tramp;
    uint64_t code_pages, data_pages;
};

static struct guest_mem gm;

#define STACK_PAGES (GUEST_STACK_SIZE / PAGE_SIZE)

static void free_guest(void) {
    if (gm.pt0) page_free(gm.pt0, 1);
    if (gm.pt1) page_free(gm.pt1, 1);
    if (gm.code) page_free(gm.code, gm.code_pages);
    if (gm.data) page_free(gm.data, gm.data_pages);
    if (gm.stack) page_free(gm.stack, STACK_PAGES);
    if (gm.tramp) page_free(gm.tramp, 1);
    memset(&gm, 0, sizeof gm);
}

static int build_guest(const struct guest_image *img) {
    memset(&gm, 0, sizeof gm);
    gm.code_pages = (img->code_len + PAGE_SIZE - 1) / PAGE_SIZE;
    gm.data_pages = (img->data_len + PAGE_SIZE - 1) / PAGE_SIZE;
    if (gm.code_pages == 0) {
        gm.code_pages = 1;
    }
    if (gm.data_pages == 0) {
        gm.data_pages = 1;
    }
    gm.pt0 = page_alloc(1);
    gm.pt1 = page_alloc(1);
    gm.code = page_alloc(gm.code_pages);
    gm.data = page_alloc(gm.data_pages);
    gm.stack = page_alloc(STACK_PAGES);
    gm.tramp = page_alloc(1);
    if (!gm.pt0 || !gm.pt1 || !gm.code || !gm.data || !gm.stack || !gm.tramp) {
        free_guest();
        return -1;
    }
    /* Fill every frame through the kernel's supervisor identity alias. The
       guest's view of these frames is never writable and executable at once. */
    memset(gm.pt0, 0, PAGE_SIZE);
    memset(gm.pt1, 0, PAGE_SIZE);
    memset(gm.code, 0xCC, gm.code_pages * PAGE_SIZE); /* pad: int3 faults */
    memcpy(gm.code, img->code, img->code_len);
    memset(gm.data, 0, gm.data_pages * PAGE_SIZE);
    memcpy(gm.data, img->data, img->data_len);
    memset(gm.stack, 0, STACK_PAGES * PAGE_SIZE);
    memset(gm.tramp, 0xCC, PAGE_SIZE);
    for (int id = 0; id < ABI_COUNT; id++) {
        uint8_t *s = gm.tramp + id * GUEST_TRAMP_SLOT;
        s[0] = 0xB8; /* mov eax, id */
        s[1] = (uint8_t)id;
        s[2] = s[3] = s[4] = 0;
        s[5] = 0xCD; /* int 0x80 */
        s[6] = 0x80;
        s[7] = 0xC3; /* ret */
    }
    uint64_t nx = have_nx ? PTE_NX : 0;
    uint64_t code_i = (GUEST_CODE_BASE >> 12) & 511;
    uint64_t data_i = (GUEST_DATA_BASE >> 12) & 511;
    for (uint64_t i = 0; i < gm.code_pages; i++) {
        gm.pt0[code_i + i] = ((uint64_t)(uintptr_t)gm.code + i * PAGE_SIZE) | PTE_P | PTE_U;
    }
    for (uint64_t i = 0; i < gm.data_pages; i++) {
        gm.pt0[data_i + i] = ((uint64_t)(uintptr_t)gm.data + i * PAGE_SIZE) | PTE_P | PTE_U | PTE_W | nx;
    }
    uint64_t stack_i = (GUEST_STACK_BASE >> 12) & 511;
    for (uint64_t i = 0; i < STACK_PAGES; i++) {
        gm.pt1[stack_i + i] = ((uint64_t)(uintptr_t)gm.stack + i * PAGE_SIZE) | PTE_P | PTE_U | PTE_W | nx;
    }
    gm.pt1[(GUEST_TRAMP_BASE >> 12) & 511] = (uint64_t)(uintptr_t)gm.tramp | PTE_P | PTE_U;
    return 0;
}

static void map_guest(void) {
    pd[1][0] = (uint64_t)(uintptr_t)gm.pt0 | PTE_P | PTE_W | PTE_U;
    pd[1][1] = (uint64_t)(uintptr_t)gm.pt1 | PTE_P | PTE_W | PTE_U;
    pdpt[1] |= PTE_U;
    pml4[0] |= PTE_U;
    reload_cr3();
}

static void unmap_guest(void) {
    pml4[0] &= ~PTE_U;
    pdpt[1] &= ~PTE_U;
    pd[1][0] = 0x40000000ull | PTE_P | PTE_W | PTE_PS;
    pd[1][1] = 0x40200000ull | PTE_P | PTE_W | PTE_PS;
    reload_cr3();
}

/* ------------------------------------------------------------ run */

int sandbox_run(const struct guest_image *img, guest_service_fn service, uint64_t limit,
                struct guest_result *res) {
    memset(res, 0, sizeof *res);
    frame_limit = limit;
    if (build_guest(img) != 0) {
        res->exit = GUEST_NO_MEMORY;
        return -1;
    }
    service_fn = service;
    result = res;
    __asm__ volatile("cli");
    map_guest();
    start_ticks = timer_ticks;
    last_progress = timer_ticks;
    guest_active = 1;
    uint64_t code = sandbox_enter(img->entry, GUEST_STACK_BASE + GUEST_STACK_SIZE, img->args);
    /* Back from sandbox_leave with interrupts off. */
    guest_active = 0;
    unmap_guest();
    __asm__ volatile("sti");
    res->exit = (int)code;
    res->ticks = timer_ticks - start_ticks;
    free_guest();
    return 0;
}

void sandbox_vsync(void) {
    uint64_t t = timer_ticks;
    __asm__ volatile("sti");
    while (timer_ticks == t) {
        __asm__ volatile("hlt");
    }
    __asm__ volatile("cli");
    last_progress = timer_ticks;
    result->vsyncs++;
    if (frame_limit && result->vsyncs >= frame_limit) {
        sandbox_leave(GUEST_FRAMES);
    }
}

/* ------------------------------------------------------------ traps */

/* From isr_dispatch for a trap that came from ring 3 or int 0x80. */
void sandbox_trap(struct isr_frame *f) {
    if (!guest_active) {
        return;
    }
    if (f->vec == 0x80) {
        uint64_t args[5] = {f->rdi, f->rsi, f->rdx, f->rcx, f->r8};
        int stop = -1;
        f->rax = service_fn(f->rax, args, &stop);
        if (stop >= 0) {
            sandbox_leave((uint64_t)stop);
        }
        return;
    }
    result->vector = f->vec;
    result->err = f->err;
    result->rip = f->rip;
    if (f->vec == 14) {
        __asm__ volatile("mov %%cr2, %0" : "=r"(result->cr2));
    }
    sandbox_leave(GUEST_FAULT);
}

/* From the timer interrupt, after EOI. Ends a guest that has not called
   vsync for WATCHDOG_TICKS, but only when the tick landed in ring 3; a
   service in progress is the kernel's time. */
void sandbox_tick(struct isr_frame *f) {
    if (guest_active && (f->cs & 3) == 3 && timer_ticks - last_progress > WATCHDOG_TICKS) {
        result->rip = f->rip;
        sandbox_leave(GUEST_TIMEOUT);
    }
}

/* Esc from the keyboard interrupt ends a guest that is in ring 3. */
void sandbox_stop_request(struct isr_frame *f) {
    if (guest_active && (f->cs & 3) == 3) {
        result->rip = f->rip;
        sandbox_leave(GUEST_STOPPED);
    }
}

uint32_t sandbox_rand(void) {
    rng ^= rng << 13;
    rng ^= rng >> 17;
    rng ^= rng << 5;
    return rng;
}
