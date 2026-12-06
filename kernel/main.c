#include "bootinfo.h"
#include "abi.h"
#include "console.h"
#include "hal.h"
#include "mem.h"
#include "model.h"
#include "string.h"

const struct boot_info *g_boot;

/* scripts/boot_test.py --module-mib builds a module with this name. Every
   4 KiB page is:
     u64 magic, u64 index, u64 page count,
     then zeros through offset 4088, then u64 tail = index ^ count ^ TAIL.
   Page 0 also holds, at offsets 24 and 32, the FNV-1a-64 of every page's
   first 24 bytes and last 8, and the FNV-1a-64 of the last page's 4096
   bytes (bytes 24..39 of page 0 hashed as zero). The bytes are read through
   the module's virtual alias, including once with the guest-window identity
   pages covered, so a module that crosses 0x40000000 is not "fine" just
   because its first page was. */
#define TEST_MODULE_NAME "llm-unikernel-test"
#define TEST_MODULE_MAGIC 0x0047504b554d4c4cull /* "LLMUKPG\0" little-endian */
#define TEST_MODULE_PAGE 4096ull
#define TEST_MODULE_TAIL 0xC0FFEEull
#define FNV_OFFSET 14695981039346656037ull
#define FNV_PRIME 1099511628211ull

static uint64_t align_down_2m(uint64_t v) {
    return v & ~0x1fffffull;
}

static uint64_t align_up_2m(uint64_t v) {
    return (v + 0x1fffffull) & ~0x1fffffull;
}

/* Map every module at MODULE_WINDOW, 2 MiB aligned, before any guest window
   exists. The physical pages stay reserved. The virtual range does not. */
static int module_map(struct boot_info *info) {
    uint64_t cursor = MODULE_WINDOW;
    for (int i = 0; i < info->module_count; i++) {
        struct boot_module *m = &info->modules[i];
        uint64_t bytes = m->end - m->start;
        if (bytes == 0 || m->end < m->start) {
            continue;
        }
        uint64_t phys = align_down_2m(m->start);
        uint64_t span = align_up_2m(m->end) - phys;
        if (cursor + span < cursor || cursor + span > 0x8000000000ull) {
            console_set_color(COL_RED);
            kprintf("modtest    FAIL %s does not fit in the module window\n", m->name);
            console_set_color(COL_FG);
            return -1;
        }
        if (hal_map_window(cursor, phys, span) != 0) {
            console_set_color(COL_RED);
            kprintf("modtest    FAIL virtual map failed for %s\n", m->name);
            console_set_color(COL_FG);
            return -1;
        }
        m->virt = cursor + (m->start - phys);
        cursor += span;
    }
    return 0;
}

static uint64_t fnv_byte(uint64_t h, uint8_t b) {
    h ^= b;
    h *= FNV_PRIME;
    return h;
}

static uint64_t fnv_mem(uint64_t h, const volatile uint8_t *p, uint64_t n) {
    for (uint64_t i = 0; i < n; i++) {
        h = fnv_byte(h, p[i]);
    }
    return h;
}

static int page_ok(const volatile uint8_t *page, uint64_t index, uint64_t pages) {
    const volatile uint64_t *w = (const volatile uint64_t *)page;
    uint64_t tail = *(const volatile uint64_t *)(page + 4088);
    return w[0] == TEST_MODULE_MAGIC && w[1] == index && w[2] == pages &&
           tail == (index ^ pages ^ TEST_MODULE_TAIL);
}

/* FNV of the whole last page. Page 0's checksum slots are hashed as zero,
   which is how the writer computed them before storing them there. */
static uint64_t fnv_last_page(const volatile uint8_t *page, int is_page0) {
    uint64_t h = FNV_OFFSET;
    if (!is_page0) {
        return fnv_mem(h, page, TEST_MODULE_PAGE);
    }
    h = fnv_mem(h, page, 24);
    for (int i = 0; i < 16; i++) {
        h = fnv_byte(h, 0);
    }
    return fnv_mem(h, page + 40, TEST_MODULE_PAGE - 40);
}

static void mod_fail(const char *why) {
    console_set_color(COL_RED);
    kprintf("modtest    FAIL %s\n", why);
    console_set_color(COL_FG);
}

static void module_selftest(const struct boot_module *m) {
    uint64_t bytes = m->end - m->start;
    if (bytes == 0 || bytes % TEST_MODULE_PAGE != 0) {
        console_set_color(COL_RED);
        kprintf("modtest    FAIL size %llu is not a whole number of pages\n",
                (unsigned long long)bytes);
        console_set_color(COL_FG);
        return;
    }
    if (m->virt < MODULE_WINDOW) {
        mod_fail("module has no virtual mapping");
        return;
    }
    uint64_t pages = bytes / TEST_MODULE_PAGE;
    const volatile uint8_t *base = (const volatile uint8_t *)(uintptr_t)m->virt;
    const volatile uint64_t *p0 = (const volatile uint64_t *)base;
    uint64_t want_image = p0[3];
    uint64_t want_last = p0[4];
    uint64_t sum = FNV_OFFSET;
    for (uint64_t p = 0; p < pages; p++) {
        const volatile uint8_t *page = base + p * TEST_MODULE_PAGE;
        if (!page_ok(page, p, pages)) {
            const volatile uint64_t *w = (const volatile uint64_t *)page;
            console_set_color(COL_RED);
            kprintf("modtest    FAIL page %llu of %llu: magic 0x%llx index %llu count %llu\n",
                    (unsigned long long)p, (unsigned long long)pages,
                    (unsigned long long)w[0], (unsigned long long)w[1],
                    (unsigned long long)w[2]);
            console_set_color(COL_FG);
            return;
        }
        sum = fnv_mem(sum, page, 24);
        sum = fnv_mem(sum, page + 4088, 8);
    }
    if (sum != want_image) {
        console_set_color(COL_RED);
        kprintf("modtest    FAIL checksum got 0x%llx want 0x%llx\n",
                (unsigned long long)sum, (unsigned long long)want_image);
        console_set_color(COL_FG);
        return;
    }
    const volatile uint8_t *last = base + (pages - 1) * TEST_MODULE_PAGE;
    uint64_t last_sum = fnv_last_page(last, pages == 1);
    if (last_sum != want_last) {
        console_set_color(COL_RED);
        kprintf("modtest    FAIL last page checksum got 0x%llx want 0x%llx\n",
                (unsigned long long)last_sum, (unsigned long long)want_last);
        console_set_color(COL_FG);
        return;
    }

    /* A module page whose physical bytes lie wholly inside the guest alias. */
    uint64_t alias0 = GUEST_CODE_BASE;
    uint64_t alias1 = GUEST_CODE_BASE + GUEST_ALIAS_BYTES;
    int have_overlap = 0;
    uint64_t overlap_index = 0;
    for (uint64_t p = 0; p < pages; p++) {
        uint64_t ps = m->start + p * TEST_MODULE_PAGE;
        uint64_t pe = ps + TEST_MODULE_PAGE;
        if (ps >= alias0 && pe <= alias1) {
            have_overlap = 1;
            overlap_index = p;
            break;
        }
    }

    /* No console I/O while the alias is covered: a fault here is the bug. */
    hal_cover_guest_alias(1);
    int last_bad = fnv_last_page(last, pages == 1) != want_last;
    int overlap_bad = 0;
    if (have_overlap) {
        overlap_bad = !page_ok(base + overlap_index * TEST_MODULE_PAGE, overlap_index, pages);
    }
    hal_cover_guest_alias(0);

    if (last_bad) {
        mod_fail("last page unreadable with the guest alias covered");
        return;
    }
    if (overlap_bad) {
        mod_fail("guest alias hid a module page");
        return;
    }
    console_set_color(COL_GOOD);
    kprintf("modtest    ok %llu pages, checksum 0x%llx, last page %llu\n",
            (unsigned long long)pages, (unsigned long long)sum,
            (unsigned long long)(pages - 1));
    kprintf("modtest    virt 0x%llx, guest alias covered, last page readable%s\n",
            (unsigned long long)m->virt, have_overlap ? ", overlap readable" : "");
    console_set_color(COL_FG);
}

static void module_report(const struct boot_info *info) {
    for (int i = 0; i < info->module_count; i++) {
        const struct boot_module *m = &info->modules[i];
        uint64_t bytes = m->end - m->start;
        kprintf("module %d   %s  phys 0x%llx-0x%llx  virt 0x%llx  %llu MiB\n", i, m->name,
                (unsigned long long)m->start, (unsigned long long)m->end,
                (unsigned long long)m->virt, (unsigned long long)(bytes >> 20));
        if (strcmp(m->name, TEST_MODULE_NAME) == 0) {
            module_selftest(m);
        }
    }
}

void shell(void);

static void cpu_proof(void) {
    uint64_t cr0, cr4, efer;
    uint32_t lo, hi;
    unsigned cs;
    __asm__ volatile("mov %%cr0, %0" : "=r"(cr0));
    __asm__ volatile("mov %%cr4, %0" : "=r"(cr4));
    __asm__ volatile("rdmsr" : "=a"(lo), "=d"(hi) : "c"(0xC0000080u));
    __asm__ volatile("mov %%cs, %0" : "=r"(cs));
    efer = ((uint64_t)hi << 32) | lo;
    console_set_color(COL_GOOD);
    kprintf("cpu        long mode  cs=0x%x  cr0.pg=%u  cr4.pae=%u  efer.lma=%u\n",
            cs,
            (unsigned)((cr0 >> 31) & 1u),
            (unsigned)((cr4 >> 5) & 1u),
            (unsigned)((efer >> 10) & 1u));
    console_set_color(COL_FG);
}

void kernel_main(struct boot_info *info) {
    g_boot = info;
    console_init(info);

    console_set_color(COL_FG);
    console_write("bsp entered 64-bit long mode.\n");
    cpu_proof();

    if (info->method == BOOT_MULTIBOOT2) {
        console_write("boot       multiboot2\n");
    } else if (info->method == BOOT_UEFI) {
        console_write("boot       uefi (native stub)\n");
    } else {
        console_write("boot       other\n");
    }

    if (info->fb.present) {
        kprintf("framebuffer %u x %u x %u  pitch %u  phys 0x%llx\n",
                info->fb.width, info->fb.height, (unsigned)info->fb.bpp,
                info->fb.pitch, (unsigned long long)info->fb.addr);
    } else {
        console_set_color(COL_RED);
        console_write("framebuffer absent\n");
        console_set_color(COL_FG);
    }

    kprintf("memory     %llu MiB usable\n",
            (unsigned long long)(info->usable_bytes / (1024ull * 1024ull)));
    kprintf("modules    %d\n", info->module_count);
    mem_init(info);
    module_map(info);
    module_report(info);
    mem_selftest();
    console_write("keyboard   ps/2 irq 1, scancode set 1; serial on com1\n");
    model_init(info);
    model_line();
    console_putc('\n');
    console_set_color(COL_DIM);
    console_write("phases 1-6: assembler, ring-3 sandbox, repair loop, and qwen3 on the cpu.\n");
    console_write("help lists the commands. ask, chat, pong, repair, progs.\n");
    console_set_color(COL_FG);
    console_putc('\n');

    hal_interrupts_init();
    for (int i = 0; i < 5000000 && hal_ticks() == 0; i++) {
        __asm__ volatile("pause");
    }
    if (hal_ticks() == 0) {
        console_set_color(COL_RED);
        console_write("timer      pit irq0 did not tick\n");
        console_set_color(COL_FG);
    } else {
        kprintf("timer      %s is running at 100 hz\n", hal_timer_name());
    }
    console_putc('\n');

    shell();
}
