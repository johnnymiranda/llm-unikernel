#include "bootinfo.h"
#include "bringup.h"
#include "console.h"
#include "hal.h"
#include "mem.h"
#include "model.h"
#include "string.h"

const struct boot_info *g_boot;

/* scripts/boot_test.py --module-mib builds a module with this name. Every
   4 KiB page starts with the magic, its own page index, and the page count,
   so a truncated, shifted, or partly loaded module fails on the first bad
   page instead of looking fine because the first bytes are right. */
#define TEST_MODULE_NAME "llm-unikernel-test"
#define TEST_MODULE_MAGIC 0x0047504b554d4c4cull /* "LLMUKPG\0" little-endian */
#define TEST_MODULE_PAGE 4096ull

static void module_selftest(const struct boot_module *m) {
    uint64_t bytes = m->end - m->start;
    if (bytes == 0 || bytes % TEST_MODULE_PAGE != 0) {
        console_set_color(COL_RED);
        kprintf("modtest    FAIL size %llu is not a whole number of pages\n",
                (unsigned long long)bytes);
        console_set_color(COL_FG);
        return;
    }
    uint64_t pages = bytes / TEST_MODULE_PAGE;
    /* Modules sit below 4 GiB, inside the boot identity map. */
    const uint8_t *base = (const uint8_t *)(uintptr_t)m->start;
    for (uint64_t p = 0; p < pages; p++) {
        const volatile uint64_t *hdr = (const volatile uint64_t *)(base + p * TEST_MODULE_PAGE);
        if (hdr[0] != TEST_MODULE_MAGIC || hdr[1] != p || hdr[2] != pages) {
            console_set_color(COL_RED);
            kprintf("modtest    FAIL page %llu of %llu: magic 0x%llx index %llu count %llu\n",
                    (unsigned long long)p, (unsigned long long)pages,
                    (unsigned long long)hdr[0], (unsigned long long)hdr[1],
                    (unsigned long long)hdr[2]);
            console_set_color(COL_FG);
            return;
        }
    }
    console_set_color(COL_GOOD);
    kprintf("modtest    ok %llu pages\n", (unsigned long long)pages);
    console_set_color(COL_FG);
}

static void module_report(const struct boot_info *info) {
    for (int i = 0; i < info->module_count; i++) {
        const struct boot_module *m = &info->modules[i];
        uint64_t bytes = m->end - m->start;
        kprintf("module %d   %s  phys 0x%llx-0x%llx  %llu MiB\n", i, m->name,
                (unsigned long long)m->start, (unsigned long long)m->end,
                (unsigned long long)(bytes >> 20));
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

void kernel_main(const struct boot_info *info) {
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
    module_report(info);
    mem_init(info);
    mem_selftest();
    model_init(info);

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

    /* After the 8042 probe, so the block can say whether it answered.
       This is the screen to photograph: there is no UART on the laptop. */
    diag_print();
    if (hal_i8042_present()) {
        console_write("keyboard   ps/2 8042 present, scancode set 1; serial on com1\n");
    } else {
        console_write("keyboard   8042 no response; serial on com1\n");
    }
    model_line();
    console_putc('\n');
    console_set_color(COL_DIM);
    console_write("phases 1-6: assembler, ring-3 sandbox, repair loop, and qwen3 on the cpu.\n");
    console_write("help lists the commands. ask, chat, pong, repair, progs.\n");
    console_set_color(COL_FG);
    console_putc('\n');

    shell();
}
