#ifndef LLM_UNIKERNEL_BOOTINFO_H
#define LLM_UNIKERNEL_BOOTINFO_H

#include <stddef.h>
#include <stdint.h>

/* Filled by whichever boot path reached the kernel. The console, the shell,
   and later the module loader read this. They do not parse Multiboot or EFI. */

enum boot_method {
    BOOT_MULTIBOOT2 = 1,
    BOOT_UEFI = 2
};

struct mem_region {
    uint64_t base;
    uint64_t length;
    uint32_t type; /* 1 = usable RAM, other values are firmware-reserved */
};

struct fb_info {
    uint64_t addr;
    uint32_t width;
    uint32_t height;
    uint32_t pitch;
    uint8_t bpp;
    uint8_t red_pos, red_size;
    uint8_t green_pos, green_size;
    uint8_t blue_pos, blue_size;
    uint8_t present;
};

struct boot_module {
    uint64_t start; /* physical */
    uint64_t end;
    char name[64];
    uint64_t virt; /* kernel-filled: virtual address of start, or 0 */
};

_Static_assert(offsetof(struct boot_module, virt) == 80, "boot_module.virt");

/* RAM the boot path still uses or that holds the kernel: the image, the
   Multiboot info, the stub's tables. Modules are listed separately. The page
   allocator never hands out a frame in any of these, or in a module. */
struct mem_range {
    uint64_t base;
    uint64_t length;
    char what[16];
};

#define BOOT_MAX_REGIONS 128
#define BOOT_MAX_MODULES 8
#define BOOT_MAX_RESERVED 8

struct boot_info {
    enum boot_method method;
    struct fb_info fb;
    struct mem_region mem[BOOT_MAX_REGIONS];
    int mem_count;
    struct boot_module modules[BOOT_MAX_MODULES];
    int module_count;
    struct mem_range reserved[BOOT_MAX_RESERVED];
    int reserved_count;
    uint64_t usable_bytes;
};

extern const struct boot_info *g_boot;

#endif
