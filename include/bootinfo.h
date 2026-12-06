#ifndef LLM_UNIKERNEL_BOOTINFO_H
#define LLM_UNIKERNEL_BOOTINFO_H

#include <stdint.h>

/* Filled by whichever boot path reached the kernel. The console, the shell,
   and later the module loader read this. They do not parse Multiboot or EFI. */

enum boot_method {
    BOOT_MULTIBOOT2 = 1,
    BOOT_UEFI = 2
};

/* How the machine firmware handed us off. GRUB on UEFI is still
   BOOT_MULTIBOOT2; firmware says which firmware GRUB ran under. */
enum firmware_kind {
    FW_BIOS = 1,
    FW_UEFI = 2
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
    uint64_t start;
    uint64_t end;
    char name[64];
};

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
    /* FW_BIOS or FW_UEFI. The native stub is FW_UEFI. GRUB sets this from
       the EFI tags it passes, and leaves FW_BIOS when those tags are absent. */
    uint32_t firmware;
    /* Physical address of an RSDP, or 0 if the loader did not pass one.
       acpi_rsdp_span is the number of bytes at that address when it is a
       copy inside the loader's tables; 0 means the firmware's own RSDP,
       whose length field is authoritative. */
    uint32_t acpi_rsdp_span;
    uint64_t acpi_rsdp;
};

extern const struct boot_info *g_boot;

#endif
