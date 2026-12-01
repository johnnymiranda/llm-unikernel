#include <stdint.h>

#include "bootinfo.h"
#include "hal.h"
#include "string.h"
#include "x86.h"

void kernel_main(const struct boot_info *info);

static struct boot_info info;

static void copy_name(char *dst, const char *src) {
    size_t i = 0;
    if (!src) {
        dst[0] = 0;
        return;
    }
    while (src[i] && i + 1 < 64) {
        dst[i] = src[i];
        i++;
    }
    dst[i] = 0;
}

static void parse_mb2(uint32_t info_phys) {
    const uint8_t *base = (const uint8_t *)(uintptr_t)info_phys;
    uint32_t total = *(const uint32_t *)base;
    const uint8_t *p = base + 8;
    const uint8_t *end = base + total;

    while (p + 8 <= end) {
        uint32_t type = *(const uint32_t *)p;
        uint32_t size = *(const uint32_t *)(p + 4);
        if (type == 0 || size < 8 || p + size > end) {
            break;
        }

        if (type == 8 && size >= 32) {
            struct fb_info *fb = &info.fb;
            fb->addr = *(const uint64_t *)(p + 8);
            fb->pitch = *(const uint32_t *)(p + 16);
            fb->width = *(const uint32_t *)(p + 20);
            fb->height = *(const uint32_t *)(p + 24);
            fb->bpp = p[28];
            fb->present = 1;
            if (p[29] == 1 && size >= 40) {
                fb->red_pos = p[32];
                fb->red_size = p[33];
                fb->green_pos = p[34];
                fb->green_size = p[35];
                fb->blue_pos = p[36];
                fb->blue_size = p[37];
            } else {
                fb->red_pos = 16;
                fb->red_size = 8;
                fb->green_pos = 8;
                fb->green_size = 8;
                fb->blue_pos = 0;
                fb->blue_size = 8;
            }
        } else if (type == 6 && size >= 16) {
            uint32_t entry_size = *(const uint32_t *)(p + 8);
            const uint8_t *e = p + 16;
            const uint8_t *eend = p + size;
            if (entry_size >= 24) {
                while (e + entry_size <= eend && info.mem_count < BOOT_MAX_REGIONS) {
                    struct mem_region *r = &info.mem[info.mem_count++];
                    r->base = *(const uint64_t *)e;
                    r->length = *(const uint64_t *)(e + 8);
                    r->type = *(const uint32_t *)(e + 16);
                    if (r->type == 1) {
                        info.usable_bytes += r->length;
                    }
                    e += entry_size;
                }
            }
        } else if (type == 3 && size >= 16 && info.module_count < BOOT_MAX_MODULES) {
            struct boot_module *m = &info.modules[info.module_count++];
            m->start = *(const uint32_t *)(p + 8);
            m->end = *(const uint32_t *)(p + 12);
            copy_name(m->name, (const char *)(p + 16));
        }

        p += (size + 7u) & ~7u;
    }
}

void kentry(uint32_t magic, uint32_t info_phys) {
    hal_serial_init();
    memset(&info, 0, sizeof info);
    info.method = BOOT_MULTIBOOT2;

    if (magic != 0x36d76289u) {
        const char *msg = "llm-unikernel: bad multiboot2 magic\r\n";
        while (*msg) {
            hal_serial_putc(*msg++);
        }
        hal_halt();
    }

    parse_mb2(info_phys);

    if (info.fb.present) {
        uint64_t bytes = (uint64_t)info.fb.height * (uint64_t)info.fb.pitch;
        if (info.fb.bpp != 32 || arch_map_physical(info.fb.addr, bytes) != 0) {
            const char *msg = "llm-unikernel: framebuffer unusable\r\n";
            while (*msg) {
                hal_serial_putc(*msg++);
            }
            info.fb.present = 0;
        }
    }

    kernel_main(&info);
    hal_halt();
}
