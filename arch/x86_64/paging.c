#include "x86.h"

#include "mem.h"

extern uint64_t pml4[512];
extern uint64_t pdpt[512];
extern uint64_t pd[4][512];
/* Four static page directories for whatever needs mapping before the page
   allocator exists (a framebuffer, a module); after that, one page from it
   per further GiB. A bigger static pool would grow the image, and GRUB puts
   a 2 GiB module right after the image. */
#define SPARE_PDS 4
extern uint64_t spare_pd[SPARE_PDS][512];

static int spare_used;

static void reload_cr3(void) {
    uint64_t cr3;
    __asm__ volatile("mov %%cr3, %0" : "=r"(cr3));
    __asm__ volatile("mov %0, %%cr3" : : "r"(cr3) : "memory");
}

static uint64_t *pd_for(uint64_t gb_index) {
    if (gb_index < 4) {
        return pd[gb_index];
    }
    if (pdpt[gb_index] & 1ull) {
        return (uint64_t *)(uintptr_t)(pdpt[gb_index] & ~0xfffull);
    }
    uint64_t *page;
    if (spare_used < SPARE_PDS) {
        page = spare_pd[spare_used++];
    } else {
        page = page_alloc(1);
        if (!page || (uintptr_t)page >= 0x100000000ull) {
            return 0;
        }
    }
    for (int i = 0; i < 512; i++) {
        page[i] = 0;
    }
    pdpt[gb_index] = (uint64_t)(uintptr_t)page | 3ull;
    return page;
}

static int map_physical(uint64_t phys, uint64_t length, uint64_t extra) {
    if (length == 0) {
        return 0;
    }
    uint64_t first = phys & ~0x1fffffull;
    uint64_t last = (phys + length - 1) & ~0x1fffffull;
    int changed = 0;
    for (uint64_t addr = first;; addr += 0x200000ull) {
        uint64_t pml4_i = (addr >> 39) & 0x1ffull;
        uint64_t pdpt_i = (addr >> 30) & 0x1ffull;
        uint64_t pd_i = (addr >> 21) & 0x1ffull;
        if (pml4_i != 0) {
            return -1;
        }
        uint64_t *table = pd_for(pdpt_i);
        if (!table) {
            return -1;
        }
        uint64_t want = addr | 0x83ull | extra;
        if (table[pd_i] != want) {
            table[pd_i] = want;
            changed = 1;
        }
        if (addr == last) {
            break;
        }
    }
    if (changed) {
        reload_cr3();
    }
    return 0;
}

int arch_map_physical(uint64_t phys, uint64_t length) {
    return map_physical(phys, length, 0);
}

int arch_map_uncached(uint64_t phys, uint64_t length) {
    /* PCD|PWT: device registers must not sit in a write-back cache. */
    return map_physical(phys, length, 0x18ull);
}
