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

int arch_map_physical(uint64_t phys, uint64_t length) {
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
        uint64_t want = addr | 0x83ull;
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

int arch_map_window(uint64_t virt, uint64_t phys, uint64_t length) {
    if (length == 0) {
        return 0;
    }
    if ((virt | phys | length) & 0x1fffffull) {
        return -1;
    }
    int changed = 0;
    int rc = 0;
    uint64_t pages = length >> 21;
    for (uint64_t i = 0; i < pages; i++) {
        uint64_t v = virt + (i << 21);
        uint64_t p = phys + (i << 21);
        uint64_t pml4_i = (v >> 39) & 0x1ffull;
        uint64_t pdpt_i = (v >> 30) & 0x1ffull;
        uint64_t pd_i = (v >> 21) & 0x1ffull;
        if (pml4_i != 0) {
            rc = -1;
            break;
        }
        uint64_t *table = pd_for(pdpt_i);
        if (!table) {
            rc = -1;
            break;
        }
        /* Present, 2 MiB, read-only, supervisor. Bits 0 and 7 sit below the
           2 MiB alignment, so they do not alias the physical address. */
        uint64_t want = p | 0x81ull;
        if ((table[pd_i] & 1ull) && table[pd_i] != want) {
            rc = -1;
            break;
        }
        if (table[pd_i] != want) {
            table[pd_i] = want;
            changed = 1;
        }
    }
    if (changed) {
        reload_cr3();
    }
    return rc;
}

/* The two PDEs the sandbox swaps for a guest. Saved so a boot self-test can
   cover them and put the identity entries back before any guest exists. */
static uint64_t alias_save[2];
static int alias_covered;

void arch_cover_guest_alias(int cover) {
    if (cover) {
        if (alias_covered) {
            return;
        }
        alias_save[0] = pd[1][0];
        alias_save[1] = pd[1][1];
        pd[1][0] = 0;
        pd[1][1] = 0;
        alias_covered = 1;
    } else {
        if (!alias_covered) {
            return;
        }
        pd[1][0] = alias_save[0];
        pd[1][1] = alias_save[1];
        alias_covered = 0;
    }
    reload_cr3();
}
