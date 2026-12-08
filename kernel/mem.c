#include "mem.h"

#include "console.h"
#include "hal.h"
#include "string.h"

/* Free physical memory as a sorted list of disjoint [base, end) ranges.
   Programs here allocate a few large blocks (the model, the KV cache, guest
   windows), not many small ones, so a range list beats a bitmap: it stays
   short, and a 600 MiB contiguous request is one scan. */

#define MAX_RANGES 256
#define LOW_LIMIT 0x100000ull          /* first MiB: firmware, AP trampoline */
#define HIGH_LIMIT 0x100000000ull      /* end of the boot identity map */
/* RAM above it is mapped here, at boot, up to HAL_MAP_LIMIT: a 1.7B model's
   KV cache and activations do not fit beside it in the low 2-3 GiB. */
static uint64_t mapped_limit = HIGH_LIMIT;

struct range {
    uint64_t base;
    uint64_t end;
};

static struct range free_list[MAX_RANGES];
static int nfree;
static struct range holes[BOOT_MAX_RESERVED + BOOT_MAX_MODULES + 3];
static const char *hole_name[BOOT_MAX_RESERVED + BOOT_MAX_MODULES + 3];
static int nholes;
static int note_store;

static uint64_t align_up(uint64_t v, uint64_t a) {
    return (v + a - 1) & ~(a - 1);
}

static uint64_t align_down(uint64_t v, uint64_t a) {
    return v & ~(a - 1);
}

static void insert_at(int i, uint64_t base, uint64_t end) {
    if (nfree >= MAX_RANGES) {
        return; /* drop it; losing a sliver beats corrupting the list */
    }
    memmove(&free_list[i + 1], &free_list[i], (size_t)(nfree - i) * sizeof free_list[0]);
    free_list[i].base = base;
    free_list[i].end = end;
    nfree++;
}

static void remove_at(int i) {
    memmove(&free_list[i], &free_list[i + 1], (size_t)(nfree - i - 1) * sizeof free_list[0]);
    nfree--;
}

/* Add [base, end) to the free list, merging with neighbours. */
static void add_free(uint64_t base, uint64_t end) {
    if (end <= base) {
        return;
    }
    int i = 0;
    while (i < nfree && free_list[i].base < base) {
        i++;
    }
    if (i > 0 && free_list[i - 1].end == base) {
        free_list[i - 1].end = end;
        if (i < nfree && free_list[i].base == end) {
            free_list[i - 1].end = free_list[i].end;
            remove_at(i);
        }
        return;
    }
    if (i < nfree && free_list[i].base == end) {
        free_list[i].base = base;
        return;
    }
    insert_at(i, base, end);
}

/* Remove [base, end) from the free list wherever it overlaps. */
static void carve(uint64_t base, uint64_t end) {
    for (int i = 0; i < nfree; i++) {
        struct range r = free_list[i];
        if (r.end <= base || r.base >= end) {
            continue;
        }
        if (base <= r.base && end >= r.end) {
            remove_at(i);
            i--;
        } else if (base <= r.base) {
            free_list[i].base = end;
        } else if (end >= r.end) {
            free_list[i].end = base;
        } else {
            free_list[i].end = base;
            insert_at(i + 1, end, r.end);
            i++;
        }
    }
}

static void add_hole(uint64_t base, uint64_t length, const char *name) {
    if (length == 0 || nholes >= (int)(sizeof holes / sizeof holes[0])) {
        return;
    }
    holes[nholes].base = align_down(base, PAGE_SIZE);
    holes[nholes].end = align_up(base + length, PAGE_SIZE);
    hole_name[nholes] = name;
    nholes++;
}

#define MAX_HIGH 16

static int range_covers(uint64_t base, uint64_t length, uint64_t b, uint64_t e) {
    return length != 0 && b < base + length && e > base;
}

/* The notes page has to be ordinary RAM, and not a module, the framebuffer,
   or a range the boot path already reserved. A module that lands here wins. */
static int note_range_usable(const struct boot_info *info) {
    uint64_t b = NOTE_STORE_PHYS;
    uint64_t e = b + NOTE_STORE_BYTES;
    for (int i = 0; i < info->reserved_count; i++) {
        if (range_covers(info->reserved[i].base, info->reserved[i].length, b, e)) {
            return 0;
        }
    }
    for (int i = 0; i < info->module_count; i++) {
        if (range_covers(info->modules[i].start, info->modules[i].end - info->modules[i].start, b, e)) {
            return 0;
        }
    }
    if (info->fb.present &&
        range_covers(info->fb.addr, (uint64_t)info->fb.pitch * info->fb.height, b, e)) {
        return 0;
    }
    for (int i = 0; i < info->mem_count; i++) {
        const struct mem_region *r = &info->mem[i];
        if (r->type == 1 && r->base <= b && r->base + r->length >= e) {
            return 1;
        }
    }
    return 0;
}

void mem_init(const struct boot_info *info) {
    struct range high[MAX_HIGH];
    int nhigh = 0;
    nfree = 0;
    nholes = 0;
    note_store = 0;
    for (int i = 0; i < info->reserved_count; i++) {
        add_hole(info->reserved[i].base, info->reserved[i].length, info->reserved[i].what);
    }
    for (int i = 0; i < info->module_count; i++) {
        add_hole(info->modules[i].start, info->modules[i].end - info->modules[i].start,
                 info->modules[i].name);
    }
    if (info->fb.present) {
        add_hole(info->fb.addr, (uint64_t)info->fb.pitch * info->fb.height, "framebuffer");
    }
    if (nholes < (int)(sizeof holes / sizeof holes[0]) && note_range_usable(info)) {
        add_hole(NOTE_STORE_PHYS, NOTE_STORE_BYTES, "notes");
        note_store = 1;
    }
    for (int i = 0; i < info->mem_count; i++) {
        const struct mem_region *r = &info->mem[i];
        if (r->type != 1) {
            continue;
        }
        uint64_t base = align_up(r->base, PAGE_SIZE);
        uint64_t end = align_down(r->base + r->length, PAGE_SIZE);
        if (base < LOW_LIMIT) {
            base = LOW_LIMIT;
        }
        if (end > HIGH_LIMIT) {
            uint64_t hb = base > HIGH_LIMIT ? base : HIGH_LIMIT;
            uint64_t he = end > HAL_MAP_LIMIT ? HAL_MAP_LIMIT : end;
            if (he > hb && nhigh < MAX_HIGH) {
                high[nhigh].base = hb; /* mapped below, once low pages exist */
                high[nhigh].end = he;
                nhigh++;
            }
            end = HIGH_LIMIT;
        }
        add_free(base, end);
    }
    /* Firmware maps can list a usable range that overlaps a reserved one.
       Carve every non-usable region too, so overlap resolves to reserved. */
    for (int i = 0; i < info->mem_count; i++) {
        const struct mem_region *r = &info->mem[i];
        if (r->type != 1) {
            carve(align_down(r->base, PAGE_SIZE), align_up(r->base + r->length, PAGE_SIZE));
        }
    }
    for (int i = 0; i < nholes; i++) {
        carve(holes[i].base, holes[i].end);
    }
    /* RAM above 4 GiB: its page directories come from the low free list,
       which exists now. */
    for (int i = 0; i < nhigh; i++) {
        if (hal_map_ram(high[i].base, high[i].end - high[i].base) == 0) {
            add_free(high[i].base, high[i].end);
            if (high[i].end > mapped_limit) {
                mapped_limit = high[i].end;
            }
        }
    }
    if (nhigh) {
        /* the same reserved ranges and holes, now that high RAM is listed */
        for (int i = 0; i < info->mem_count; i++) {
            const struct mem_region *r = &info->mem[i];
            if (r->type != 1) {
                carve(align_down(r->base, PAGE_SIZE), align_up(r->base + r->length, PAGE_SIZE));
            }
        }
        for (int i = 0; i < nholes; i++) {
            carve(holes[i].base, holes[i].end);
        }
    }
}

void *page_alloc_aligned(uint64_t pages, uint64_t align) {
    if (pages == 0) {
        return 0;
    }
    if (align < PAGE_SIZE) {
        align = PAGE_SIZE;
    }
    uint64_t bytes = pages * PAGE_SIZE;
    for (int i = 0; i < nfree; i++) {
        uint64_t base = align_up(free_list[i].base, align);
        if (base < free_list[i].end && free_list[i].end - base >= bytes) {
            carve(base, base + bytes);
            return (void *)(uintptr_t)base;
        }
    }
    return 0;
}

void *page_alloc(uint64_t pages) {
    return page_alloc_aligned(pages, PAGE_SIZE);
}

void page_free(void *p, uint64_t pages) {
    if (!p || pages == 0) {
        return;
    }
    uint64_t base = (uint64_t)(uintptr_t)p;
    add_free(base, base + pages * PAGE_SIZE);
}

uint64_t mem_free_bytes(void) {
    uint64_t total = 0;
    for (int i = 0; i < nfree; i++) {
        total += free_list[i].end - free_list[i].base;
    }
    return total;
}

uint64_t mem_largest_free(void) {
    uint64_t best = 0;
    for (int i = 0; i < nfree; i++) {
        if (free_list[i].end - free_list[i].base > best) {
            best = free_list[i].end - free_list[i].base;
        }
    }
    return best;
}

int mem_free_ranges(void) {
    return nfree;
}

void mem_dump(void) {
    for (int i = 0; i < nfree; i++) {
        kprintf("free       0x%09llx-0x%09llx  %llu KiB\n",
                (unsigned long long)free_list[i].base, (unsigned long long)free_list[i].end,
                (unsigned long long)((free_list[i].end - free_list[i].base) >> 10));
    }
    for (int i = 0; i < nholes; i++) {
        kprintf("reserved   0x%09llx-0x%09llx  %s\n",
                (unsigned long long)holes[i].base, (unsigned long long)holes[i].end,
                hole_name[i]);
    }
}

static int overlaps_hole(uint64_t base, uint64_t end) {
    if (base < LOW_LIMIT || end > mapped_limit) {
        return 1;
    }
    for (int i = 0; i < nholes; i++) {
        if (base < holes[i].end && end > holes[i].base) {
            return 1;
        }
    }
    return 0;
}

static int fail(const char *why) {
    console_set_color(COL_RED);
    kprintf("pages      selftest FAIL: %s\n", why);
    console_set_color(COL_FG);
    return -1;
}

int mem_note_store(void) {
    return note_store;
}

int mem_selftest(void) {
    uint64_t before = mem_free_bytes();
    int ranges_before = nfree;
    uint64_t big_pages = 16384; /* 64 MiB */
    if (mem_largest_free() < big_pages * PAGE_SIZE) {
        big_pages = mem_largest_free() / PAGE_SIZE / 2;
    }
    uint8_t *one = page_alloc(1);
    uint8_t *big = page_alloc_aligned(big_pages, 0x200000);
    uint8_t *two = page_alloc(2);
    if (!one || !big || !two) {
        return fail("allocation failed");
    }
    uint64_t a = (uint64_t)(uintptr_t)one;
    uint64_t b = (uint64_t)(uintptr_t)big;
    uint64_t c = (uint64_t)(uintptr_t)two;
    if (b & 0x1fffff) {
        return fail("2 MiB alignment not honoured");
    }
    if (overlaps_hole(a, a + PAGE_SIZE) || overlaps_hole(b, b + big_pages * PAGE_SIZE) ||
        overlaps_hole(c, c + 2 * PAGE_SIZE)) {
        return fail("allocation overlaps a reserved range or module");
    }
    if ((a < b + big_pages * PAGE_SIZE && a + PAGE_SIZE > b) ||
        (c < b + big_pages * PAGE_SIZE && c + 2 * PAGE_SIZE > b) ||
        (a < c + 2 * PAGE_SIZE && a + PAGE_SIZE > c)) {
        return fail("allocations overlap each other");
    }
    /* Touch the first and last word of every MiB of the big block. */
    for (uint64_t off = 0; off < big_pages * PAGE_SIZE; off += 0x100000) {
        *(volatile uint64_t *)(big + off) = b + off;
    }
    for (uint64_t off = 0; off < big_pages * PAGE_SIZE; off += 0x100000) {
        if (*(volatile uint64_t *)(big + off) != b + off) {
            return fail("readback mismatch");
        }
    }
    page_free(two, 2);
    page_free(big, big_pages);
    page_free(one, 1);
    if (mem_free_bytes() != before || nfree != ranges_before) {
        return fail("free list did not return to its starting state");
    }
    console_set_color(COL_GOOD);
    kprintf("pages      %llu MiB free in %d ranges, largest %llu MiB, selftest ok\n",
            (unsigned long long)(before >> 20), nfree,
            (unsigned long long)(mem_largest_free() >> 20));
    console_set_color(COL_FG);
    return 0;
}
