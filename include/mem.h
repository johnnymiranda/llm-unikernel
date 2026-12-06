#ifndef LLM_UNIKERNEL_MEM_H
#define LLM_UNIKERNEL_MEM_H

#include <stdint.h>

#include "bootinfo.h"

#define PAGE_SIZE 4096ull

/* Physical page allocator over the boot memory map. Frames come from usable
   RAM in the identity map (the low 4 GiB, and RAM above that up to
   HAL_MAP_LIMIT), never from the first MiB, the kernel image, a reserved
   range, a module, or the framebuffer. Allocations are contiguous and page
   aligned, so the address is both physical and virtual.

   Boot modules are also mapped at MODULE_WINDOW: a read-only virtual alias
   above the identity map, so the guest window can replace the identity pages
   at 0x40000000 without hiding the weights. That alias is not a free range. */
#define MODULE_WINDOW 0x2000000000ull /* 128 GiB, inside PML4[0], above 64 GiB */
void mem_init(const struct boot_info *info);
void *page_alloc(uint64_t pages);
/* Same, aligned to `align` bytes (a power of two, at least a page). */
void *page_alloc_aligned(uint64_t pages, uint64_t align);
void page_free(void *p, uint64_t pages);

uint64_t mem_free_bytes(void);
uint64_t mem_largest_free(void);
int mem_free_ranges(void);
/* Print the free list and the reserved ranges. */
void mem_dump(void);
/* Allocate, write, check, and free, and check nothing landed on a reserved
   range. Returns 0 and prints one line on success. */
int mem_selftest(void);

#endif
