#ifndef LLM_UNIKERNEL_MEM_H
#define LLM_UNIKERNEL_MEM_H

#include <stdint.h>

#include "bootinfo.h"

#define PAGE_SIZE 4096ull

/* Physical page allocator over the boot memory map. Frames are handed out
   from usable RAM inside the kernel's identity map (below 4 GiB), never from
   the first MiB, the kernel image, the boot path's reserved ranges, a module,
   or the framebuffer. Allocations are contiguous and page aligned, so the
   address is both physical and virtual. */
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
