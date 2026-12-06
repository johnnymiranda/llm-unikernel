#ifndef LLM_UNIKERNEL_ABI_H
#define LLM_UNIKERNEL_ABI_H

/* The guest's world: where its windows are and which services it may call.
   Shared by the assembler (which resolves `call putpixel`) and the sandbox
   (which maps the windows and serves int 0x80). The ids are stable; the
   training set hard-codes the names. See docs/DESIGN.md, App ABI. */

#define GUEST_CODE_BASE 0x40000000ull
#define GUEST_CODE_MAX 0x100000ull  /* 1 MiB */
/* Identity bytes the sandbox replaces while a guest runs: the first two
   2 MiB pages at GUEST_CODE_BASE. A module that crosses this range is read
   through the module window, not through this alias. */
#define GUEST_ALIAS_BYTES 0x400000ull
#define GUEST_DATA_BASE 0x40100000ull
#define GUEST_DATA_MAX 0x100000ull  /* 1 MiB */
#define GUEST_STACK_BASE 0x40200000ull
#define GUEST_STACK_SIZE 0x10000ull /* 64 KiB, grows down from base + size */
#define GUEST_TRAMP_BASE 0x40300000ull
#define GUEST_TRAMP_SLOT 8          /* mov eax, id; int 0x80; ret */

enum abi_call {
    ABI_PUTPIXEL = 0,
    ABI_FILLRECT = 1,
    ABI_GETKEY = 2,
    ABI_VSYNC = 3,
    ABI_TICKS = 4,
    ABI_RAND = 5,
    ABI_FB_WIDTH = 6,
    ABI_FB_HEIGHT = 7,
    ABI_HALT_GUEST = 8,
    ABI_MAP_W = 9,
    ABI_MAP_H = 10,
    ABI_MAP_CELL = 11,
    ABI_SPAWN_X = 12,
    ABI_SPAWN_Y = 13,
    ABI_SPAWN_ANG = 14,
    ABI_DOOR_OPEN = 15,
    ABI_SPRITE_N = 16,
    ABI_SPRITE_X = 17,
    ABI_SPRITE_Y = 18,
    ABI_SPRITE_RGB = 19,
    ABI_COUNT
};

#define GUEST_TRAMP_ADDR(id) (GUEST_TRAMP_BASE + (unsigned long long)(id) * GUEST_TRAMP_SLOT)

#endif
