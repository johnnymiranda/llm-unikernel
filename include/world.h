#ifndef LLM_UNIKERNEL_WORLD_H
#define LLM_UNIKERNEL_WORLD_H

#include <stdint.h>

/* The map the kernel owns. Guests read it through the App ABI (map_w,
   map_h, map_cell, spawn_*). A listing does not embed the grid, so a
   later generation can be linked without a copy of the walls.

   map_cell returns 0 for empty. Otherwise the low 24 bits are 0xRRGGBB
   and bit 24 is set when the cell is a door. Out of range is a wall, so
   a ray ends. The column generation draws the color and leaves the door
   closed. A later generation tests WORLD_DOOR. */

#define WORLD_WALL 0x6B4F3Au
#define WORLD_DOOR_COLOR 0xC4A15Au
#define WORLD_DOOR 0x01000000u

int world_w(void);
int world_h(void);
uint32_t world_cell(int64_t x, int64_t y);
/* Player start. x and y are 16.16 cell positions (one cell is 65536).
   Angle is 0..255: 0 faces +x, 64 faces +y. */
int64_t world_spawn_x(void);
int64_t world_spawn_y(void);
int64_t world_spawn_ang(void);

#endif
