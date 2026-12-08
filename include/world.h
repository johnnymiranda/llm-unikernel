#ifndef LLM_UNIKERNEL_WORLD_H
#define LLM_UNIKERNEL_WORLD_H

#include <stdint.h>

/* The map the kernel owns. Guests read it through the App ABI (map_w,
   map_h, map_cell, spawn_*). A listing does not embed the grid, so a
   later generation can be linked without a copy of the walls.

   map_cell returns 0 for empty. Otherwise the low 24 bits are 0xRRGGBB
   and bit 24 is set when the cell is a door. Out of range is a wall, so
   a ray ends. door_open clears a door cell, after which map_cell returns
   0 there. Sprites are not cells: sprite_n and sprite_x/y/rgb describe
   them. sprite_x and sprite_y change as the enemy patrols. The column
   draws a closed door's color. The door generation opens one. The sprite
   generation draws the billboards. sprite_hit clears a sprite, after which
   sprite_rgb returns 0 and the billboard is not drawn. */

#define WORLD_WALL 0x6A3A28u
#define WORLD_DOOR_COLOR 0x8C5A32u
#define WORLD_DOOR 0x01000000u

int world_w(void);
int world_h(void);
uint32_t world_cell(int64_t x, int64_t y);
/* Player start. x and y are 16.16 cell positions (one cell is 65536).
   Angle is 0..255: 0 faces +x, 64 faces +y. */
int64_t world_spawn_x(void);
int64_t world_spawn_y(void);
int64_t world_spawn_ang(void);
/* 1 if (x, y) was a door and is now empty. */
int world_open(int64_t x, int64_t y);
int world_sprite_n(void);
int64_t world_sprite_x(int64_t index);
int64_t world_sprite_y(int64_t index);
uint32_t world_sprite_rgb(int64_t index);
/* 1 if that sprite was visible and is now clear. */
int world_sprite_hit(int64_t index);
/* The column reports the player each frame. Within 1.25 cells the enemy
   leaves the patrol and walks up to the player. */
void world_player_at(int64_t x, int64_t y);
/* Each guest starts the patrol over, including a sprite a previous run shot. */
void world_reset_actors(void);
/* One patrol step. The guest calls this from vsync, after it has drawn. */
void world_tick(void);

#endif
