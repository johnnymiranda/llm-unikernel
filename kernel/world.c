/* The map the guests read. Original geometry, not a WAD. (13, 3) is a door
   on the north axis from the spawn. The sprite is the enemy: one cell east
   of that axis and two cells north of the spawn, so a north view shows it
   beside the door and a center shot misses it. sprite_hit marks it down. */

#include "world.h"

#include "string.h"

#define MAP_W 16
#define MAP_H 16
/* Cell (13, 8), the open floor just west of the east wall, facing +x.
   One cell east is still open; the wall is the next cell, 1.5 cells from
   the center. Facing +y looks down the long axis of the room. */
#define SPAWN_X 13
#define SPAWN_Y 8
#define SPRITE_N 1

static const char map_init[MAP_H][MAP_W + 1] = {
    "################",
    "#..............#",
    "#..............#",
    "#............D.#",
    "#..............#",
    "#..............#",
    "#..............#",
    "#..............#",
    "#..............#",
    "#..............#",
    "#..D...........#",
    "#..............#",
    "#..............#",
    "#..............#",
    "#..............#",
    "################",
};

static char map[MAP_H][MAP_W + 1];
static int world_ready;
static uint8_t sprite_down[SPRITE_N];

void world_reset(void) {
    memcpy(map, map_init, sizeof map);
    for (int i = 0; i < SPRITE_N; i++) {
        sprite_down[i] = 0;
    }
    world_ready = 1;
}

static void world_ensure(void) {
    if (!world_ready) {
        world_reset();
    }
}

int world_w(void) {
    return MAP_W;
}

int world_h(void) {
    return MAP_H;
}

uint32_t world_cell(int64_t x, int64_t y) {
    world_ensure();
    if (x < 0 || y < 0 || x >= MAP_W || y >= MAP_H) {
        return WORLD_WALL;
    }
    char c = map[y][x];
    if (c == '#') {
        return WORLD_WALL;
    }
    if (c == 'D') {
        return WORLD_DOOR_COLOR | WORLD_DOOR;
    }
    return 0;
}

int64_t world_spawn_x(void) {
    return ((int64_t)SPAWN_X << 16) + 32768;
}

int64_t world_spawn_y(void) {
    return ((int64_t)SPAWN_Y << 16) + 32768;
}

int64_t world_spawn_ang(void) {
    return 0;
}

int world_open(int64_t x, int64_t y) {
    world_ensure();
    if (x < 0 || y < 0 || x >= MAP_W || y >= MAP_H) {
        return 0;
    }
    if (map[y][x] != 'D') {
        return 0;
    }
    map[y][x] = '.';
    return 1;
}

static const int64_t sprite_x[] = {((int64_t)14 << 16) + 32768};
static const int64_t sprite_y[] = {((int64_t)6 << 16) + 32768};

_Static_assert(sizeof sprite_x / sizeof sprite_x[0] == SPRITE_N, "sprite count");
_Static_assert(sizeof sprite_y / sizeof sprite_y[0] == SPRITE_N, "sprite count");

int world_sprite_n(void) {
    return SPRITE_N;
}

int64_t world_sprite_x(int64_t index) {
    if (index < 0 || index >= SPRITE_N) {
        return 0;
    }
    return sprite_x[index];
}

int64_t world_sprite_y(int64_t index) {
    if (index < 0 || index >= SPRITE_N) {
        return 0;
    }
    return sprite_y[index];
}

uint32_t world_sprite_rgb(int64_t index) {
    world_ensure();
    if (index < 0 || index >= SPRITE_N) {
        return 0;
    }
    if (sprite_down[index]) {
        return WORLD_DOWN;
    }
    return WORLD_SPRITE;
}

int world_sprite_hit(int64_t index) {
    world_ensure();
    if (index < 0 || index >= SPRITE_N) {
        return 0;
    }
    if (sprite_down[index]) {
        return 0;
    }
    sprite_down[index] = 1;
    return 1;
}
