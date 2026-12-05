/* Phase 10 map. Original geometry, not a WAD. The column guest asks for
   cells; it does not carry this grid. */

#include "world.h"

#define MAP_W 16
#define MAP_H 16
/* Cell (13, 8), the open floor just west of the east wall, facing +x.
   One cell east is still open; the wall is the next cell, 1.5 cells from
   the center. Facing +y looks down the long axis of the room. */
#define SPAWN_X 13
#define SPAWN_Y 8

static const char map[MAP_H][MAP_W + 1] = {
    "################",
    "#..............#",
    "#..............#",
    "#..............#",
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

int world_w(void) {
    return MAP_W;
}

int world_h(void) {
    return MAP_H;
}

uint32_t world_cell(int64_t x, int64_t y) {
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
