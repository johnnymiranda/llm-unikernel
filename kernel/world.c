/* Phase 10 map. Original geometry, not a WAD. The column guest asks for
   cells; it does not carry this grid. (13, 3) is a door on the north axis
   from the spawn. The sprite is not a cell. */

#include "world.h"

#define MAP_W 16
#define MAP_H 16
/* Cell (13, 8), the open floor just west of the east wall, facing +x.
   One cell east is still open; the wall is the next cell, 1.5 cells from
   the center. Facing +y looks down the long axis of the room. */
#define SPAWN_X 13
#define SPAWN_Y 8

static char map[MAP_H][MAP_W + 1] = {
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

int world_open(int64_t x, int64_t y) {
    if (x < 0 || y < 0 || x >= MAP_W || y >= MAP_H) {
        return 0;
    }
    if (map[y][x] != 'D') {
        return 0;
    }
    map[y][x] = '.';
    return 1;
}

/* East-west patrol on the open row two cells north of the spawn. The ends
   are x = 11.5 and x = 14.5, both empty cells, and neither the east view
   nor the south view can see that segment. A step is 1/512 of a cell, once
   per vsync, so the square covers the center of the north view for several
   seconds. The guest draws, then vsync steps, then keys run, so a shot aims
   one step past the frame on screen. */
#define PATROL_X0 (((int64_t)11 << 16) + 32768)
#define PATROL_X1 (((int64_t)14 << 16) + 32768)
#define PATROL_Y (((int64_t)6 << 16) + 32768)
#define PATROL_STEP 128
#define SPRITE_COLOR 0xA84838u
/* Spawn sits two cells south of the patrol. 1.25 cells is close enough to
   pull the enemy off the row, and far enough that turning in place does not. */
#define CHASE_NEAR 81920
/* Stop one cell short so the billboard stays in front of the camera, and
   1/16 of a cell off the player's x so the square sits on the crosshair. */
#define CHASE_Y_STOP 65536
#define CHASE_X_STOP 4096

static int64_t sprite_x[] = {PATROL_X1};
static int64_t sprite_y[] = {PATROL_Y};
static uint32_t sprite_rgb[] = {SPRITE_COLOR};
static int sprite_dir = -1;
static int64_t player_x;
static int64_t player_y;
static int player_known;

int world_sprite_n(void) {
    return (int)(sizeof sprite_x / sizeof sprite_x[0]);
}

int64_t world_sprite_x(int64_t index) {
    if (index < 0 || index >= world_sprite_n()) {
        return 0;
    }
    return sprite_x[index];
}

int64_t world_sprite_y(int64_t index) {
    if (index < 0 || index >= world_sprite_n()) {
        return 0;
    }
    return sprite_y[index];
}

uint32_t world_sprite_rgb(int64_t index) {
    if (index < 0 || index >= world_sprite_n()) {
        return 0;
    }
    return sprite_rgb[index];
}

int world_sprite_hit(int64_t index) {
    if (index < 0 || index >= world_sprite_n() || sprite_rgb[index] == 0) {
        return 0;
    }
    sprite_rgb[index] = 0;
    return 1;
}

void world_player_at(int64_t x, int64_t y) {
    player_x = x;
    player_y = y;
    player_known = 1;
}

void world_reset_actors(void) {
    sprite_x[0] = PATROL_X1;
    sprite_y[0] = PATROL_Y;
    sprite_dir = -1;
    sprite_rgb[0] = SPRITE_COLOR;
    player_known = 0;
}

static int64_t iabs64(int64_t v) {
    return v < 0 ? -v : v;
}

static int cell_empty(int64_t x, int64_t y) {
    return world_cell(x >> 16, y >> 16) == 0;
}

static void step_toward(int64_t tx, int64_t ty, int64_t x_stop, int64_t y_stop) {
    int64_t dx = tx - sprite_x[0];
    int64_t dy = ty - sprite_y[0];
    int64_t nx = sprite_x[0];
    int64_t ny = sprite_y[0];
    if (iabs64(dx) > x_stop) {
        if (iabs64(dx) <= PATROL_STEP) {
            nx = tx;
        } else {
            nx += dx > 0 ? PATROL_STEP : -PATROL_STEP;
        }
    }
    if (iabs64(dy) > y_stop) {
        if (iabs64(dy) <= PATROL_STEP) {
            ny = ty;
        } else {
            ny += dy > 0 ? PATROL_STEP : -PATROL_STEP;
        }
    }
    if (nx == sprite_x[0] && ny == sprite_y[0]) {
        return;
    }
    if (cell_empty(nx, ny)) {
        sprite_x[0] = nx;
        sprite_y[0] = ny;
        return;
    }
    if (nx != sprite_x[0] && cell_empty(nx, sprite_y[0])) {
        sprite_x[0] = nx;
    } else if (ny != sprite_y[0] && cell_empty(sprite_x[0], ny)) {
        sprite_y[0] = ny;
    }
}

static int player_near(void) {
    if (!player_known || sprite_rgb[0] == 0) {
        return 0;
    }
    return iabs64(player_x - sprite_x[0]) <= CHASE_NEAR && iabs64(player_y - sprite_y[0]) <= CHASE_NEAR;
}

void world_tick(void) {
    if (sprite_rgb[0] == 0) {
        return;
    }
    if (player_near()) {
        step_toward(player_x, player_y, CHASE_X_STOP, CHASE_Y_STOP);
        return;
    }
    if (sprite_y[0] != PATROL_Y) {
        step_toward(sprite_x[0], PATROL_Y, 0, 0);
        return;
    }
    int64_t nx = sprite_x[0] + (int64_t)sprite_dir * PATROL_STEP;
    if (nx < PATROL_X0 || nx > PATROL_X1) {
        sprite_dir = -sprite_dir;
        nx = sprite_x[0] + (int64_t)sprite_dir * PATROL_STEP;
    }
    sprite_x[0] = nx;
}
