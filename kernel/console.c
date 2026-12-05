#include "console.h"
#include "hal.h"
#include "string.h"

#define CON_COLS 160
#define CON_ROWS 48
#define CELL_W 8
#define CELL_H 16
#define ORIGIN_X 20
#define ORIGIN_Y 44

extern const uint8_t font8x8[128][8];

static const struct fb_info *fb;
static uint8_t *fbmem;
static uint32_t fg = COL_FG;
static uint32_t packed_fg;
static uint32_t packed_bg;
static uint32_t packed_bar;
static int cols, rows;
static int col, row;
static int ready;
static char cells[CON_ROWS][CON_COLS];
static uint32_t cell_fg[CON_ROWS][CON_COLS];
static int cursor_phase = -1;
static const char *status_text = "  no model";
/* Cell the blinking cursor bar is painted on, or -1. Output moves col/row
   without repainting that cell, so every write erases the bar first;
   otherwise a newline or backspace leaves a stray bar behind. */
static int cursor_r = -1, cursor_c = -1;

static uint32_t pack(uint32_t rgb) {
    uint32_t r = (rgb >> 16) & 0xFFu;
    uint32_t g = (rgb >> 8) & 0xFFu;
    uint32_t b = rgb & 0xFFu;
    uint8_t rs = fb->red_size ? fb->red_size : 8;
    uint8_t gs = fb->green_size ? fb->green_size : 8;
    uint8_t bs = fb->blue_size ? fb->blue_size : 8;
    uint8_t rp = fb->red_size ? fb->red_pos : 16;
    uint8_t gp = fb->green_size ? fb->green_pos : 8;
    uint8_t bp = fb->blue_size ? fb->blue_pos : 0;
    if (rs < 8) {
        r >>= (8 - rs);
    }
    if (gs < 8) {
        g >>= (8 - gs);
    }
    if (bs < 8) {
        b >>= (8 - bs);
    }
    return (r << rp) | (g << gp) | (b << bp);
}

static void putpx(int x, int y, uint32_t packed) {
    if (!ready || x < 0 || y < 0 || (uint32_t)x >= fb->width || (uint32_t)y >= fb->height) {
        return;
    }
    uint8_t *p = fbmem + (uint32_t)y * fb->pitch + (uint32_t)x * 4u;
    *(uint32_t *)p = packed;
}

static void fill_rect(int x, int y, int w, int h, uint32_t packed) {
    for (int yy = 0; yy < h; yy++) {
        for (int xx = 0; xx < w; xx++) {
            putpx(x + xx, y + yy, packed);
        }
    }
}

static void draw_glyph(int x, int y, unsigned char ch, uint32_t packed_ink, uint32_t packed_paper) {
    const uint8_t *g = font8x8[ch < 128 ? ch : 0];
    for (int r = 0; r < 8; r++) {
        uint8_t bits = g[r];
        for (int c = 0; c < 8; c++) {
            uint32_t color = (bits & (1u << c)) ? packed_ink : packed_paper;
            putpx(x + c, y + r * 2, color);
            putpx(x + c, y + r * 2 + 1, color);
        }
    }
}

static void paint_cell(int r, int c, int cursor) {
    if (r < 0 || c < 0 || r >= rows || c >= cols) {
        return;
    }
    int x = ORIGIN_X + c * CELL_W;
    int y = ORIGIN_Y + r * CELL_H;
    unsigned char ch = (unsigned char)cells[r][c];
    if (ch < 32) {
        ch = ' ';
    }
    uint32_t ink = pack(cell_fg[r][c]);
    draw_glyph(x, y, ch, ink, packed_bg);
    if (cursor) {
        fill_rect(x, y + CELL_H - 3, CELL_W, 3, pack(COL_AMBER));
    }
}

static void cursor_hide(void) {
    if (cursor_r >= 0) {
        paint_cell(cursor_r, cursor_c, 0);
    }
    cursor_r = -1;
    cursor_c = -1;
    cursor_phase = -1;
}

static void paint_status(void) {
    if (!ready) {
        return;
    }
    fill_rect(0, 0, (int)fb->width, 36, packed_bar);
    const char *left = "LLM-UNIKERNEL";
    int x = ORIGIN_X;
    for (int i = 0; left[i]; i++, x += CELL_W) {
        draw_glyph(x, 10, (unsigned char)left[i], pack(COL_AMBER), packed_bar);
    }
    const char *mid = status_text;
    for (int i = 0; mid[i]; i++, x += CELL_W) {
        draw_glyph(x, 10, (unsigned char)mid[i], pack(COL_DIM), packed_bar);
    }
    const char *right = "long mode";
    int rx = (int)fb->width - ORIGIN_X - (int)strlen(right) * CELL_W;
    for (int i = 0; right[i]; i++, rx += CELL_W) {
        draw_glyph(rx, 10, (unsigned char)right[i], pack(COL_GOOD), packed_bar);
    }
}

static void redraw_all(void) {
    for (int r = 0; r < rows; r++) {
        for (int c = 0; c < cols; c++) {
            paint_cell(r, c, 0);
        }
    }
}

static void scroll(void) {
    memmove(cells[0], cells[1], (size_t)(rows - 1) * CON_COLS);
    memmove(cell_fg[0], cell_fg[1], (size_t)(rows - 1) * CON_COLS * sizeof(uint32_t));
    memset(cells[rows - 1], ' ', (size_t)cols);
    for (int c = 0; c < cols; c++) {
        cell_fg[rows - 1][c] = fg;
    }
    row = rows - 1;
    redraw_all();
}

void console_fill_px(int64_t x, int64_t y, int64_t w, int64_t h, uint32_t rgb) {
    if (!ready || w <= 0 || h <= 0) {
        return;
    }
    int64_t x0 = x < 0 ? 0 : x, y0 = y < 0 ? 0 : y;
    int64_t x1 = x + w, y1 = y + h;
    if (x1 > (int64_t)fb->width) {
        x1 = fb->width;
    }
    if (y1 > (int64_t)fb->height) {
        y1 = fb->height;
    }
    if (x0 >= x1 || y0 >= y1) {
        return;
    }
    uint32_t packed = pack(rgb & 0xFFFFFFu);
    for (int64_t yy = y0; yy < y1; yy++) {
        uint32_t *row = (uint32_t *)(fbmem + (uint64_t)yy * fb->pitch);
        for (int64_t xx = x0; xx < x1; xx++) {
            row[xx] = packed;
        }
    }
}

uint32_t console_fb_width(void) {
    return ready ? fb->width : 0;
}

uint32_t console_fb_height(void) {
    return ready ? fb->height : 0;
}

void console_refresh(void) {
    if (!ready) {
        return;
    }
    fill_rect(0, 0, (int)fb->width, (int)fb->height, packed_bg);
    paint_status();
    redraw_all();
    cursor_phase = -1;
    cursor_r = -1;
    cursor_c = -1;
}

void console_status(const char *text) {
    /* 0 restores the resting text (the model line, once one is loaded). */
    static const char *resting = "  no model";
    if (!text) {
        text = resting;
    } else if (text[0] == ' ' && text[1] == ' ' && text[2] == 'q') {
        resting = text;
    }
    status_text = text;
    paint_status();
}

void console_init(const struct boot_info *info) {
    ready = 0;
    col = 0;
    row = 0;
    fg = COL_FG;
    if (!info->fb.present || info->fb.bpp != 32 || info->fb.width < 320 || info->fb.height < 200) {
        return;
    }
    fb = &info->fb;
    fbmem = (uint8_t *)(uintptr_t)fb->addr;
    packed_bg = pack(COL_BG);
    packed_fg = pack(COL_FG);
    packed_bar = pack(COL_BAR);
    cols = (int)(fb->width - ORIGIN_X * 2) / CELL_W;
    rows = (int)(fb->height - ORIGIN_Y - 8) / CELL_H;
    if (cols > CON_COLS) {
        cols = CON_COLS;
    }
    if (rows > CON_ROWS) {
        rows = CON_ROWS;
    }
    if (cols < 40 || rows < 8) {
        return;
    }
    ready = 1;
    console_clear();
}

void console_clear(void) {
    col = 0;
    row = 0;
    cursor_phase = -1;
    cursor_r = -1;
    cursor_c = -1;
    for (int r = 0; r < CON_ROWS; r++) {
        memset(cells[r], ' ', CON_COLS);
        for (int c = 0; c < CON_COLS; c++) {
            cell_fg[r][c] = COL_FG;
        }
    }
    if (!ready) {
        return;
    }
    fill_rect(0, 0, (int)fb->width, (int)fb->height, packed_bg);
    paint_status();
}

void console_set_color(uint32_t rgb) {
    fg = rgb;
    packed_fg = ready ? pack(rgb) : rgb;
}

void console_putc(char c) {
    if (c == '\r') {
        return;
    }
    if (ready) {
        cursor_hide();
    }
    if (c == '\n') {
        hal_serial_putc('\r');
        hal_serial_putc('\n');
        if (!ready) {
            return;
        }
        col = 0;
        row++;
        if (row >= rows) {
            scroll();
        }
        return;
    }
    if (c == '\b') {
        hal_serial_putc('\b');
        hal_serial_putc(' ');
        hal_serial_putc('\b');
        if (!ready) {
            return;
        }
        if (col > 0) {
            col--;
        } else if (row > 0) {
            row--;
            col = cols - 1;
        }
        cells[row][col] = ' ';
        cell_fg[row][col] = fg;
        paint_cell(row, col, 0);
        return;
    }
    hal_serial_putc(c);
    if (!ready) {
        return;
    }
    if (col >= cols) {
        col = 0;
        row++;
        if (row >= rows) {
            scroll();
        }
    }
    cells[row][col] = c;
    cell_fg[row][col] = fg;
    paint_cell(row, col, 0);
    col++;
}

void console_write(const char *s) {
    while (*s) {
        console_putc(*s++);
    }
}

void console_blink(void) {
    if (!ready) {
        return;
    }
    int phase = (int)((hal_ticks() / 30) & 1u);
    if (phase == cursor_phase) {
        return;
    }
    cursor_phase = phase;
    int c = col;
    int r = row;
    if (c >= cols) {
        c = cols - 1;
    }
    paint_cell(r, c, phase == 0);
    cursor_r = r;
    cursor_c = c;
}
