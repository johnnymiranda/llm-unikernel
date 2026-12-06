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
/* Set while the right-hand strip shows a guest's listing. */
static int panel_live;
/* 1 when an 0xRRGGBB value is already a framebuffer pixel. */
static int pack_id;

typedef uint32_t __attribute__((may_alias)) pix32;
typedef uint64_t __attribute__((may_alias)) pix64;

static uint32_t view_w(void) {
    if (!fb) {
        return 0;
    }
    if (!panel_live || fb->width < (uint32_t)GUEST_PANEL_W + 320) {
        return fb->width;
    }
    return fb->width - (uint32_t)GUEST_PANEL_W;
}

static uint32_t pack_slow(uint32_t rgb) {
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

static uint32_t pack(uint32_t rgb) {
    if (pack_id) {
        return rgb & 0xFFFFFFu;
    }
    return pack_slow(rgb);
}

/* Rows of one color. A ray column is an 8-wide stripe, and a multiply to
   reach each of those rows costs more than the stores, so that shape writes
   the pixel twice per store and steps by the pitch. */
static void fill_rows(uint8_t *row, uint32_t pitch, uint32_t span, uint32_t rows, uint32_t packed) {
    pix64 pair = (pix64)packed | ((pix64)packed << 32);
    if (span == 8 && ((uintptr_t)row & 7u) == 0 && (pitch & 7u) == 0) {
        for (uint32_t y = 0; y < rows; y++) {
            pix64 *q = (pix64 *)row;
            q[0] = pair;
            q[1] = pair;
            q[2] = pair;
            q[3] = pair;
            row += pitch;
        }
        return;
    }
    for (uint32_t y = 0; y < rows; y++) {
        uint8_t *p = row;
        uint32_t n = span;
        if (((uintptr_t)p & 7u) && n) {
            *(pix32 *)p = packed;
            p += 4;
            n--;
        }
        pix64 *q = (pix64 *)p;
        uint32_t pairs = n >> 1;
        for (uint32_t i = 0; i < pairs; i++) {
            q[i] = pair;
        }
        if (n & 1u) {
            *(pix32 *)(q + pairs) = packed;
        }
        row += pitch;
    }
}

static void fill_box(int64_t x, int64_t y, int64_t w, int64_t h, uint32_t packed, uint32_t max_x) {
    if (!ready || w <= 0 || h <= 0) {
        return;
    }
    int64_t x0 = x < 0 ? 0 : x, y0 = y < 0 ? 0 : y;
    int64_t x1 = x + w, y1 = y + h;
    if (x1 > (int64_t)max_x) {
        x1 = max_x;
    }
    if (y1 > (int64_t)fb->height) {
        y1 = fb->height;
    }
    if (x0 >= x1 || y0 >= y1) {
        return;
    }
    uint8_t *row = fbmem + (uint64_t)y0 * fb->pitch + (uint64_t)x0 * 4u;
    fill_rows(row, fb->pitch, (uint32_t)(x1 - x0), (uint32_t)(y1 - y0), packed);
}

static void putpx(int x, int y, uint32_t packed) {
    if (!ready || x < 0 || y < 0 || (uint32_t)x >= fb->width || (uint32_t)y >= fb->height) {
        return;
    }
    uint8_t *p = fbmem + (uint32_t)y * fb->pitch + (uint32_t)x * 4u;
    *(uint32_t *)p = packed;
}

static void fill_rect(int x, int y, int w, int h, uint32_t packed) {
    if (!ready) {
        return;
    }
    fill_box(x, y, w, h, packed, fb->width);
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
    int bar_w = (int)view_w();
    fill_rect(0, 0, bar_w, 36, packed_bar);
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
    int rx = bar_w - ORIGIN_X - (int)strlen(right) * CELL_W;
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
    if (!ready) {
        return;
    }
    fill_box(x, y, w, h, pack(rgb & 0xFFFFFFu), view_w());
}

uint32_t console_fb_width(void) {
    return ready ? view_w() : 0;
}

uint32_t console_fb_height(void) {
    return ready ? fb->height : 0;
}

static char *put_u(char *p, unsigned v) {
    char tmp[10];
    int n = 0;
    do {
        tmp[n++] = (char)('0' + (v % 10));
        v /= 10;
    } while (v);
    while (n > 0) {
        *p++ = tmp[--n];
    }
    return p;
}

static int is_label_line(const char *s, int len) {
    int i = 0;
    while (i < len && (s[i] == ' ' || s[i] == '\t')) {
        i++;
    }
    if (i >= len) {
        return 0;
    }
    if (s[i] == ';') {
        return 0;
    }
    int j = i;
    while (j < len && s[j] != ' ' && s[j] != '\t') {
        j++;
    }
    if (j > i && s[j - 1] == ':') {
        return 1;
    }
    for (int k = 0; k + 4 < len; k++) {
        if ((k == 0 || s[k - 1] == ' ' || s[k - 1] == '\t') && s[k] == 'e' && s[k + 1] == 'q' &&
            s[k + 2] == 'u' && (s[k + 3] == ' ' || s[k + 3] == '\t')) {
            return 1;
        }
    }
    return 0;
}

static void draw_text(int x, int y, const char *s, int n, uint32_t ink, uint32_t paper) {
    uint32_t pk = pack(ink);
    uint32_t pp = pack(paper);
    for (int i = 0; i < n; i++) {
        unsigned char ch = (unsigned char)s[i];
        if (ch < 32) {
            ch = ' ';
        }
        draw_glyph(x, y, ch, pk, pp);
        x += CELL_W;
    }
}

/* The listing of the program that is running. A long file shows its top
   and a count of how much is below. */
static void draw_listing(const char *name, const char *src) {
    int x0 = (int)view_w();
    int pw = (int)fb->width - x0;
    int ph = (int)fb->height;
    uint32_t paper = COL_PANEL;
    fill_rect(x0, 0, pw, ph, pack(paper));
    fill_rect(x0, 0, 4, ph, pack(COL_RED));
    fill_rect(x0, 0, pw, 28, pack(COL_BAR));
    draw_text(x0 + 12, 6, "ASSEMBLY", 8, COL_RED, COL_BAR);
    int name_n = 0;
    while (name[name_n] && name_n < 24) {
        name_n++;
    }
    if (name_n) {
        int nx = x0 + pw - 8 - name_n * CELL_W;
        if (nx < x0 + 12 + 9 * CELL_W) {
            nx = x0 + 12 + 9 * CELL_W;
        }
        draw_text(nx, 6, name, name_n, COL_AMBER, COL_BAR);
    }
    int cols = (pw - 12) / CELL_W;
    int gutter = 5;
    int text_cols = cols - gutter;
    if (text_cols < 8) {
        return;
    }
    int rows_fit = (ph - 36) / CELL_H;
    if (rows_fit < 1) {
        return;
    }
    int total = 0;
    for (const char *q = src; *q; q++) {
        if (*q == '\n') {
            total++;
        }
    }
    if (src[0] && (total == 0 || src[strlen(src) - 1] != '\n')) {
        total++;
    }
    int body = rows_fit;
    int truncated = total > rows_fit;
    if (truncated) {
        body = rows_fit - 1;
    }
    const char *p = src;
    for (int shown = 0; shown < body && *p; shown++) {
        const char *nl = p;
        while (*nl && *nl != '\n' && *nl != '\r') {
            nl++;
        }
        int len = (int)(nl - p);
        uint32_t ink = COL_FG;
        int sp = 0;
        while (sp < len && (p[sp] == ' ' || p[sp] == '\t')) {
            sp++;
        }
        if (sp < len && p[sp] == ';') {
            ink = COL_DIM;
        } else if (is_label_line(p, len)) {
            ink = COL_AMBER;
        }
        char num[8];
        char *np = num;
        int line_no = shown + 1;
        int width = 4;
        unsigned div = 1000;
        int started = 0;
        for (int d = 0; d < width; d++) {
            int digit = (line_no / (int)div) % 10;
            if (digit || started || d == width - 1) {
                *np++ = (char)('0' + digit);
                started = 1;
            } else {
                *np++ = ' ';
            }
            div /= 10;
        }
        *np = 0;
        int y = 34 + shown * CELL_H;
        draw_text(x0 + 8, y, num, 4, COL_DIM, paper);
        draw_text(x0 + 8 + 4 * CELL_W, y, " ", 1, COL_DIM, paper);
        int n = len < text_cols ? len : text_cols;
        draw_text(x0 + 8 + gutter * CELL_W, y, p, n, ink, paper);
        if (*nl == '\r') {
            nl++;
        }
        p = *nl == '\n' ? nl + 1 : nl;
    }
    if (truncated) {
        char foot[32];
        char *fp = foot;
        fp = put_u(fp, (unsigned)body);
        const char *mid = " of ";
        while (*mid) {
            *fp++ = *mid++;
        }
        fp = put_u(fp, (unsigned)total);
        const char *tail = " lines";
        while (*tail) {
            *fp++ = *tail++;
        }
        *fp = 0;
        int n = (int)(fp - foot);
        if (n > cols) {
            n = cols;
        }
        draw_text(x0 + 8, 34 + body * CELL_H, foot, n, COL_AMBER, paper);
    }
}

void console_guest_begin(const char *name, const char *src) {
    panel_live = 0;
    if (!ready || !src || !name) {
        return;
    }
    if (fb->width < (uint32_t)GUEST_PANEL_W + 320 || fb->height < 200) {
        return;
    }
    panel_live = 1;
    draw_listing(name, src);
}

void console_refresh(void) {
    if (!ready) {
        return;
    }
    panel_live = 0;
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
    pack_id = 0;
    if (pack(0x010203) == 0x010203 && pack(0x80C040) == 0x80C040) {
        pack_id = 1;
    }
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
