#ifndef LLM_UNIKERNEL_CONSOLE_H
#define LLM_UNIKERNEL_CONSOLE_H

#include <stdint.h>

#include "bootinfo.h"

/* Black, bone, gold, and blood red. The bar is the dark stone under them. */
#define COL_BG 0x120E0Cu
#define COL_FG 0xC4B49Au
#define COL_DIM 0x7A6856u
#define COL_AMBER 0xE4C15Au
#define COL_GOOD 0x6E9A3Cu
#define COL_BAR 0x1A120Eu
#define COL_RED 0xB43228u
#define COL_PANEL 0x0C0A08u
/* The right-hand listing while a guest runs. fb_width is the rest. */
#define GUEST_PANEL_W 384

void console_init(const struct boot_info *info);
void console_clear(void);
void console_set_color(uint32_t rgb);
void console_putc(char c);
void console_write(const char *s);
void console_blink(void);
/* Guest drawing: clipped to the framebuffer, color 0xRRGGBB. */
void console_fill_px(int64_t x, int64_t y, int64_t w, int64_t h, uint32_t rgb);
uint32_t console_fb_width(void);
uint32_t console_fb_height(void);
/* Repaint the text grid and status bar over whatever a guest drew. */
void console_refresh(void);
/* Take the right-hand strip for `src` until the next refresh. Guest pixels
   and fb_width stay in the view to the left. */
void console_guest_begin(const char *name, const char *src);
/* The middle of the status bar, e.g. "phase 4   no model". */
void console_status(const char *text);
void kprintf(const char *fmt, ...);

#endif
