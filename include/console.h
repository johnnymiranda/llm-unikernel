#ifndef LLM_UNIKERNEL_CONSOLE_H
#define LLM_UNIKERNEL_CONSOLE_H

#include <stdint.h>

#include "bootinfo.h"

#define COL_BG 0x101218u
#define COL_FG 0xE6E1D4u
#define COL_DIM 0x8B93A7u
#define COL_AMBER 0xF0A202u
#define COL_GOOD 0x7DCEA0u
#define COL_BAR 0x171B26u
#define COL_RED 0xE85D4Cu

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
/* The middle of the status bar, e.g. "phase 4   no model". */
void console_status(const char *text);
void kprintf(const char *fmt, ...);

#endif
