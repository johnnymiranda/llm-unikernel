#include "x86.h"

#define KB_CAP 128

static volatile uint8_t ring[KB_CAP];
static volatile uint32_t head;
static volatile uint32_t tail;
static int shift;
static int extended;

/* Scancode set 1, unshifted. Index is the make code. */
static const char map_base[128] = {
    /* 00 */ 0, 27, '1', '2', '3', '4', '5', '6', '7', '8', '9', '0', '-', '=', '\b', '\t',
    /* 10 */ 'q', 'w', 'e', 'r', 't', 'y', 'u', 'i', 'o', 'p', '[', ']', '\n', 0, 'a', 's',
    /* 20 */ 'd', 'f', 'g', 'h', 'j', 'k', 'l', ';', '\'', '`', 0, '\\', 'z', 'x', 'c', 'v',
    /* 30 */ 'b', 'n', 'm', ',', '.', '/', 0, 0, 0, ' ',
};

static const char map_shift[128] = {
    /* 00 */ 0, 27, '!', '@', '#', '$', '%', '^', '&', '*', '(', ')', '_', '+', '\b', '\t',
    /* 10 */ 'Q', 'W', 'E', 'R', 'T', 'Y', 'U', 'I', 'O', 'P', '{', '}', '\n', 0, 'A', 'S',
    /* 20 */ 'D', 'F', 'G', 'H', 'J', 'K', 'L', ':', '"', '~', 0, '|', 'Z', 'X', 'C', 'V',
    /* 30 */ 'B', 'N', 'M', '<', '>', '?', 0, 0, 0, ' ',
};

void ps2_init(void) {
    head = 0;
    tail = 0;
    shift = 0;
    extended = 0;
}

/* Read out whatever the 8042 is holding. IRQ1 is edge-triggered at the 8259,
   and remapping the PIC forgets an edge that already happened, so a byte left
   in the output buffer keeps the line high and the keyboard never interrupts
   again. Call this after the remap and before sti. A missing 8042 reads 0xFF
   and is left alone. */
void ps2_drain(void) {
    for (int i = 0; i < 64; i++) {
        uint8_t status = inb(0x64);
        if (status == 0xFF || (status & 0x01) == 0) {
            return;
        }
        (void)inb(0x60);
    }
}

void ps2_push_scancode(uint8_t sc) {
    uint32_t next = (head + 1u) % KB_CAP;
    if (next == tail) {
        return;
    }
    ring[head] = sc;
    head = next;
}

static int pop_scancode(void) {
    if (tail == head) {
        return -1;
    }
    uint8_t sc = ring[tail];
    tail = (tail + 1u) % KB_CAP;
    return sc;
}

static int translate(int sc) {
    if (sc == 0xE0) {
        extended = 1;
        return -1;
    }
    int ext = extended;
    extended = 0;
    if (ext) {
        return -1;
    }
    if (sc == 0x2A || sc == 0x36) {
        shift = 1;
        return -1;
    }
    if (sc == 0xAA || sc == 0xB6) {
        shift = 0;
        return -1;
    }
    if (sc & 0x80) {
        return -1;
    }
    char c = (shift ? map_shift : map_base)[sc];
    if (c == 0) {
        return -1;
    }
    return (unsigned char)c;
}

int ps2_poll_ascii(void) {
    for (;;) {
        int sc = pop_scancode();
        if (sc < 0) {
            return -1;
        }
        int ascii = translate(sc);
        if (ascii >= 0) {
            return ascii;
        }
    }
}
