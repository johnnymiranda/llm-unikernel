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

/* A missing 8042 reads 0xFF and never clears the input-buffer bit. An EC
   that does exist can take milliseconds, so the wait is long, but the
   absent case returns as soon as the status sticks at 0xFF. */
#define I8042_SPIN 100000

static int probed;
static int present;
static uint8_t cfg_byte;

void ps2_init(void) {
    head = 0;
    tail = 0;
    shift = 0;
    extended = 0;
}

int ps2_present(void) {
    return present;
}

uint8_t ps2_config(void) {
    return cfg_byte;
}

static int status_stuck_ff(void) {
    for (int i = 0; i < 32; i++) {
        if (inb(0x64) != 0xFF) {
            return 0;
        }
        io_wait();
    }
    return 1;
}

static int wait_ibf(void) {
    for (int i = 0; i < I8042_SPIN; i++) {
        uint8_t s = inb(0x64);
        if (s == 0xFF) {
            return -1;
        }
        if ((s & 0x02) == 0) {
            return 0;
        }
        io_wait();
    }
    return -1;
}

static int wait_obf(void) {
    for (int i = 0; i < I8042_SPIN; i++) {
        uint8_t s = inb(0x64);
        if (s == 0xFF) {
            return -1;
        }
        if (s & 0x01) {
            return 0;
        }
        io_wait();
    }
    return -1;
}

static int flush_obf(void) {
    for (int i = 0; i < 16; i++) {
        uint8_t s = inb(0x64);
        if (s == 0xFF) {
            return -1;
        }
        if ((s & 0x01) == 0) {
            return 0;
        }
        (void)inb(0x60);
        io_wait();
    }
    return -1;
}

/* Enable the keyboard port again. Best effort: a timeout here means the
   probe already failed, and leaving the port disabled would be worse. */
static void enable_port(void) {
    if (wait_ibf() != 0) {
        return;
    }
    outb(0x64, 0xAE);
}

int ps2_probe(void) {
    uint8_t cfg;
    uint8_t next;
    int changed;
    if (probed) {
        return present;
    }
    probed = 1;
    present = 0;
    if (status_stuck_ff() || wait_ibf() != 0) {
        return 0;
    }
    /* Hold the keyboard off so a scancode cannot be read as the command byte. */
    outb(0x64, 0xAD);
    if (wait_ibf() != 0 || flush_obf() != 0) {
        enable_port();
        return 0;
    }
    outb(0x64, 0x20);
    if (wait_obf() != 0) {
        enable_port();
        return 0;
    }
    cfg = inb(0x60);
    next = cfg;
    changed = 0;
    if ((next & 0x01) == 0) {
        next |= 0x01; /* IRQ1 */
        changed = 1;
    }
    if (next & 0x10) {
        next = (uint8_t)(next & ~(uint8_t)0x10); /* port 1 clock on */
        changed = 1;
    }
    if (next & 0x02) {
        next = (uint8_t)(next & ~(uint8_t)0x02); /* aux IRQ off */
        changed = 1;
    }
    if ((next & 0x20) == 0) {
        next |= 0x20; /* aux clock off; the touchpad is not this port */
        changed = 1;
    }
    if (next & 0x80) {
        next = (uint8_t)(next & ~(uint8_t)0x80);
        changed = 1;
    }
    if (changed) {
        if (wait_ibf() != 0) {
            enable_port();
            present = 1;
            cfg_byte = cfg;
            return 1;
        }
        outb(0x64, 0x60);
        if (wait_ibf() != 0) {
            enable_port();
            present = 1;
            cfg_byte = cfg;
            return 1;
        }
        outb(0x60, next);
        cfg = next;
    }
    /* 0xAD held the port. Turn it back on before any byte to the keyboard.
       0xF4 only when we had to change the command byte: firmware that
       already left the keyboard scanning is not reset. */
    enable_port();
    if (changed && wait_ibf() == 0) {
        outb(0x60, 0xF4);
        if (wait_obf() == 0) {
            (void)inb(0x60);
        }
    }
    (void)flush_obf();
    present = 1;
    cfg_byte = cfg;
    return 1;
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
