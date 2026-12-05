#include <stdarg.h>
#include <stdint.h>

#include "console.h"

static void put_u(unsigned long long v, unsigned base, int hex, int width, char pad) {
    char tmp[32];
    const char *digits = hex ? "0123456789abcdef" : "0123456789";
    int i = 0;
    do {
        tmp[i++] = digits[v % base];
        v /= base;
    } while (v);
    while (width-- > i) {
        console_putc(pad);
    }
    while (i--) {
        console_putc(tmp[i]);
    }
}

void kprintf(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    for (; *fmt; fmt++) {
        if (*fmt != '%') {
            console_putc(*fmt);
            continue;
        }
        fmt++;
        char pad = ' ';
        int width = 0;
        if (*fmt == '0') {
            pad = '0';
            fmt++;
        }
        while (*fmt >= '0' && *fmt <= '9') {
            width = width * 10 + (*fmt++ - '0');
        }
        int lng = 0;
        while (*fmt == 'l') {
            lng++;
            fmt++;
        }
        if (*fmt == '%') {
            console_putc('%');
        } else if (*fmt == 'c') {
            console_putc((char)va_arg(ap, int));
        } else if (*fmt == 's') {
            const char *s = va_arg(ap, const char *);
            console_write(s ? s : "(null)");
        } else if (*fmt == 'd' || *fmt == 'u' || *fmt == 'x' || *fmt == 'p') {
            int hex = (*fmt == 'x' || *fmt == 'p');
            int sign = (*fmt == 'd');
            unsigned long long v;
            if (*fmt == 'p') {
                v = (unsigned long long)(uintptr_t)va_arg(ap, void *);
            } else if (lng >= 2) {
                v = va_arg(ap, unsigned long long);
                if (sign && (long long)v < 0) {
                    console_putc('-');
                    v = 0ull - v;
                }
            } else if (lng == 1) {
                v = va_arg(ap, unsigned long);
            } else if (sign) {
                int s = va_arg(ap, int);
                if (s < 0) {
                    console_putc('-');
                    v = (unsigned)(-s);
                } else {
                    v = (unsigned)s;
                }
                sign = 0;
            } else {
                v = va_arg(ap, unsigned);
            }
            (void)sign;
            put_u(v, hex ? 16u : 10u, hex, width, pad);
        } else if (*fmt) {
            console_putc('%');
            console_putc(*fmt);
        }
    }
    va_end(ap);
}
