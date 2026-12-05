/* Host driver for kernel/asm.c. Assembles a file and prints, one per line:
     line N <hex>      for every instruction, in source order
     code <hex>        all code bytes
     data <hex>        all data bytes
     entry 0x...
   On error prints "error: line N: ..." to stderr and exits 1.
   --scan also runs the forbidden-encoding scan. */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "asm.h"

static void hex(const unsigned char *b, unsigned n) {
    for (unsigned i = 0; i < n; i++) {
        printf("%02x", b[i]);
    }
}

int main(int argc, char **argv) {
    int scan = 0;
    const char *path = 0;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--scan") == 0) {
            scan = 1;
        } else if (strcmp(argv[i], "--scan-hex") == 0 && i + 1 < argc) {
            /* One instruction's raw bytes through the forbidden scan. */
            static unsigned char b[64];
            struct asm_line l = {0, 0, 1};
            const char *h = argv[++i];
            while (h[0] && h[1] && l.len < sizeof b) {
                unsigned v;
                sscanf(h, "%2x", &v);
                b[l.len++] = (unsigned char)v;
                h += 2;
            }
            struct asm_out o = {0};
            o.code = b;
            o.code_len = l.len;
            o.lines = &l;
            o.nlines = 1;
            if (asm_scan_forbidden(&o) != 0) {
                fprintf(stderr, "error: %s\n", o.err);
                return 1;
            }
            return 0;
        } else {
            path = argv[i];
        }
    }
    if (!path) {
        fprintf(stderr, "usage: asmc [--scan] file.s\n");
        return 2;
    }
    FILE *f = fopen(path, "rb");
    if (!f) {
        perror(path);
        return 2;
    }
    static char src[1 << 22];
    size_t n = fread(src, 1, sizeof src - 1, f);
    fclose(f);
    src[n] = 0;

    static unsigned char code[1 << 20], data[1 << 20];
    static struct asm_line lines[1 << 16];
    struct asm_out out = {0};
    out.code = code;
    out.code_cap = sizeof code;
    out.data = data;
    out.data_cap = sizeof data;
    out.lines = lines;
    out.lines_cap = sizeof lines / sizeof lines[0];

    if (asm_assemble(src, &out) != 0 || (scan && asm_scan_forbidden(&out) != 0)) {
        fprintf(stderr, "error: %s\n", out.err);
        return 1;
    }
    for (unsigned i = 0; i < out.nlines; i++) {
        printf("line %u ", out.lines[i].line);
        hex(code + out.lines[i].off, out.lines[i].len);
        printf("\n");
    }
    printf("code ");
    hex(code, out.code_len);
    printf("\ndata ");
    hex(data, out.data_len);
    printf("\nentry 0x%llx\n", (unsigned long long)out.entry);
    return 0;
}
