/* Assemble a listing, run it in the sandbox, and report what happened in
   terms of the source: the App ABI services live here. */

#include "guest.h"

#include "abi.h"
#include "asm.h"
#include "console.h"
#include "hal.h"
#include "mem.h"
#include "sandbox.h"
#include "string.h"

#define CODE_PAGES (GUEST_CODE_MAX / PAGE_SIZE)
#define DATA_PAGES (GUEST_DATA_MAX / PAGE_SIZE)
#define LINE_PAGES 64 /* 21,845 instructions */

static uint64_t service(uint64_t id, const uint64_t a[5], int *stop) {
    switch (id) {
    case ABI_PUTPIXEL:
        console_fill_px((int64_t)a[0], (int64_t)a[1], 1, 1, (uint32_t)a[2]);
        return 0;
    case ABI_FILLRECT:
        console_fill_px((int64_t)a[0], (int64_t)a[1], (int64_t)a[2], (int64_t)a[3], (uint32_t)a[4]);
        return 0;
    case ABI_GETKEY: {
        int c = hal_poll_char();
        return c < 0 ? 0 : (uint64_t)c;
    }
    case ABI_VSYNC:
        sandbox_vsync();
        return 0;
    case ABI_TICKS:
        return hal_ticks();
    case ABI_RAND:
        return sandbox_rand();
    case ABI_FB_WIDTH:
        return console_fb_width();
    case ABI_FB_HEIGHT:
        return console_fb_height();
    case ABI_HALT_GUEST:
        *stop = GUEST_HALT;
        return 0;
    default:
        return (uint64_t)-1;
    }
}

/* Copy source line `n` (1-based) into buf, trimmed. */
void guest_source_line(const char *src, uint32_t n, char *buf, int cap) {
    uint32_t line = 1;
    while (*src && line < n) {
        if (*src++ == '\n') {
            line++;
        }
    }
    while (*src == ' ' || *src == '\t') {
        src++;
    }
    int i = 0;
    while (*src && *src != '\n' && *src != '\r' && i + 1 < cap) {
        buf[i++] = *src++;
    }
    while (i > 0 && (buf[i - 1] == ' ' || buf[i - 1] == '\t')) {
        i--;
    }
    buf[i] = 0;
}

int guest_run(const char *src, struct guest_report *rep) {
    memset(rep, 0, sizeof *rep);
    uint8_t *code = page_alloc(CODE_PAGES);
    uint8_t *data = page_alloc(DATA_PAGES);
    struct asm_line *lines = page_alloc(LINE_PAGES);
    if (!code || !data || !lines) {
        page_free(code, CODE_PAGES);
        page_free(data, DATA_PAGES);
        page_free(lines, LINE_PAGES);
        rep->stage = GUEST_STAGE_MEMORY;
        return -1;
    }
    struct asm_out out;
    memset(&out, 0, sizeof out);
    out.code = code;
    out.code_cap = (uint32_t)GUEST_CODE_MAX;
    out.data = data;
    out.data_cap = (uint32_t)GUEST_DATA_MAX;
    out.lines = lines;
    out.lines_cap = (uint32_t)(LINE_PAGES * PAGE_SIZE / sizeof(struct asm_line));

    int rc = 0;
    if (asm_assemble(src, &out) != 0 || asm_scan_forbidden(&out) != 0) {
        rep->stage = GUEST_STAGE_ASSEMBLE;
        rep->line = (uint32_t)out.err_line;
        memcpy(rep->message, out.err, sizeof rep->message);
        rc = -1;
    } else {
        rep->stage = GUEST_STAGE_RUN;
        rep->code_len = out.code_len;
        rep->data_len = out.data_len;
        struct guest_image img = {code, out.code_len, data, out.data_len, out.entry};
        sandbox_run(&img, service, &rep->result);
        if (rep->result.exit == GUEST_FAULT || rep->result.exit == GUEST_TIMEOUT ||
            rep->result.exit == GUEST_STOPPED) {
            rep->line = asm_line_for(&out, rep->result.rip);
        }
    }
    page_free(code, CODE_PAGES);
    page_free(data, DATA_PAGES);
    page_free(lines, LINE_PAGES);
    return rc;
}

static const char *exit_name(int e) {
    switch (e) {
    case GUEST_HALT:
        return "halted";
    case GUEST_FAULT:
        return "fault";
    case GUEST_TIMEOUT:
        return "timeout";
    case GUEST_STOPPED:
        return "stopped";
    default:
        return "no memory";
    }
}

/* One line, on serial and the console: what happened, in source terms. */
void guest_print_report(const char *name, const char *src, const struct guest_report *rep) {
    char text[96];
    if (rep->stage == GUEST_STAGE_MEMORY) {
        console_set_color(COL_RED);
        kprintf("guest      %s: not enough memory for the assembler buffers\n", name);
        console_set_color(COL_FG);
        return;
    }
    if (rep->stage == GUEST_STAGE_ASSEMBLE) {
        console_set_color(COL_RED);
        kprintf("asm        %s: %s\n", name, rep->message);
        if (rep->line) {
            guest_source_line(src, rep->line, text, sizeof text);
            kprintf("           %s\n", text);
        }
        console_set_color(COL_FG);
        return;
    }
    const struct guest_result *r = &rep->result;
    unsigned long long cs = (unsigned long long)r->ticks; /* hundredths */
    console_set_color(r->exit == GUEST_HALT ? COL_GOOD : COL_RED);
    kprintf("guest      %s: %s after %llu vsyncs, %llu.%02llu s, %u code bytes\n", name,
            exit_name(r->exit), (unsigned long long)r->vsyncs, cs / 100, cs % 100,
            rep->code_len);
    if (r->exit == GUEST_FAULT) {
        kprintf("           vector %s  err 0x%llx  rip 0x%llx", sandbox_vector_name(r->vector),
                (unsigned long long)r->err, (unsigned long long)r->rip);
        if (r->vector == 14) {
            kprintf("  cr2 0x%llx", (unsigned long long)r->cr2);
        }
        console_putc('\n');
    }
    if ((r->exit == GUEST_FAULT || r->exit == GUEST_TIMEOUT) && rep->line) {
        guest_source_line(src, rep->line, text, sizeof text);
        kprintf("           line %u: %s\n", rep->line, text);
    }
    console_set_color(COL_FG);
}

const struct guest_prog *guest_find(const char *name) {
    for (int i = 0; i < guest_prog_count; i++) {
        if (strcmp(guest_progs[i].name, name) == 0) {
            return &guest_progs[i];
        }
    }
    return 0;
}

/* Shell: run a built-in listing. The guest's picture stays on screen until
   a key is pressed, so it can be looked at (and screendumped by the test). */
void guest_command(const char *name) {
    const struct guest_prog *p = guest_find(name);
    if (!p) {
        console_set_color(COL_RED);
        kprintf("no program \"%s\"; try progs\n", name);
        console_set_color(COL_FG);
        return;
    }
    struct guest_report rep;
    console_status("  guest running   esc stops it");
    guest_run(p->src, &rep);
    if (rep.stage == GUEST_STAGE_RUN) {
        const char *m = "guest-exit: press a key\r\n";
        while (*m) {
            hal_serial_putc(*m++);
        }
        console_status("  guest exited   press a key");
        while (hal_poll_char() < 0) {
            __asm__ volatile("hlt");
        }
        console_refresh();
    }
    console_status("  phase 4   no model");
    guest_print_report(p->name, p->src, &rep);
}

void guest_list(void) {
    for (int i = 0; i < guest_prog_count; i++) {
        kprintf("%s", guest_progs[i].name);
        for (int n = (int)strlen(guest_progs[i].name); n < 10; n++) {
            console_putc(' ');
        }
        kprintf(" %s\n", guest_progs[i].about);
    }
}
