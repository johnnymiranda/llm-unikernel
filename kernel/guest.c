/* Assemble a listing, run it in the sandbox, and report what happened in
   terms of the source: the App ABI services live here. */

#include "guest.h"

#include "abi.h"
#include "asm.h"
#include "console.h"
#include "hal.h"
#include "mem.h"
#include "repair.h"
#include "sandbox.h"
#include "string.h"
#include "world.h"

#define CODE_PAGES (GUEST_CODE_MAX / PAGE_SIZE)
#define DATA_PAGES (GUEST_DATA_MAX / PAGE_SIZE)
#define LINE_PAGES 64 /* 21,845 instructions */

static struct guest_result *current;
static uint64_t fill_rects;

static uint64_t service(uint64_t id, const uint64_t a[5], int *stop) {
    switch (id) {
    case ABI_PUTPIXEL:
        console_fill_px((int64_t)a[0], (int64_t)a[1], 1, 1, (uint32_t)a[2]);
        return 0;
    case ABI_FILLRECT:
        fill_rects++;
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
        current->ret = a[0]; /* halt_guest(result): rdi is the return value */
        *stop = GUEST_HALT;
        return 0;
    case ABI_MAP_W:
        return (uint64_t)world_w();
    case ABI_MAP_H:
        return (uint64_t)world_h();
    case ABI_MAP_CELL:
        return world_cell((int64_t)a[0], (int64_t)a[1]);
    case ABI_SPAWN_X:
        return (uint64_t)world_spawn_x();
    case ABI_SPAWN_Y:
        return (uint64_t)world_spawn_y();
    case ABI_SPAWN_ANG:
        return (uint64_t)world_spawn_ang();
    case ABI_DOOR_OPEN:
        return (uint64_t)world_open((int64_t)a[0], (int64_t)a[1]);
    case ABI_SPRITE_N:
        return (uint64_t)world_sprite_n();
    case ABI_SPRITE_X:
        return (uint64_t)world_sprite_x((int64_t)a[0]);
    case ABI_SPRITE_Y:
        return (uint64_t)world_sprite_y((int64_t)a[0]);
    case ABI_SPRITE_RGB:
        return world_sprite_rgb((int64_t)a[0]);
    case ABI_SPRITE_HIT:
        return (uint64_t)world_sprite_hit((int64_t)a[0]);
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
    return guest_run_limited(src, 0, rep);
}

int guest_run_limited(const char *src, uint64_t frames, struct guest_report *rep) {
    static const uint64_t none[3];
    return guest_run_args(src, none, frames, rep);
}

int guest_run_args(const char *src, const uint64_t args[3], uint64_t frames,
                   struct guest_report *rep) {
    memset(rep, 0, sizeof *rep);
    fill_rects = 0;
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
        struct guest_image img = {code, out.code_len, data, out.data_len, out.entry,
                                  {args[0], args[1], args[2]}};
        current = &rep->result;
        sandbox_run(&img, service, frames, &rep->result);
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
    case GUEST_FRAMES:
        return "ran its frames";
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
    kprintf("guest      %s: %s after %llu vsyncs, %llu.%02llu s, %u code bytes, %llu fills\n",
            name, exit_name(r->exit), (unsigned long long)r->vsyncs, cs / 100, cs % 100,
            rep->code_len, (unsigned long long)fill_rects);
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

/* Program "user": a listing loaded over the console (the host harness's
   way in). */
#define USER_PAGES 16
static char *user_src;
static char user_about[96];
static struct guest_prog user_prog = {"user", user_about, 0};

static void str_copy_about(char *dst, const char *src, int cap) {
    const char *line = src;
    dst[0] = 0;
    while (*line) {
        if (*line == ';') {
            line++;
            while (*line == ' ') {
                line++;
            }
            int i = 0;
            while (line[i] && line[i] != '\n' && i + 1 < cap) {
                dst[i] = line[i];
                i++;
            }
            dst[i] = 0;
            return;
        }
        while (*line && *line != '\n') {
            line++;
        }
        if (*line) {
            line++;
        }
    }
}

int guest_load_user(void) {
    if (!user_src) {
        user_src = page_alloc(USER_PAGES);
        if (!user_src) {
            return -1;
        }
    }
    uint32_t cap = (uint32_t)(USER_PAGES * PAGE_SIZE), len = 0, line_start = 0;
    int lines = 0, skip_lf = 1; /* the shell ate the command's \r; skip its \n */
    for (;;) {
        int c = hal_poll_char();
        if (c < 0) {
            __asm__ volatile("pause");
            continue;
        }
        if (c == '\n' && skip_lf) {
            skip_lf = 0;
            continue;
        }
        skip_lf = (c == '\r');
        if (c == '\r' || c == '\n') {
            user_src[len] = 0;
            if (strcmp(user_src + line_start, ".end") == 0) {
                user_src[line_start] = 0;
                break;
            }
            if (len + 1 < cap) {
                user_src[len++] = '\n';
            }
            line_start = len;
            lines++;
            continue;
        }
        if (len + 1 < cap) {
            user_src[len++] = (char)c;
        }
    }
    user_prog.src = user_src;
    /* Its description, like an embedded listing's: the first comment line. */
    str_copy_about(user_about, user_src, sizeof user_about);
    return lines;
}

const struct guest_prog *guest_find(const char *name) {
    if (user_prog.src && strcmp(name, "user") == 0) {
        return &user_prog;
    }
    for (int i = 0; i < guest_prog_count; i++) {
        if (strcmp(guest_progs[i].name, name) == 0) {
            return &guest_progs[i];
        }
    }
    return 0;
}

/* Phase 10 and 11 generations, in link order. The column owns `start`
   and calls more_keys and draw_sprites. The door owns more_keys and
   jumps to shot_key. The shot owns that. The map and the sprites are
   not listings; the kernel owns them. */
static const char *const ray_parts[] = {"ray_column", "ray_door", "ray_sprite", "ray_shot"};
#define RAY_PAGES 16

static char *link_parts(const char *const *names, int n, uint64_t pages) {
    char *buf = page_alloc(pages);
    if (!buf) {
        return 0;
    }
    uint32_t cap = (uint32_t)(pages * PAGE_SIZE);
    uint32_t len = 0;
    for (int i = 0; i < n; i++) {
        const struct guest_prog *p = guest_find(names[i]);
        if (!p) {
            page_free(buf, pages);
            return 0;
        }
        size_t sl = strlen(p->src);
        if (len + sl + 2 >= cap) {
            page_free(buf, pages);
            return 0;
        }
        memcpy(buf + len, p->src, sl);
        len += (uint32_t)sl;
        if (len == 0 || buf[len - 1] != '\n') {
            buf[len++] = '\n';
        }
    }
    buf[len] = 0;
    return buf;
}

/* Shell: run a built-in listing. The guest's picture stays on screen until
   a key is pressed, so it can be looked at (and screendumped by the test).
   frames == 0 runs until halt, fault, timeout, or Esc. A non-zero cap ends
   the guest with "ran its frames" at that many vsyncs, which is run_ok.
   `ray` is the linked program, not a single guest file. */
static void guest_command_capped(const char *name, uint64_t frames) {
    const struct guest_prog *p = 0;
    char *linked = 0;
    const char *src;
    if (strcmp(name, "ray") == 0) {
        /* Each run starts the level over: doors shut, the enemy up. */
        world_reset();
        linked = link_parts(ray_parts, (int)(sizeof ray_parts / sizeof ray_parts[0]), RAY_PAGES);
        if (!linked) {
            console_set_color(COL_RED);
            kprintf("ray        link failed\n");
            console_set_color(COL_FG);
            return;
        }
        src = linked;
    } else {
        p = guest_find(name);
        if (!p) {
            console_set_color(COL_RED);
            kprintf("no program \"%s\"; try progs\n", name);
            console_set_color(COL_FG);
            return;
        }
        src = p->src;
    }
    struct guest_report rep;
    console_guest_begin(name, src);
    console_status("  guest running   esc stops it");
    if (frames) {
        guest_run_limited(src, frames, &rep);
    } else {
        guest_run(src, &rep);
    }
    if (rep.stage == GUEST_STAGE_RUN) {
        const char *m = "guest-exit: press a key\r\n";
        while (*m) {
            hal_serial_putc(*m++);
        }
        console_status("  guest exited   press a key");
        while (hal_poll_char() < 0) {
            __asm__ volatile("hlt");
        }
    }
    console_refresh();
    console_status(0);
    guest_print_report(name, src, &rep);
    if (linked) {
        page_free(linked, RAY_PAGES);
    }
}

void guest_command(const char *name) {
    guest_command_capped(name, 0);
}

void guest_command_frames(const char *name, uint64_t frames) {
    guest_command_capped(name, frames);
}

void guest_repair_command(const char *name) {
    const struct guest_prog *p = guest_find(name);
    if (!p) {
        console_set_color(COL_RED);
        kprintf("no program \"%s\"; try progs\n", name);
        console_set_color(COL_FG);
        return;
    }
    struct repair_summary sum;
    console_status("  repair loop   esc stops a guest");
    repair_run(p->name, p->about, p->src, 0, 0, &sum);
    console_refresh();
    console_status(0);
}

void guest_list(void) {
    for (int i = 0; i < guest_prog_count; i++) {
        kprintf("%s", guest_progs[i].name);
        for (int n = (int)strlen(guest_progs[i].name); n < 10; n++) {
            console_putc(' ');
        }
        kprintf(" %s\n", guest_progs[i].about);
    }
    kprintf("ray        linked column, door, sprite, and shot\n");
}
