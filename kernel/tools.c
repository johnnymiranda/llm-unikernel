/* Tools the model can call, including tools it writes itself.

   Built in: define_tool, list_tools, show_tool, delete_tool. define_tool
   takes an assembly listing in the guest dialect, assembles it, scans it,
   and test-runs it in the ring-3 sandbox with a = b = c = 0. Only a listing
   that assembles and halts cleanly is kept; otherwise the error goes back to
   the model in the repair loop's words, so it can fix the listing and call
   define_tool again. A kept listing becomes a tool of its own: calling it by
   name runs it in the sandbox with a, b, c in rdi, rsi, rdx, and its result
   is the rdi it passes to halt_guest. Defining an existing name replaces
   that tool, which is how the model edits its own tools.

   Nothing a tool does leaves ring 3. */

#include "tools.h"

#include <stddef.h>

#include "console.h"
#include "guest.h"
#include "json.h"
#include "mem.h"
#include "repair.h"
#include "source.h"
#include "hal.h"
#include "string.h"

#define MAX_TOOLS 32
#define SRC_CAP 16384
#define TOOL_FRAMES 600 /* a tool that keeps calling vsync stops after 6 s */

struct tool {
    char name[32];
    char desc[160];
    char *src; /* 0 for a built-in */
    uint64_t calls;
};

static struct tool tools[MAX_TOOLS];
static int ntools;

/* The model's own instructions and notes. The working copy is RAM, so it
   survives /reset. A mirror lives in the pages mem_init reserved outside the
   image: a reboot clears .bss and reloads the ELF, then tools_restore copies
   the mirror back. A power cycle finds the page empty. Magic is written last
   so a torn write does not load. */
#define MAX_NOTES 16
#define NOTE_CAP 200
#define INSTR_CAP 1024
#define NOTE_MAGIC 0x3145544f4e4d4c4cull /* "LMNOTE1" little-endian */
static char notes[MAX_NOTES][NOTE_CAP];
static int nnotes;
static char instructions[INSTR_CAP];
static int notes_ready;

struct note_store {
    uint64_t magic;
    uint32_t sum;
    int32_t count;
    char notes[MAX_NOTES][NOTE_CAP];
    char instructions[INSTR_CAP];
};

_Static_assert(sizeof(struct note_store) <= NOTE_STORE_BYTES, "note store fits in the reserved pages");

static uint32_t notes_sum(const struct note_store *s) {
    const uint8_t *p = (const uint8_t *)&s->count;
    size_t n = sizeof(*s) - offsetof(struct note_store, count);
    uint32_t sum = 0;
    for (size_t i = 0; i < n; i++) {
        sum = sum * 131u + p[i];
    }
    return sum;
}

static void notes_load(int announce) {
    if (notes_ready) {
        return;
    }
    notes_ready = 1;
    if (!mem_note_store()) {
        return;
    }
    struct note_store *s = (struct note_store *)(uintptr_t)NOTE_STORE_PHYS;
    uint64_t magic = *(volatile uint64_t *)&s->magic;
    if (magic == 0) {
        return;
    }
    if (magic != NOTE_MAGIC || s->count < 0 || s->count > MAX_NOTES || s->sum != notes_sum(s)) {
        if (announce) {
            kprintf("notes      store 0x%llx\n", (unsigned long long)magic);
        }
        return;
    }
    nnotes = s->count;
    memcpy(notes, s->notes, sizeof notes);
    memcpy(instructions, s->instructions, sizeof instructions);
    for (int i = 0; i < nnotes; i++) {
        notes[i][NOTE_CAP - 1] = 0;
    }
    instructions[INSTR_CAP - 1] = 0;
    if (announce) {
        kprintf("notes      restored %d\n", nnotes);
    }
}

static void notes_commit(void) {
    if (!mem_note_store()) {
        return;
    }
    struct note_store *s = (struct note_store *)(uintptr_t)NOTE_STORE_PHYS;
    memset(s, 0, sizeof *s);
    s->count = nnotes;
    memcpy(s->notes, notes, sizeof notes);
    memcpy(s->instructions, instructions, sizeof instructions);
    s->sum = notes_sum(s);
    __asm__ volatile("" ::: "memory");
    *(volatile uint64_t *)&s->magic = NOTE_MAGIC;
}

static const struct {
    const char *name, *desc, *params;
} builtins[] = {
    {"define_tool",
     "Create or replace a tool written in x86-64 assembly. The listing is assembled and "
     "test-run; you get back either 'defined' or the error to fix.",
     "{\"name\": {\"type\": \"string\", \"description\": \"tool name, letters digits and _\"}, "
     "\"description\": {\"type\": \"string\", \"description\": \"what the tool returns\"}, "
     "\"listing\": {\"type\": \"string\", \"description\": \"the assembly source\"}, "
     "\"examples\": {\"type\": \"array\", \"description\": \"checks the tool must pass, "
     "each [a, b, c, expected result]\"}}, "
     "\"required\": [\"name\", \"description\", \"listing\"]"},
    {"call_tool",
     "Run a tool you defined with define_tool. Returns its result.",
     "{\"name\": {\"type\": \"string\", \"description\": \"the tool to run\"}, "
     "\"a\": {\"type\": \"integer\"}, \"b\": {\"type\": \"integer\"}, "
     "\"c\": {\"type\": \"integer\"}}, \"required\": [\"name\"]"},
    {"list_tools", "List every tool and what it does.", "{}"},
    {"remember", "Save a short note to yourself. Notes are shown to you in every later "
     "conversation.",
     "{\"note\": {\"type\": \"string\"}}, \"required\": [\"note\"]"},
    {"forget", "Delete note number n (from 1).",
     "{\"n\": {\"type\": \"integer\"}}, \"required\": [\"n\"]"},
    {"set_instructions", "Replace your own standing instructions, which are added to your "
     "system prompt from the next conversation on.",
     "{\"text\": {\"type\": \"string\"}}, \"required\": [\"text\"]"},
    {"list_source", "List the files of the kernel you are running in, with line counts.", "{}"},
    {"read_source", "Read lines of a kernel source file, numbered.",
     "{\"path\": {\"type\": \"string\"}, \"line\": {\"type\": \"integer\", "
     "\"description\": \"first line, from 1\"}, \"count\": {\"type\": \"integer\", "
     "\"description\": \"at most 60\"}}, \"required\": [\"path\"]"},
    {"propose_patch", "Propose a change to the kernel's own source: replace the text `find` "
     "(which must occur exactly once in the file) with `replace`. The host builds and tests "
     "it and boots it if every test passes; you are told the outcome.",
     "{\"path\": {\"type\": \"string\"}, \"find\": {\"type\": \"string\"}, "
     "\"replace\": {\"type\": \"string\"}, \"reason\": {\"type\": \"string\"}}, "
     "\"required\": [\"path\", \"find\", \"replace\", \"reason\"]"},
    {"show_tool", "Show the assembly listing of a tool you defined.",
     "{\"name\": {\"type\": \"string\"}}, \"required\": [\"name\"]"},
    {"delete_tool", "Delete a tool you defined.",
     "{\"name\": {\"type\": \"string\"}}, \"required\": [\"name\"]"},
};
#define NBUILTIN (int)(sizeof builtins / sizeof builtins[0])

/* ------------------------------------------------------------ text out */

struct out {
    char *p;
    uint32_t len, cap;
};

static void put(struct out *o, const char *s) {
    while (*s && o->len + 1 < o->cap) {
        o->p[o->len++] = *s++;
    }
    o->p[o->len] = 0;
}

static void put_i(struct out *o, int64_t v) {
    char tmp[24];
    int n = 0;
    uint64_t u = v < 0 ? (uint64_t)(-v) : (uint64_t)v;
    if (v < 0) {
        put(o, "-");
    }
    do {
        tmp[n++] = (char)('0' + u % 10);
        u /= 10;
    } while (u);
    char b[24];
    int k = 0;
    while (n) {
        b[k++] = tmp[--n];
    }
    b[k] = 0;
    put(o, b);
}

static void copy(char *dst, const char *src, uint32_t cap) {
    uint32_t i = 0;
    while (src[i] && i + 1 < cap) {
        dst[i] = src[i];
        i++;
    }
    dst[i] = 0;
}

/* ------------------------------------------------------------ registry */

static struct tool *find(const char *name) {
    for (int i = 0; i < ntools; i++) {
        if (strcmp(tools[i].name, name) == 0) {
            return &tools[i];
        }
    }
    return 0;
}

static int is_builtin(const char *name) {
    for (int i = 0; i < NBUILTIN; i++) {
        if (strcmp(builtins[i].name, name) == 0) {
            return 1;
        }
    }
    return 0;
}

static int valid_name(const char *s) {
    if (!*s) {
        return 0;
    }
    for (; *s; s++) {
        char c = *s;
        if (!((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_')) {
            return 0;
        }
    }
    return 1;
}

int tools_count(void) {
    return ntools;
}

/* The JSON schema list for the system prompt, Qwen3's <tools> format: one
   function object per line. */
void tools_schema(char *buf, uint32_t cap) {
    struct out o = {buf, 0, cap};
    buf[0] = 0;
    for (int i = 0; i < NBUILTIN; i++) {
        put(&o, "{\"type\": \"function\", \"function\": {\"name\": \"");
        put(&o, builtins[i].name);
        put(&o, "\", \"description\": \"");
        put(&o, builtins[i].desc);
        put(&o, "\", \"parameters\": {\"type\": \"object\", \"properties\": ");
        put(&o, builtins[i].params);
        put(&o, "}}}\n");
    }
    for (int i = 0; i < ntools; i++) {
        put(&o, "{\"type\": \"function\", \"function\": {\"name\": \"");
        put(&o, tools[i].name);
        put(&o, "\", \"description\": \"");
        put(&o, tools[i].desc);
        put(&o, "\", \"parameters\": {\"type\": \"object\", \"properties\": {\"a\": {\"type\": "
                "\"integer\"}, \"b\": {\"type\": \"integer\"}, \"c\": {\"type\": \"integer\"}}}}}\n");
    }
}

/* ------------------------------------------------------------ calls */

static int arg_string(const struct json_val *args, const char *key, char *buf, uint32_t cap) {
    struct json_val v;
    if (json_get(args, key, &v) != 0) {
        return -1;
    }
    return json_string(&v, buf, cap);
}

static void define_tool(const struct json_val *args, struct out *o) {
    static char listing[SRC_CAP];
    char name[32], desc[160];
    if (arg_string(args, "name", name, sizeof name) < 0 || !valid_name(name)) {
        put(o, "error: name must be letters, digits, and _ (at most 31)");
        return;
    }
    if (is_builtin(name)) {
        put(o, "error: that name belongs to a built-in tool");
        return;
    }
    if (arg_string(args, "description", desc, sizeof desc) < 0) {
        copy(desc, "a tool the model wrote", sizeof desc);
    }
    if (arg_string(args, "listing", listing, sizeof listing) < 0) {
        put(o, "error: listing must be a string of assembly, at most 16 KiB");
        return;
    }
    struct tool *t = find(name);
    if (!t && ntools >= MAX_TOOLS) {
        put(o, "error: too many tools; delete one first");
        return;
    }
    /* With examples, they are the test (a=b=c=0 may be outside the tool's
       domain: a division by b). Without, the tool must at least run cleanly
       on zeros. */
    struct json_val ex, row, cell;
    int has_examples = json_get(args, "examples", &ex) == 0 && json_index(&ex, 0, &row) == 0;
    static const uint64_t zero[3];
    struct guest_report rep;
    if (has_examples) {
        memset(&rep, 0, sizeof rep);
    } else {
        guest_run_args(listing, zero, TOOL_FRAMES, &rep);
    }
    if (!has_examples && (rep.stage != GUEST_STAGE_RUN ||
        (rep.result.exit != GUEST_HALT && rep.result.exit != GUEST_FRAMES))) {
        static char why[1024];
        repair_describe(listing, &rep, why, sizeof why);
        put(o, "error: the tool was not defined.\n");
        put(o, why);
        return;
    }
    /* The model's own examples: every one must hold before the tool is kept,
       so a wrong tool comes back as a failed check, not a silent success. */
    int checked = 0;
    uint32_t code_len = rep.code_len;
    if (has_examples) {
        for (uint32_t i = 0; i < 16 && json_index(&ex, i, &row) == 0; i++) {
            int64_t v[4] = {0, 0, 0, 0};
            int ok = 1;
            for (uint32_t k = 0; k < 4; k++) {
                if (json_index(&row, k, &cell) != 0 || json_int(&cell, &v[k]) != 0) {
                    ok = 0;
                }
            }
            if (!ok) {
                put(o, "error: each example is [a, b, c, expected], all integers");
                return;
            }
            uint64_t a3[3] = {(uint64_t)v[0], (uint64_t)v[1], (uint64_t)v[2]};
            struct guest_report er;
            guest_run_args(listing, a3, TOOL_FRAMES, &er);
            if (er.stage != GUEST_STAGE_RUN || er.result.exit != GUEST_HALT ||
                (int64_t)er.result.ret != v[3]) {
                put(o, "error: the tool was not defined. example a=");
                put_i(o, v[0]);
                put(o, ", b=");
                put_i(o, v[1]);
                put(o, ", c=");
                put_i(o, v[2]);
                put(o, " should give ");
                put_i(o, v[3]);
                if (er.stage == GUEST_STAGE_RUN && er.result.exit == GUEST_HALT) {
                    put(o, " but gave ");
                    put_i(o, (int64_t)er.result.ret);
                    put(o, ". fix the listing and call define_tool again.");
                } else {
                    static char why2[1024];
                    repair_describe(listing, &er, why2, sizeof why2);
                    put(o, " but failed:\n");
                    put(o, why2);
                }
                return;
            }
            code_len = er.code_len;
            checked++;
        }
    }
    char *src = t ? t->src : page_alloc(SRC_CAP / PAGE_SIZE);
    if (!src) {
        put(o, "error: out of memory");
        return;
    }
    copy(src, listing, SRC_CAP);
    if (!t) {
        t = &tools[ntools++];
        t->src = src;
        t->calls = 0;
    }
    copy(t->name, name, sizeof t->name);
    copy(t->desc, desc, sizeof t->desc);
    put(o, t == &tools[ntools - 1] && t->calls == 0 ? "defined " : "defined ");
    put(o, name);
    put(o, " (");
    put_i(o, code_len);
    if (checked) {
        put(o, " bytes of code); ");
        put_i(o, checked);
        put(o, checked == 1 ? " example passed" : " examples passed");
    } else {
        put(o, " bytes of code). test run with a=b=c=0 returned ");
        put_i(o, (int64_t)rep.result.ret);
    }
    put(o, ". run it with call_tool, name \"");
    put(o, name);
    put(o, "\", and integers a, b, c.");
}

static void run_user_tool(struct tool *t, const struct json_val *args, struct out *o) {
    uint64_t a[3] = {0, 0, 0};
    static const char *const keys[3] = {"a", "b", "c"};
    for (int i = 0; i < 3; i++) {
        struct json_val v;
        int64_t x;
        if (json_get(args, keys[i], &v) == 0 && json_int(&v, &x) == 0) {
            a[i] = (uint64_t)x;
        }
    }
    struct guest_report rep;
    guest_run_args(t->src, a, TOOL_FRAMES, &rep);
    t->calls++;
    if (rep.stage == GUEST_STAGE_RUN && rep.result.exit == GUEST_HALT) {
        put(o, "result: ");
        put_i(o, (int64_t)rep.result.ret);
        return;
    }
    static char why[1024];
    repair_describe(t->src, &rep, why, sizeof why);
    put(o, "error: the tool failed.\n");
    put(o, why);
}

/* ------------------------------------------------------------ own source */

static const struct source_file *source_find(const char *path) {
    for (int i = 0; i < source_file_count; i++) {
        if (strcmp(source_files[i].path, path) == 0) {
            return &source_files[i];
        }
    }
    return 0;
}

static void read_source(const struct json_val *args, struct out *o) {
    char path[96];
    struct json_val v;
    int64_t line = 1, count = 40;
    if (arg_string(args, "path", path, sizeof path) < 0 || !source_find(path)) {
        put(o, "error: no such file; list_source shows them");
        return;
    }
    if (json_get(args, "line", &v) == 0) {
        json_int(&v, &line);
    }
    if (json_get(args, "count", &v) == 0) {
        json_int(&v, &count);
    }
    if (line < 1) {
        line = 1;
    }
    if (count < 1 || count > 60) {
        count = 60;
    }
    const struct source_file *f = source_find(path);
    const char *p = f->text, *e = f->text + f->len;
    int64_t n = 1;
    while (p < e && n < line) {
        if (*p++ == '\n') {
            n++;
        }
    }
    for (int64_t k = 0; k < count && p < e; k++, n++) {
        put_i(o, n);
        put(o, "  ");
        char tmp[2] = {0, 0};
        while (p < e && *p != '\n') {
            tmp[0] = *p++;
            put(o, tmp);
        }
        if (p < e) {
            p++;
        }
        put(o, "\n");
    }
}

static uint32_t count_occurrences(const char *hay, uint32_t n, const char *needle) {
    uint32_t len = (uint32_t)strlen(needle), c = 0;
    if (!len) {
        return 0;
    }
    for (uint32_t i = 0; i + len <= n; i++) {
        if (memcmp(hay + i, needle, len) == 0) {
            c++;
        }
    }
    return c;
}

static void ser_json(const char *s) {
    hal_serial_putc('"');
    for (; *s; s++) {
        unsigned char c = (unsigned char)*s;
        if (c == '"' || c == '\\') {
            hal_serial_putc('\\');
            hal_serial_putc((char)c);
        } else if (c == '\n') {
            hal_serial_putc('\\');
            hal_serial_putc('n');
        } else if (c == '\t') {
            hal_serial_putc('\\');
            hal_serial_putc('t');
        } else if (c >= 32 && c < 127) {
            hal_serial_putc((char)c);
        }
    }
    hal_serial_putc('"');
}

static uint32_t patches_proposed;

/* The kernel never changes itself: it checks the patch would apply and
   hands it to the host on the serial port as `kernel-patch {json}`.
   scripts/selfpatch.py applies it on a branch, builds, runs every test, and
   boots the result only if all of them pass. */
static void propose_patch(const struct json_val *args, struct out *o) {
    static char find_s[4096], repl_s[4096];
    char path[96], reason[200];
    if (arg_string(args, "path", path, sizeof path) < 0 || !source_find(path)) {
        put(o, "error: no such file; list_source shows them");
        return;
    }
    if (arg_string(args, "find", find_s, sizeof find_s) <= 0 ||
        arg_string(args, "replace", repl_s, sizeof repl_s) < 0) {
        put(o, "error: find (non-empty) and replace must be strings under 4 KiB");
        return;
    }
    if (arg_string(args, "reason", reason, sizeof reason) < 0) {
        copy(reason, "no reason given", sizeof reason);
    }
    const struct source_file *f = source_find(path);
    uint32_t c = count_occurrences(f->text, f->len, find_s);
    if (c != 1) {
        put(o, "error: find occurs ");
        put_i(o, c);
        put(o, " times in ");
        put(o, path);
        put(o, "; it must occur exactly once. read_source and copy the exact text.");
        return;
    }
    patches_proposed++;
    const char *m = "\r\nkernel-patch {\"id\": ";
    while (*m) {
        hal_serial_putc(*m++);
    }
    char num[24];
    struct out no = {num, 0, sizeof num};
    put_i(&no, patches_proposed);
    for (char *q = num; *q; q++) {
        hal_serial_putc(*q);
    }
    m = ", \"path\": ";
    while (*m) {
        hal_serial_putc(*m++);
    }
    ser_json(path);
    m = ", \"find\": ";
    while (*m) {
        hal_serial_putc(*m++);
    }
    ser_json(find_s);
    m = ", \"replace\": ";
    while (*m) {
        hal_serial_putc(*m++);
    }
    ser_json(repl_s);
    m = ", \"reason\": ";
    while (*m) {
        hal_serial_putc(*m++);
    }
    ser_json(reason);
    hal_serial_putc('}');
    hal_serial_putc('\r');
    hal_serial_putc('\n');
    put(o, "proposed patch ");
    put_i(o, patches_proposed);
    put(o, " to ");
    put(o, path);
    put(o, ". the host will build and test it, and boot it only if every test passes; you will "
           "find the outcome in your notes.");
}

int tools_call(const char *json, uint32_t len, char *result, uint32_t cap, char *name_out,
               uint32_t name_cap) {
    struct out o = {result, 0, cap};
    result[0] = 0;
    name_out[0] = 0;
    struct json_val call, nv, args;
    char name[32];
    if (json_value(json, len, &call) != 0 || json_get(&call, "name", &nv) != 0 ||
        json_string(&nv, name, sizeof name) < 0) {
        put(&o, "error: a tool call is {\"name\": ..., \"arguments\": {...}} in JSON");
        return -1;
    }
    copy(name_out, name, name_cap);
    if (json_get(&call, "arguments", &args) != 0) {
        static const char empty[] = "{}";
        args.p = empty;
        args.len = 2;
    }
    if (strcmp(name, "define_tool") == 0) {
        define_tool(&args, &o);
    } else if (strcmp(name, "list_tools") == 0) {
        put(&o, "built in:");
        for (int i = 0; i < NBUILTIN; i++) {
            put(&o, i ? ", " : " ");
            put(&o, builtins[i].name);
        }
        put(&o, ntools ? "\nyours:\n" : "\nyours: none yet; define_tool makes one\n");
        for (int i = 0; i < ntools; i++) {
            put(&o, tools[i].name);
            put(&o, "(a, b, c): ");
            put(&o, tools[i].desc);
            put(&o, "\n");
        }
    } else if (strcmp(name, "show_tool") == 0 || strcmp(name, "delete_tool") == 0) {
        char target[32];
        struct tool *t = 0;
        if (arg_string(&args, "name", target, sizeof target) >= 0) {
            t = find(target);
        }
        if (!t) {
            put(&o, "error: no tool by that name; list_tools shows them");
        } else if (name[0] == 's') {
            put(&o, t->src);
        } else {
            page_free(t->src, SRC_CAP / PAGE_SIZE);
            *t = tools[--ntools];
            put(&o, "deleted ");
            put(&o, target);
        }
    } else if (strcmp(name, "remember") == 0) {
        notes_load(0);
        if (nnotes >= MAX_NOTES) {
            put(&o, "error: 16 notes already; forget one first");
        } else if (arg_string(&args, "note", notes[nnotes], NOTE_CAP) <= 0) {
            put(&o, "error: note must be a non-empty string under 200 characters");
        } else {
            nnotes++;
            notes_commit();
            put(&o, "saved as note ");
            put_i(&o, nnotes);
            put(&o, "; you will see it from the next conversation on");
        }
    } else if (strcmp(name, "forget") == 0) {
        struct json_val v;
        int64_t k = 0;
        notes_load(0);
        if (json_get(&args, "n", &v) != 0 || json_int(&v, &k) != 0 || k < 1 || k > nnotes) {
            put(&o, "error: n must be a note number from 1");
        } else {
            for (int i = (int)k - 1; i + 1 < nnotes; i++) {
                copy(notes[i], notes[i + 1], NOTE_CAP);
            }
            nnotes--;
            memset(notes[nnotes], 0, NOTE_CAP);
            notes_commit();
            put(&o, "forgot note ");
            put_i(&o, k);
        }
    } else if (strcmp(name, "set_instructions") == 0) {
        notes_load(0);
        if (arg_string(&args, "text", instructions, INSTR_CAP) < 0) {
            put(&o, "error: text must be a string under 1024 characters");
        } else {
            notes_commit();
            put(&o, "instructions replaced; they apply from the next conversation (/reset)");
        }
    } else if (strcmp(name, "list_source") == 0) {
        for (int i = 0; i < source_file_count; i++) {
            uint32_t lines = 0;
            for (uint32_t k = 0; k < source_files[i].len; k++) {
                lines += source_files[i].text[k] == '\n';
            }
            put(&o, i ? ", " : "");
            put(&o, source_files[i].path);
            put(&o, " ");
            put_i(&o, lines);
        }
    } else if (strcmp(name, "read_source") == 0) {
        read_source(&args, &o);
    } else if (strcmp(name, "propose_patch") == 0) {
        propose_patch(&args, &o);
    } else if (strcmp(name, "call_tool") == 0) {
        char target[32];
        struct tool *t = 0;
        if (arg_string(&args, "name", target, sizeof target) >= 0) {
            t = find(target);
        }
        if (!t) {
            put(&o, "error: call_tool needs the name of a tool you defined; list_tools shows them");
            return -1;
        }
        copy(name_out, t->name, name_cap);
        run_user_tool(t, &args, &o);
    } else {
        struct tool *t = find(name);
        if (!t) {
            /* Forgiving: {"name": "run", "arguments": {"name": "add3", ...}}
               means call_tool. Small models invent the wrapper's name. */
            char target[32];
            if (arg_string(&args, "name", target, sizeof target) >= 0) {
                t = find(target);
            }
        }
        if (!t) {
            put(&o, "error: no tool named ");
            put(&o, name);
            put(&o, "; list_tools shows them, define_tool makes one");
            return -1;
        }
        run_user_tool(t, &args, &o);
    }
    return 0;
}

void tools_print(void) {
    for (int i = 0; i < NBUILTIN; i++) {
        kprintf("%s  (built in)\n", builtins[i].name);
    }
    for (int i = 0; i < ntools; i++) {
        kprintf("%s(a, b, c)  %s  [%llu calls]\n", tools[i].name, tools[i].desc,
                (unsigned long long)tools[i].calls);
    }
}

void tools_restore(void) {
    notes_load(1);
}

void tools_notes(void) {
    notes_load(0);
    if (!mem_note_store()) {
        console_write("store      not reserved\n");
    } else {
        uint64_t magic = *(volatile uint64_t *)(uintptr_t)NOTE_STORE_PHYS;
        kprintf("store      0x%llx\n", (unsigned long long)magic);
    }
    if (instructions[0]) {
        kprintf("instructions %s\n", instructions);
    }
    if (!nnotes) {
        console_write("notes      none\n");
        return;
    }
    for (int i = 0; i < nnotes; i++) {
        kprintf("note %d     %s\n", i + 1, notes[i]);
    }
}

void tools_self(char *buf, uint32_t cap) {
    notes_load(0);
    struct out o = {buf, 0, cap};
    buf[0] = 0;
    if (instructions[0]) {
        put(&o, "\n\nYour own standing instructions (you wrote these with set_instructions):\n");
        put(&o, instructions);
    }
    if (nnotes) {
        put(&o, "\n\nYour notes (from remember), what you know about the user you are talking to:");
        for (int i = 0; i < nnotes; i++) {
            put(&o, "\n");
            put_i(&o, i + 1);
            put(&o, ". ");
            put(&o, notes[i]);
        }
    }
}
