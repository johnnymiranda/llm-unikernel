#include "console.h"
#include "guest.h"
#include "model.h"
#include "tools.h"
#include "hal.h"
#include "mem.h"
#include "string.h"

static void prompt(void) {
    console_set_color(COL_AMBER);
    console_write("llm-unikernel> ");
    console_set_color(COL_FG);
}

static void cpu_line(void) {
    uint64_t cr0, cr4, efer;
    uint32_t lo, hi;
    unsigned cs;
    __asm__ volatile("mov %%cr0, %0" : "=r"(cr0));
    __asm__ volatile("mov %%cr4, %0" : "=r"(cr4));
    __asm__ volatile("rdmsr" : "=a"(lo), "=d"(hi) : "c"(0xC0000080u));
    __asm__ volatile("mov %%cs, %0" : "=r"(cs));
    efer = ((uint64_t)hi << 32) | lo;
    kprintf("cpu        cs=0x%x  cr0.pg=%u  cr4.pae=%u  efer.lme=%u  efer.lma=%u\n",
            cs,
            (unsigned)((cr0 >> 31) & 1u),
            (unsigned)((cr4 >> 5) & 1u),
            (unsigned)((efer >> 8) & 1u),
            (unsigned)((efer >> 10) & 1u));
}

static void status(void) {
    const struct boot_info *b = g_boot;
    const char *method = "unknown";
    if (b->method == BOOT_MULTIBOOT2) {
        method = "multiboot2";
    } else if (b->method == BOOT_UEFI) {
        method = "uefi (native stub)";
    }
    kprintf("boot       %s\n", method);
    cpu_line();
    if (b->fb.present) {
        kprintf("framebuffer %u x %u x %u  pitch %u  phys 0x%llx\n",
                b->fb.width, b->fb.height, (unsigned)b->fb.bpp, b->fb.pitch,
                (unsigned long long)b->fb.addr);
        kprintf("channels   R%u/%u G%u/%u B%u/%u\n",
                (unsigned)b->fb.red_pos, (unsigned)b->fb.red_size,
                (unsigned)b->fb.green_pos, (unsigned)b->fb.green_size,
                (unsigned)b->fb.blue_pos, (unsigned)b->fb.blue_size);
    } else {
        console_write("framebuffer absent\n");
    }
    kprintf("memory     %llu MiB usable across %d regions\n",
            (unsigned long long)(b->usable_bytes / (1024ull * 1024ull)),
            b->mem_count);
    kprintf("pages      %llu MiB free in %d ranges, largest %llu MiB\n",
            (unsigned long long)(mem_free_bytes() >> 20), mem_free_ranges(),
            (unsigned long long)(mem_largest_free() >> 20));
    kprintf("modules    %d\n", b->module_count);
    kprintf("timer      %s, 100 hz\n", hal_timer_name());
    console_write("input      ps/2 scancode set 1, serial 115200 8n1\n");
    model_line();
}

static void help(void) {
    console_write("help     show this list\n");
    console_write("status   firmware, cpu, framebuffer, memory\n");
    console_write("mem      free and reserved physical ranges\n");
    console_write("progs    list the built-in guest programs\n");
    console_write("run X    assemble program X and run it; the listing stays on the right\n");
    console_write("runframes N X   run X, stopping after N vsyncs\n");
    console_write("pong     run pong (w/s move, q quits, esc stops any guest)\n");
    console_write("ray      doom-like (w/s move, a/d turn, f shoots, e opens, q quits)\n");
    console_write("repair X run X through the repair loop with its scripted patches\n");
    console_write("load     read a listing until a line .end; it becomes program user\n");
    console_write("ask X    one question to the model, answer streamed (esc stops)\n");
    console_write("chat     talk to the model; /reset clears it, esc on an empty line leaves\n");
    console_write("model    model shape, context, sampling; temp N sets temperature x1000\n");
    console_write("quant 4|4gate|4asym|4g16|8  8 is packed; 4gate keeps measured Q8 tensors\n");
    console_write("specbench K  llbench tokens via a 4-bit draft, K checked per packed pass\n");
    console_write("agent    the model with tools, and it can write its own in assembly\n");
    console_write("tools    list the tools; toolcall JSON runs one without the model\n");
    console_write("notes    saved notes and standing instructions\n");
    console_write("clear    clear the screen\n");
    console_write("echo     print the rest of the line\n");
    console_write("reboot   pulse the 8042\n");
    console_write("halt     stop the BSP\n");
}

static void run_command(char *line) {
    while (*line == ' ') {
        line++;
    }
    if (*line == 0) {
        return;
    }
    char *cmd = line;
    char *arg = line;
    while (*arg && *arg != ' ') {
        arg++;
    }
    if (*arg) {
        *arg++ = 0;
        while (*arg == ' ') {
            arg++;
        }
    }
    if (strcmp(cmd, "help") == 0) {
        help();
    } else if (strcmp(cmd, "status") == 0) {
        status();
    } else if (strcmp(cmd, "mem") == 0) {
        mem_dump();
    } else if (strcmp(cmd, "progs") == 0) {
        guest_list();
    } else if (strcmp(cmd, "run") == 0) {
        guest_command(arg);
    } else if (strcmp(cmd, "runframes") == 0) {
        char *sp = arg;
        while (*sp && *sp != ' ') {
            sp++;
        }
        int ok = *arg && *sp;
        uint32_t n = 0;
        if (ok) {
            *sp++ = 0;
            while (*sp == ' ') {
                sp++;
            }
            ok = *sp != 0;
            /* 1000000 is 7 digits. A longer digit string is rejected before
               the multiply, so a huge N cannot wrap a uint32. */
            if (strlen(arg) > 7) {
                ok = 0;
            }
            for (char *q = arg; ok && *q; q++) {
                if (*q < '0' || *q > '9') {
                    ok = 0;
                } else if (n > 1000000u / 10u ||
                           (n == 1000000u / 10u && (uint32_t)(*q - '0') > 1000000u % 10u)) {
                    ok = 0;
                } else {
                    n = n * 10u + (uint32_t)(*q - '0');
                }
            }
        }
        if (!ok || n == 0 || n > 1000000u) {
            console_write("usage: runframes N NAME\n");
        } else {
            guest_command_frames(sp, n);
        }
    } else if (strcmp(cmd, "repair") == 0) {
        guest_repair_command(arg);
    } else if (strcmp(cmd, "ask") == 0) {
        model_ask(arg);
    } else if (strcmp(cmd, "agent") == 0) {
        model_agent();
    } else if (strcmp(cmd, "tools") == 0) {
        tools_print();
    } else if (strcmp(cmd, "notes") == 0) {
        tools_notes();
    } else if (strcmp(cmd, "agentprompt") == 0) {
        model_agentprompt();
    } else if (strcmp(cmd, "toolcall") == 0) {
        model_toolcall(arg);
    } else if (strcmp(cmd, "chat") == 0) {
        model_chat();
    } else if (strcmp(cmd, "model") == 0) {
        model_status();
    } else if (strcmp(cmd, "temp") == 0) {
        model_set_temp(arg);
    } else if (strcmp(cmd, "llmtest") == 0) {
        model_test(arg);
    } else if (strcmp(cmd, "quant") == 0) {
        model_quant(arg);
    } else if (strcmp(cmd, "llbench") == 0) {
        model_bench();
    } else if (strcmp(cmd, "specbench") == 0) {
        model_spec(arg);
    } else if (strcmp(cmd, "load") == 0) {
        int n = guest_load_user();
        kprintf("loaded     %d lines as program user\n", n);
    } else if (strcmp(cmd, "pong") == 0) {
        guest_command("pong");
    } else if (strcmp(cmd, "ray") == 0) {
        guest_command("ray");
    } else if (strcmp(cmd, "clear") == 0) {
        console_clear();
    } else if (strcmp(cmd, "echo") == 0) {
        console_write(arg);
        console_putc('\n');
    } else if (strcmp(cmd, "reboot") == 0) {
        console_write("rebooting\n");
        hal_reboot();
    } else if (strcmp(cmd, "halt") == 0) {
        console_write("halted\n");
        hal_halt();
    } else {
        console_set_color(COL_RED);
        kprintf("unknown command \"%s\"\n", cmd);
        console_set_color(COL_FG);
    }
}

/* Read one line with echo, backspace, and the blinking cursor. Returns its
   length, or -1 if Esc was pressed on an empty line. */
static int top_level;

int shell_readline(char *line, int cap) {
    int n = 0;
    static int skip_lf;
    for (;;) {
        int c = hal_poll_char();
        if (c < 0) {
            if (top_level) {
                model_idle();
            }
            console_blink();
            __asm__ volatile("pause");
            continue;
        }
        if (c == '\n' && skip_lf) {
            skip_lf = 0;
            continue;
        }
        skip_lf = 0;
        if (c == 27) {
            if (n == 0) {
                console_putc('\n');
                return -1;
            }
            continue;
        }
        if (c == '\r' || c == '\n') {
            skip_lf = (c == '\r');
            console_putc('\n');
            line[n] = 0;
            return n;
        }
        if (c == '\b' || c == 127) {
            if (n > 0) {
                n--;
                console_putc('\b');
            }
            continue;
        }
        if (c >= 32 && c < 127 && n + 1 < cap) {
            line[n++] = (char)c;
            console_putc((char)c);
        }
    }
}

void shell(void) {
    static char line[1024];
    model_mark_prompt();
    for (;;) {
        prompt();
        top_level = 1;
        int n = shell_readline(line, sizeof line);
        top_level = 0;
        if (n >= 0) {
            run_command(line);
        }
    }
}
