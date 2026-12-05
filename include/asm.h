#ifndef LLM_UNIKERNEL_ASM_H
#define LLM_UNIKERNEL_ASM_H

#include <stdint.h>

/* The guest assembler. Text in, code and data bytes out, plus a line table
   for the fault handler. Freestanding: no allocation, no libc. The caller
   owns every buffer. Builds on the host for golden tests (make asm-test)
   and links into the kernel unchanged. The dialect is in docs/DESIGN.md. */

struct asm_line {
    uint32_t off; /* offset in code */
    uint32_t len;
    uint32_t line; /* 1-based source line */
};

struct asm_out {
    uint8_t *code;
    uint32_t code_cap;
    uint32_t code_len;

    uint8_t *data; /* db/dw/dd/dq, then resb as zeros */
    uint32_t data_cap;
    uint32_t data_len;

    struct asm_line *lines;
    uint32_t lines_cap;
    uint32_t nlines;

    uint64_t entry; /* address of `start` */

    int err_line;  /* 0 if none */
    char err[160]; /* "line 12: unknown register 'rxx'" */
};

/* 0 on success. On failure, err_line and err say why. */
int asm_assemble(const char *src, struct asm_out *out);

/* Check every instruction's opcode against the forbidden list (int, iret,
   syscall, sysret, sysenter, cli, sti, hlt, in, out, lgdt, lidt, ltr, mov
   to/from CR/DR, wrmsr, rdmsr, invlpg, swapgs, ud2, int3). Returns 0 if
   clean; otherwise sets err/err_line and returns -1. */
int asm_scan_forbidden(struct asm_out *out);

/* Source line for a code address, or 0. Binary search of the line table. */
uint32_t asm_line_for(const struct asm_out *out, uint64_t rip);

#endif
