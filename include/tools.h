#ifndef LLM_UNIKERNEL_TOOLS_H
#define LLM_UNIKERNEL_TOOLS_H

#include <stdint.h>

/* Tools for the model, including the ones it writes (kernel/tools.c). */

/* Run one tool call, `{"name": ..., "arguments": {...}}`. Writes the
   result text (or an error the model can act on) and the tool's name.
   0, or -1 if the call itself was malformed or named no tool. */
int tools_call(const char *json, uint32_t len, char *result, uint32_t cap, char *name_out,
               uint32_t name_cap);
/* Qwen3 <tools> lines: one JSON function schema per line. */
void tools_schema(char *buf, uint32_t cap);
int tools_count(void);
/* The model's own instructions and notes, as system-prompt text ("" if none). */
void tools_self(char *buf, uint32_t cap);
void tools_print(void);
/* Copy a notes mirror left by a previous boot back into RAM. Call after
   mem_selftest and before anything builds a prompt. */
void tools_restore(void);
/* Print the standing instructions and the numbered notes. */
void tools_notes(void);

#endif
