#ifndef LLM_UNIKERNEL_MODEL_H
#define LLM_UNIKERNEL_MODEL_H

#include "bootinfo.h"

/* The boot module named "model" (a tools/pack_model.py image), bound to the
   engine in include/llm.h, and the shell commands that talk to it. */
void model_init(const struct boot_info *info);
void model_line(void);
void model_ask(const char *text);
void model_chat(void);
void model_status(void);
void model_set_temp(const char *arg);
void model_test(const char *arg);
/* Fixed prompt, temperature 0, seed 1. Prints guest ticks to the shell
   prompt, time to the first token, prefill and decode rates, and peak bytes. */
void model_bench(void);
/* Same prompt and greedy tokens as model_bench. A 4-bit draft proposes k
   tokens and one packed batch checks them. Output matches the packed path. */
void model_spec(const char *arg);
/* Close and reopen. 8 is the packed Q8 path. 4 builds the opt-in 4-bit copy. */
void model_quant(const char *arg);
/* rdtsc at kernel entry, and again when the shell can take a command. */
void model_mark_entry(void);
void model_mark_prompt(void);
void model_agent(void);
void model_toolcall(const char *json);
void model_agentprompt(void);
/* Called while the top-level shell waits for a key: computes the agent's
   system prompt a few tokens at a time, so `agent` starts at once. */
void model_idle(void);

#endif
