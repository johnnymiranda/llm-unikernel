# llm-unikernel

A diskless x86-64 kernel that boots to a framebuffer prompt. The end state is a small model, running on the CPU inside that kernel, writing x86-64 assembly against a fixed app ABI. An in-kernel assembler turns the text into bytes, a ring-3 W^X sandbox runs it, and a fault is handed back to the model as a short patch. Playable Doom is the last milestone, and it is a staged Doom-like with original maps, not one generated listing and not id's game.

Phases 1 to 6 are in the image: the boot scaffold, a native UEFI entry beside the GRUB one, a page allocator, the local APIC timer, the assembler, the ring-3 sandbox running a hand-written Pong, the repair loop with scripted patches, and Qwen3-0.6B running on one CPU core (`ask`, `chat`). `make iso` builds the GRUB image, `make iso-model` the same with the model, `make efi-img` the native one. The model does not write programs yet; that is phases 7 and 8.

## Language

Freestanding C11 for the kernel, NASM for the Multiboot entry and the interrupt stubs.

The boot stub has to be 32-bit protected-mode code. GRUB's Multiboot2 i386 entry is not in long mode, on BIOS or on UEFI. That stub is assembly no matter what the rest of the kernel is. C is the right language next to it: the console, the shell, the page-table editor, and later the assembler are byte-level and want a stable ABI, and the CI image is stock Ubuntu with `gcc`, `nasm`, and `qemu`. No nightly toolchain, no `build-std`.

Rust is a reasonable language for the tensor code later, behind the C ABI this tree already has. It is not worth a second toolchain for the boot scaffold. Pure NASM is the point of the project this one is inspired by. It is the wrong constraint here. The thing we are trying to reach is a Doom-scale program plus a repair loop, and a 20,000-line assembler kernel makes that harder, not more impressive.

One language until the assembler exists. `kernel/` does not include a port header. `arch/x86_64/` implements `include/hal.h` and fills `include/bootinfo.h`. An aarch64 port would replace `arch/x86_64/` and leave the console, the shell, and the future assembler alone. Nothing under `arch/aarch64/` is built. See the roadmap.

## Tree

```
arch/x86_64/    Multiboot entry, long mode, page tables, IDT, PIC, PIT, PS/2, UART
include/        hal.h and bootinfo.h, the porting surface
kernel/         console, shell, printf. No ports, no page tables
boot/grub/      grub.cfg for the hybrid ISO
scripts/        QEMU boot test, model download, Proxmox command printer
training/       fine-tune scaffold only. See docs/TRAINING.md
docs/           this file, the training plan, the boot screenshot
```

`hal_poll_char`, `hal_ticks`, `hal_reboot`, and `hal_halt` are the whole interrupt-and-input surface the kernel sees. The shell does not know whether a byte came from the 8042 or the UART. A later xHCI HID driver pushes ASCII into the same queue.

## Boot

`arch/x86_64/boot.asm` is a Multiboot2 header plus a 32-bit stub. GRUB jumps to `_start` with paging off. The stub checks for long mode, zeros `.pages` and `.bss`, builds a 4 GiB identity map of 2 MiB pages, loads a 64-bit GDT, sets `EFER.LME` and `CR0.PG`, and far-jumps to 64-bit code. `kentry` parses the Multiboot2 info tags into a `struct boot_info` and calls `kernel_main`. The kernel never reads a Multiboot tag.

The identity map covers the low 4 GiB, which is where QEMU's VGA linear framebuffer lives (`0xfd000000` under SeaBIOS in the phase-1 test). `arch_map_physical` can extend that map by 2 MiB pages, using four spare page directories, for a framebuffer or a module above 4 GiB. The OVMF GOP framebuffer in the same test landed at `0x80000000`, still inside the identity map. Addresses at or above 512 GiB (a non-zero PML4 index) are rejected. That is not a real firmware layout for this machine.

Measured, both from `make test` and `make test-uefi`:

| Firmware | Boot path | Framebuffer | Long mode |
| --- | --- | --- | --- |
| SeaBIOS, `qemu -cdrom` | GRUB Multiboot2 | 1024×768×32 at `0xfd000000`, R16/8 G8/8 B0/8 | `cs=0x8`, `cr0.pg=1`, `cr4.pae=1`, `efer.lma=1` |
| OVMF, same ISO | GRUB Multiboot2, GOP behind the framebuffer tag | 1024×768×32 at `0x80000000`, same pixel format | same |

GRUB on UEFI still enters an i386 Multiboot2 kernel in protected mode. The stub does not care that GRUB itself was a 64-bit EFI app. That is why one ELF boots both ways. It is also why a native EFI stub is a new entry, not a new kernel: `efi_main` is already in long mode, so it skips `boot.asm`, reads GOP, takes the EFI memory map, calls `ExitBootServices`, fills the same `boot_info`, and calls `kernel_main`.

That stub exists. `arch/x86_64/efi/stub.c` is a PE32+ application built with mingw-w64 (Microsoft x64 calls into the firmware), installed as `\EFI\BOOT\BOOTX64.EFI` on a FAT32 system partition by `make efi-img`. It reads `\boot\llm-unikernel.elf` from the same volume, claims the ELF's physical range with `AllocateAddress`, copies the `PT_LOAD` segments there, and finds the 64-bit entry from a marker after the Multiboot2 header (`"LLMUK64"`, then the address of `_start64`), so GRUB and the stub load the same file. Optional `\boot\model.bin` and `\boot\test.mod` become modules `model` and `llm-unikernel-test`, read into pages below 4 GiB. It sets GOP to 1024x768 when the mode exists, converts the EFI memory map (merging neighbours of the same kind, so a map of a hundred descriptors fits), exits boot services, and calls `_start64` with a `boot_info` pointer. `_start64` takes its own stack, zeroes `.pages` and `.bss`, builds the same identity map, loads its GDT, reloads `CS` with a far return, and calls `kentry_efi`, which copies `boot_info` before the page allocator can hand that memory out. `make test-native` boots it in all three QEMU profiles.

The ISO is hybrid (`grub-mkrescue` with the i386-pc and x86_64-efi platforms). `dd` it to a USB stick and it is a bootable image. A native stub is for the day GRUB is in the way, not for the first time the machine powers on. The image is unsigned, so Secure Boot has to be off on every UEFI target: OVMF with enrolled keys (the Proxmox web UI default for a new EFI disk) refuses it with `Access Denied`.

ELF segments are split. Code is read-execute, rodata is read-only, data, page tables, and BSS are read-write. Nothing in the image is writable and executable. The page tables themselves still map the low 4 GiB as supervisor read-write-execute, because `EFER.NXE` is off. Phase 5 turns NX on before any guest runs. Phase 1's ELF flags are the habit; the page tables are the actual policy and they are not done.

## Memory map

```
0x00000000  identity, supervisor. Real mode / firmware.
0x00008000  AP trampoline. The BSP copies it here and sends INIT-SIPI-SIPI.
            Application processors stay on this page's GDT. Do not put data here.
0x00100000  kernel link address. Linker asserts __image_end <= 16 MiB.
0x00400000  still the identity map in phase 1.
...
4 GiB       end of the unconditional identity map.
0x40000000  future guest code (RX, user). Not mapped as a guest window yet.
            Trampoline, data, and stack sit in the same gigabyte, user-only.
```

`kernel/mem.c` is the page allocator: a sorted list of free physical ranges built from the usable regions of the boot map, clipped to `[1 MiB, 4 GiB)` (the identity map), minus every reserved range the boot path declares (the kernel image, the Multiboot info), every module, the framebuffer, and any non-usable region that overlaps a usable one. Allocation is contiguous first-fit with an optional alignment, freeing merges neighbours. A range list rather than a bitmap because this kernel allocates a few large blocks (weights, KV cache, guest windows), not many small ones. A boot self-test allocates, writes, checks for overlap with every reserved range, frees, and checks the list returned to its starting state; the boot test requires its `selftest ok`. `mem` in the shell prints the list.

The guest window is at 1 GiB so the kernel can keep living at 1 MiB. Splitting the 2 MiB pages that cover `0x40000000` is phase 5 work, in `arch/x86_64/paging.c`, which already edits the tables the stub built. Do not store kernel objects in that gigabyte.

Low memory stays identity-mapped and supervisor. User pages are a different set of frames, with `U/S` set and `W`/`X` chosen per window. The kernel's identity PTEs lose `U/S` before the first `iretq`. If that step is skipped, the guest can write the kernel through the identity alias. That is the bug that would force a rewrite, so the map is fixed now.

## Framebuffer and keyboard

The console in `kernel/console.c` reads `boot_info.fb`: physical address, pitch, geometry, and the RGB shifts from the Multiboot framebuffer tag. Phase 1 requires 32 bpp. The font is a public-domain 8×8 set, drawn double-height, so a cell is 8×16. Output is mirrored to COM1 at 115200 8n1. The palette is black, bone, gold, and blood red. While a guest runs, the right 384 pixels are the listing it assembled, `fb_width` is the view to the left of that strip, and guest pixels are clipped there. The raycaster's ceiling, floor, wall, door, enemy, and downed enemy are the same family of colors.

Input is `hal_poll_char`. The PS/2 driver owns scancode set 1 and shift state. The UART is polled, not IRQ-driven, and the PIT at 100 Hz wakes the CPU so the cursor blinks and a serial byte is noticed without a UART interrupt. IRQ0 and IRQ1 come through the 8259, remapped to vectors 32 and 33, because that is the controller GRUB leaves behind on the PC machine. `hal_ticks` hides the timer. At boot the PIT runs first; `arch/x86_64/apic.c` then software-enables the local APIC, counts its timer down across 10 PIT ticks to calibrate, masks IRQ0 at the 8259, and runs the APIC timer periodic at 100 Hz on vector 64. The 8259 stays for IRQ1: firmware leaves `LINT0` in ExtINT mode, so the keyboard still arrives with the APIC on. If there is no APIC, or calibration fails, the PIT keeps the job. The shell does not change.

On a laptop the internal keyboard is often an 8042 behind the embedded controller, and sometimes it is not there at all. Probe the 8042. Several Framework Laptop 13 firmware builds expose the internal keyboard that way. A missing 8042 is a normal result, not a bug, and USB HID over xHCI is the fallback for the ports and for those boards. The touchpad on that machine is I2C HID and is out of scope. Both drivers, when they exist, deliver ASCII to the queue the shell already reads.

## Loading the model

Weights are not in git. `scripts/fetch-model.sh` downloads the base GGUF into `models/`, which is gitignored. `make iso-model` packs it (below) and builds an ISO whose GRUB loads it as module `model`; `make efi-img MODEL=build/model.bin` puts it on the native image as `\boot\model.bin`.

There is no filesystem in the early kernel, and there should not be one just to hold a weight file. A module is a physical range. A RAM disk is a filesystem driver plus a module. The driver does not pay for itself.

Three ways in, in the order we will actually use them:

1. **Multiboot2 module.** GRUB `module2`, or QEMU `-initrd` if a `-kernel` path is added later. Tag type 3 is already parsed into `boot_info.modules`. This is the right slot for Qwen3-0.6B Q8_0, about 610 MiB. Measured, not assumed: `boot_test.py --module-mib N` boots a copy of the ISO with a stamped module, and the kernel checks the stamp on every 4 KiB page. CI runs this under TCG with guest RAM of the module size plus 2 GiB (at least 3 GiB). Load times vary by about a third between runs on shared runners; these are one run each:

   | Module | SeaBIOS, TCG (CI) | SeaBIOS, KVM | OVMF, TCG (CI) | OVMF, KVM |
   | --- | --- | --- | --- | --- |
   | 64 MiB | ok, 2.9 s | ok, 4.1 s | ok, 3.4 s | ok, 3.9 s |
   | 640 MiB (Qwen3-0.6B Q8_0) | ok, 35.2 s | ok, 41.2 s | ok, 47.3 s | ok, 38.4 s |
   | 1024 MiB | ok, 45.4 s | ok, 66.1 s | ok, 55.4 s | ok, 61.6 s |
   | 1536 MiB | ok, 85.6 s | ok, 99.3 s | ok, 62.2 s | ok, 92.1 s |
   | 2047 MiB | ok, 117.7 s | ok, 132.2 s | | |
   | 2048 MiB | **fails**: `error: premature end of file /boot/test.mod.` | not run | ok, 109.7 s | ok, 123.1 s |

   The KVM columns are `scripts/pve-kvm-test.sh` on a Ryzen 7 3800X Proxmox node, guest in plain QEMU (`--profile qemu`), the time between GRUB's "loading" and "loaded" echoes. KVM does not make the module load faster: both firmwares read the CD-ROM a sector at a time through port I/O, and under KVM every port access is a VM exit to QEMU, which costs about what TCG spends emulating it. The load runs at about 16 MiB/s either way, and those runs boot from IDE (`-cdrom` on i440fx).

The controller is the whole story. On q35 the same CD-ROM or disk sits on an AHCI port, which the firmware drives with DMA:

   | 640 MiB module, KVM, q35 (`pve-q35` profile) | load |
   | --- | --- |
   | GRUB x86_64-efi from the ISO | 1.4 s |
   | native EFI stub from the FAT32 image | 1.8 s |
   | native EFI stub, i440fx IDE disk (`qemu` profile) | 62.5 s |

   A VM that loads the model as a firmware module uses machine type q35. On Proxmox: `qm set <vmid> --machine q35`.

   When that module is absent, a disk whose first sector is the load header from `tools/pack_disk.py` is the other way in. The header is three little-endian u64s: the magic `LLMLOAD1`, the payload length, and the first payload sector. The kernel reads the payload 4 MiB at a time straight into the RAM the engine uses and registers it as the module named `model`. A module that is already present wins, so the test image is unchanged. One ordinary store per cache line follows the read. A device write alone does not allocate a cache line, and the weights then run slower than a copy the CPU made. This is not a filesystem. On the 216 MiB bench image the firmware module reaches the prompt in 6.4 s and the headered disk in 0.6 s; prefill and decode do not move.

   GRUB on BIOS cannot load a module of 2 GiB or more. It fails as a short read, not as out of memory, which fits a signed 32-bit read size in the i386-pc build (not confirmed in GRUB's source). The EFI build loads 2048 MiB. A 1 GiB module was placed at `0x12a000` (BIOS) and `0x1780000` (UEFI), right after the kernel.

   So the module path holds the 0.6B Q8_0 with room on both firmwares. Anything at or past 2 GiB needs UEFI, a native EFI stub, or the NVDIMM path. Two consequences for the phases that follow:

   - GRUB puts the module right after the kernel image, so anything past about 1 GiB of module crosses `0x40000000`. Today that is only the identity map. When phase 4 remaps that gigabyte for the guest window, the kernel loses its identity view of those module bytes. Either the guest window moves (it is virtual, it does not have to sit inside the identity map), or the module is mapped at its own virtual range before the window exists.
   - The Multiboot2 memory map reports module bytes as usable RAM (3071 of 3072 MiB usable in the 1 GiB run). The phase-2 page allocator must carve out every module range, the kernel image, and the Multiboot info before it hands out a frame.

   Do not pad the ISO with the weights. Sizes above 2048 MiB have not been measured on UEFI.

2. **NVDIMM**, for a blob past that ceiling. This is how the inspiration maps a 2.5 GiB Q8_0 file: a read-only `memory-backend-file` plus an `nvdimm` device, with `maxmem` large enough to cover RAM plus the device. The guest discovers the range from ACPI NFIT. Do not hardcode a guest physical address. Proxmox can pass the same device through `qm set <vmid> --args` once this exists. Phase 1 has no NFIT parser and no NVDIMM.

3. **A GPT partition on USB or NVMe**, for the laptop, where there is no NVDIMM and a 610 MiB module may or may not survive GRUB. FAT32, so the file can be copied on from another OS. A tiny read-only FAT32 reader plus xHCI mass storage, then NVMe if the weights live on the internal drive. This is phase 12, and it is a lot of driver. It is not a reason to invent a RAM disk now.

The kernel will not grow a full GGUF parser. The host packer (`tools/pack_model.py`, with a 150-line GGUF reader in `tools/gguf.py`) turns the Q8_0 GGUF into the flat image `include/llm.h` describes: a header (shape, special tokens, offsets), each Q8 matrix as a scale array then a quant array, the norms as f32, a precomputed RoPE table, and the tokenizer as raw bytes per token plus a merge table sorted by pair. Qwen3-0.6B packs to 645.5 MiB. The in-kernel quantizer accepts one layout, **Q8_0**: groups of 32 int8 values with an fp16 scale, weight = int8 × scale. That is the default path. There is no fp32 weight image, so nothing in the kernel is compared against the original bf16. `quant 4` builds a second copy at open (nibble in -8..7 stored as nibble+8, scale = max-abs/7). The tied embedding keeps an fp32 scale, because it is also the output head. Every other matrix stores that scale as fp16 and rounds the codes against the fp16 value. It is not Q4_K and not bit-identical. `quant 2` builds another copy: codes 0..3, value = (code - 1) × scale, scale = max-abs/2 stored as fp16, eight bytes per 32 weights. The product is one unsigned madd of those codes, minus the activation sum. It is Q2_0-style, not the GGML block, and not bit-identical. `quant 8` reopens the packed path.

The block family is Qwen3: RMSNorm, grouped-query attention, SwiGLU. Qwen3-0.6B and Qwen3-1.7B share it, so a step up in size is not a second inference engine. The inspiration fine-tuned MiniCPM5-2B. That model is a different block, and supporting it doubles the kernel. We do not start there. See `docs/TRAINING.md` for the fine-tune.

AVX2, FMA, and F16C are the fast path, turned on later: clear `CR0.EM` and `CR0.TS`, set `CR0.MP` and `CR0.NE`, set `CR4.OSFXSR`, `CR4.OSXMMEXCPT`, and `CR4.OSXSAVE`, then set `XCR0`. Phase 1 is compiled with `-mgeneral-regs-only` and does not touch XMM. One core first. SMP matmul is an optimization after the results match a host reference. The inspiration's ~37 tok/s decode is a hand-scheduled NASM kernel on a large EPYC. A C kernel on QEMU TCG will not post that number. On a host with AVX2, the same order of magnitude is the goal.

RAM: the 0.6B Q8_0 weights are about 610 MiB. The context cap is the rope table, 4096, which holds a full Pong listing plus the chat prefix. A 2 GiB VM holds the weights. A 1.7B Q8_0 is around 2 GiB of weights and wants 4–8 GiB. A 7B model makes CPU decode in this kernel worse and does not fix a missing ABI. Don't plan one.

## Inference

`kernel/llm/` is the engine: `qwen3.c` (the forward pass and sampling) and `tokenizer.c`. It is the only code in the kernel built with vector instructions (`-march=x86-64-v3`: AVX2, FMA, F16C). Everything else stays `-mgeneral-regs-only`, so interrupt handlers never touch vector state and need not save it, and the API in `include/llm.h` takes no floats, so integer-only code can call it. `hal_fpu_init` turns on SSE and, through `XCR0`, AVX when the model is present; without AVX2 and FMA the model is not loaded and the shell says why (on Proxmox: CPU type `host`).

- **Weights in place.** The image is a boot module; nothing is copied. Each matrix product quantizes the activations to Q8 per 32-block (scale rounded to fp16, as GGML does) and runs AVX2 integer dot products: `|x|` is computed once per activation, so a weight block costs one `sign`, one `maddubs`, one `madd`, a convert, and an FMA. Decode goes one weight row at a time with two accumulators, which keeps the hardware prefetcher on one sequential stream (16.4 GB/s of weights from one core; four rows per pass managed 11.8, and software prefetch made every variant slower).
- **Batched prefill.** A prompt goes through in batches of 32 tokens, so each weight row is fetched from memory once per batch and reused from L1; four tokens share each weight-block load. Every token keeps decode's accumulation order, so a batch produces bit-identical logits to one token at a time (`llm_host prefillcheck`, also in `make test-llm`). SiLU and the softmax use an eight-lane `exp` that matches the scalar one bit for bit.
- **Decode.** On a one-token step the gate and up projections share one activation pass. Each keeps the even/odd block accumulators of the one-token loop, so the logits stay identical to two separate products. With more than one CPU up, each matrix is split by rows (chunks of 16, so neighbors do not share a cache line). One CPU takes the tail and is the same loop as before, so the logits stay bit-identical. The application processors are brought up from the page at `0x8000` and never enable interrupts.
- **4-bit weights.** `quant 4` requantizes every matrix, including the tied embedding, into the copy described above and reopens the model. Activations stay Q8. The default packed path is unchanged, and `make test-llm` still requires its tokens to match the host bit for bit. The 4-bit path is checked two ways: `llm_host quantcheck` prints the max absolute logit gap against the packed path (teacher-forced on the packed tokens) and the greedy mismatches on the fixed `llmtest` ids and the `llbench` prompt, and the guest `quant 4` then `llmtest` must match the host's 4-bit tokens. On the random tiny model that gap is 1.300 and 87 of 89 greedy tokens differ, because the margins are smaller than the rounding. On the packed 0.6B the same two prompts (24 llmtest steps plus the 65 llbench tokens) reach a max absolute logit gap of 11.538, and 30 of 89 greedy tokens differ. Seven of those are the llbench prompt.
- **2-bit weights.** `quant 2` requantizes every matrix into the copy described above and reopens the model. Activations stay Q8. The default packed path is unchanged. `llm_host quantcheck2` prints the same two figures as `quantcheck`, and the guest `quant 2` then `llmtest` must match the host's 2-bit tokens. On the random tiny model that gap is 2.258 and 87 of 89 greedy tokens differ. On the packed 0.6B the same two prompts reach a max absolute logit gap of 33.572, and 89 of 89 greedy tokens differ. All 65 of the llbench tokens differ, including the first. The negative code only reaches -scale while the positive code reaches +2×scale, so a large negative weight is clipped.
- **Benchmark.** The shell command `llbench` times one fixed prompt ("The capital of France is") at temperature 0 and seed 1. It prints guest ticks to the shell prompt, microseconds from kernel entry to that prompt, time to the first token, prefill rate, decode rate over the next 64 tokens, peak bytes (the weight image plus the engine's allocations, including KV chunks taken by the run), the context, the KV bytes actually resident, and the CPU count. `make test-llm` checks those greedy tokens against the host. The harness also records wall time from guest start to the `you>` prompt.
- **The block.** RMSNorm, Q/K/V, per-head RMSNorm on Q and K (Qwen3's `q_norm`/`k_norm`), NeoX RoPE from the table, grouped-query attention (16 query heads over 8 KV heads) with an f16 KV cache, output projection, SwiGLU. Tied embeddings are the output head.
- **Tokenizer.** Qwen2's byte-level BPE: the pre-tokenizer regex done as hand-written rules (UTF-8 bytes count as letters), then merges by rank through a binary search of the merge table.
- **Context.** Chosen at boot from free memory, up to the RoPE table (4096). The cache stores f16, so a full 4096 is the 448 MiB that 2048 floats used to, and a 4 GiB VM is allowed that ceiling. `llm_open` does not allocate it. The first write of a position takes a chunk of 256 positions for that layer, for K and for V. On the 0.6B model, `llbench` at context 4096 keeps 28 MiB resident instead of 448 MiB, and the reported peak drops by the same amount. The shell's warm snapshot is a separate buffer and is not part of that peak. The allocator only hands out memory below 4 GiB for now, so RAM above that is unused. There is no SSE2 path: the engine is built for AVX2, FMA, and F16C, and a second copy of the hot loops would have to stay off that path. A CPU without them still gets the refusal at load.

Checked three ways:

| Check | Result |
| --- | --- |
| Tokenizer against `llama-tokenize` (llama.cpp b13002), 14 strings: contractions, whitespace runs, digits, punctuation, emoji, accents, a URL | 14 of 14 identical |
| Greedy generation against `llama-completion --temp 0`, 6 prompts, 60 to 80 tokens | 5 identical; the 6th splits at a near-tie (top-2 logit margin 0.075) |
| The kernel's `llmtest` against `build/host/llm_host` (same engine, hosted), `make test-llm` on a tiny random model, in CI under TCG `-cpu max` | identical tokens and logits |

Speed, one core of a Ryzen 7 3800X, measured the way `llama-bench` measures (`llm_host bench`: a 128-token prompt, then 64 decode steps from an empty context), against llama.cpp b13002 on one thread of the same core:

| | this engine | llama.cpp |
| --- | --- | --- |
| decode (tg64) | 24.4 tokens/s | 22.0 tokens/s |
| prefill (pp128) | 73.8 tokens/s | 78.9 tokens/s |

Inside the kernel under KVM, `ask` reports 23.4 tokens/s decode and 69 to 72 tokens/s prefill. Where the prefill gap is: register pressure. Keeping decode's two accumulators per token (for bit-identical logits) leaves room for a 4-token tile; a 2-row by 4-token tile without that constraint, an eight-block vector scale, and walking the four tokens by pointer instead of by index were all slower or inside the noise. Attention on the benchmark prompt is a few milliseconds. The headered disk reaches the prompt in about a second with the 645 MiB image.

The shell: `ask TEXT` answers one question; `chat` keeps a conversation in the KV cache until `/reset` (Esc on an empty line leaves); `temp N` sets the temperature in thousandths (0 is greedy; the default is Qwen3's recommendation for non-thinking mode, 0.7 with top-k 20 and top-p 0.8). Answers stream as they decode; Esc stops one. The chat template puts an empty `<think></think>` block before the answer, which is Qwen3's switch for answering without a reasoning trace.

## Tools the model writes

`agent` in the shell runs the model with tool calls, in Qwen3's own format: the tool schemas go in the system prompt inside `<tools>`, the model answers with `<tool_call>{"name": ..., "arguments": ...}</tool_call>`, and each result goes back as a `<tool_response>` turn, at most six rounds per message. The chat-template text has its special tokens spliced in as single ids (`<tool_call>` is one token in Qwen3's vocabulary); user text and tool results are encoded as plain text.

The tools (`kernel/tools.c`) let the model extend itself:

- `define_tool(name, description, listing, examples)`: the listing is assembled, scanned, and test-run in the ring-3 sandbox. It is kept only if it halts cleanly and returns the expected value for every `[a, b, c, expected]` example. Otherwise the model gets the repair loop's description of the failure (line, vector, hint) or the example that failed, and can try again. Defining an existing name replaces it: that is how it edits its own tools.
- `call_tool(name, a, b, c)`: runs a defined tool in the sandbox with a, b, c in `rdi`, `rsi`, `rdx`; the result is the `rdi` it passes to `halt_guest`. A call that names an unknown wrapper but carries a defined tool's name in its arguments is treated as `call_tool` (small models invent wrapper names).
- `list_tools`, `show_tool`, `delete_tool`.
- `remember(note)`, `forget(n)`, `set_instructions(text)`: the model's own notes (16) and standing instructions, added to its system prompt from the next `/reset` on, after the fixed rules (so it cannot edit away its tool-calling instructions) and as plain text (so it cannot inject template tokens). The working copy is RAM, so `/reset` keeps them. A mirror sits in two pages outside the image, at a fixed physical address the allocator does not hand out: a reboot reloads the image and clears `.bss`, then reads the mirror back. A power cycle finds that page empty. A module or a firmware reservation that already covers the page wins, and the notes stay RAM-only for that boot. Asked to remember a name, the 0.6B model calls `remember`, and after `/reset` answers "What is my name?" from the note, the question it fails in plain `chat`.

Nothing a tool does leaves ring 3. `toolcall JSON` in the shell runs one call without the model; the boot test drives 21 of them (define, call, an assembler error, a timeout, a null dereference, a redefinition, a failed and a passing example check, show, list, delete, malformed JSON).

With the 0.6B base model under `temp 0`, asked to "define a tool named add3 that returns a + b + c, then call it": it writes a correct listing first time (14 bytes), and when asked to change it to `a * b + c` it redefines and calls it correctly (result 42). It also invents wrong arithmetic in its replies instead of reporting the tool's result, and seldom supplies examples on its own. That is the gap the fine-tune is for.

## Assembler

The assembler is `kernel/asm.c`, one freestanding C file with no allocation (the caller owns every buffer). It builds on the host (`make asm-test`, through `tools/asmc.c`) and is linked into the kernel unchanged. Bugs in the encoder show up as a diff, not as a triple fault. `scripts/asm_test.py` checks it four ways:

- **Against NASM, instruction by instruction.** A generated corpus of 3,420 single instructions covering every operand form, size, register (including the REX-only byte registers and r12/r13 addressing quirks), and immediate edge (0, ±1, ±128, 2^31, 2^32, 64-bit). The encoder makes NASM's choices (shortest immediate form, the accumulator short forms, `D1` for a shift by one, `mov r32, imm32` for a non-negative 32-bit value, `imm64` for a label), so the bytes are equal, not just equivalent.
- **Against NASM, whole programs.** `tests/asm/*.s` are rewritten for NASM with the code and data windows as section `vstart`s and the trampoline addresses spelled out, so label arithmetic, data references, branches in both directions, and ABI calls are checked too.
- **Golden bytes.** The same programs against checked-in `tests/asm/*.hex`.
- **Errors.** `tests/asm/errors.txt`: source that must be rejected, and the message it must produce. These messages are what the model sees, so they are tested like output.

Two passes: the first sizes every line and places labels, the second encodes. A label always takes a 32-bit form (rel32 branches, disp32, imm64 for `mov r, label`), so sizes never depend on label values and the passes cannot disagree; if they do, that is an error, not shifted code.

The dialect the model is trained to emit:

- One instruction per line. `;` comments. Blank lines ignored.
- The entry label is `start`.
- Names it may `call` are the ABI below, and nothing else. The assembler resolves them. The model does not emit raw trampoline addresses.
- Registers: `rax`–`r15`, their 32-bit halves (`eax`, `r8d`), and their low bytes (`al`, `sil`, `r8b`). No 16-bit or high-byte registers, no `rip`.
- Addressing: `[reg]`, `[reg+disp]`, `[reg+reg*scale+disp]`, `[label]`, `[label+reg*scale]`. Labels are absolute addresses in the guest windows, which are below 2 GiB, so a label is a disp32, not a `rip` offset. A memory operand without a register partner takes `byte`, `dword`, or `qword`.
- `name equ value` for constants, defined before use.
- Mnemonics: `mov`, `lea`, `movzx`, `movsx`, `movsxd`, `add`, `sub`, `and`, `or`, `xor`, `cmp`, `test`, `inc`, `dec`, `neg`, `not`, `shl`/`sal`, `shr`, `sar` (immediate count only), `imul` (two- and three-operand), `div`, `idiv`, `cqo`, `cdq`, `jmp`, every `jcc` alias, `call`, `ret`, `push`, `pop`, `nop`. `cqo` is there because `idiv` is useless without it.
- Data: `db` / `dw` / `dd` / `dq` (numbers, labels, `"strings"` in `db`) and `resb` / `resq`, placed in the guest data window whatever their position in the file. A label binds to the window of the next statement.

`div` and `idiv` stay legal because a raycaster needs them and `#DE` is a repair case we want in the training set.

Rejected at encode time, even if a mnemonic sneaks through: `int`, `iret`, `syscall`, `sysret`, `sysenter`, `cli`, `sti`, `hlt`, `in`, `out`, `lgdt`, `lidt`, `ltr`, `mov` to or from a control or debug register, `wrmsr`, `rdmsr`, `invlpg`, `swapgs`, `ud2`, `int3`. The scan is on the bytes, after assembly, before the page loses write and gains execute. A hit is an assembler error returned to the model, not a guest that runs.

The assembler records `{code_off, code_len, source line}` for every instruction. The fault handler binary-searches that table. Programs are small, so a patch reassembles the whole listing. We do not poke bytes in a live page.

## Sandbox

Ring 3, separate from the kernel by the page tables above, not by hoping the model behaves.

- Code at `0x40000000`, up to 1 MiB, user, present, executable, not writable.
- Data and BSS at `0x40100000`, up to 1 MiB, user, present, writable, not executable.
- Stack at `0x40200000`, 64 KiB, same policy as data, growing down.
- One RX page of trampolines, kernel-written, mapped user. Each slot is `mov eax, imm; int 0x80; ret`. The assembler points `call putpixel` at a slot. The model never emits `int`.

Transition: assemble into the data pages (they are not executable), run the forbidden-encoding scan, copy the code into the code window, drop write on the code pages, set NX on the data pages, reload `CR3`, `iretq` into `start`. A TSS with `RSP0` is what makes the `int` and the faults land back in the kernel. The guest is preempted. If it runs for 2 seconds of ticks without calling `vsync`, that is a fault with a synthetic vector the repair prompt calls `timeout`. Games pace themselves by calling `vsync`. A tight loop is not a hang of the kernel.

`EFER.NXE` is set before any of those PTEs exist. Phase 1 leaves it clear on purpose.

As built (`arch/x86_64/sandbox.c`, `sandbox_asm.asm`, `kernel/guest.c`):

- A GDT in C replaces the boot one: kernel code and data at `0x08`/`0x10`, user data and code at `0x18`/`0x20` (DPL 3), and a 64-bit TSS whose `RSP0` is a dedicated 16 KiB trap stack. The TSS has no I/O bitmap, so every port faults in ring 3. Only vector `0x80` has a DPL-3 gate. `EFER.NXE` is set at boot, and SMEP and SMAP when the CPU has them.
- The window is mapped only while a guest runs. The first two 2 MiB PDEs of the gigabyte at `0x40000000` switch to two 4 KiB page tables (code and data; stack and trampolines), and `U/S` is set on the PML4 and PDPT entries that lead there. On exit the identity PDEs come back. The kernel's own 2 MiB PDEs never carry `U/S`, so the identity map stays supervisor-only and the guest has no alias to kernel memory. Frames come from the page allocator and are filled through the kernel's supervisor alias; the guest's view of a frame is never writable and executable at once. Unused code bytes are `0xCC`.
- `sandbox_enter` saves the kernel's callee-saved registers and `RSP`, zeroes every general register, and `iretq`s to `start` with `IF` set. A trap that ends the guest calls `sandbox_leave`, which drops the trap frame and returns from `sandbox_enter` with the exit reason, like `longjmp`. Exits: `halt_guest`, a fault (vector, error code, `CR2`, `RIP`, and the source line from the line table), the 2-second no-`vsync` watchdog (checked on timer ticks that land in ring 3), or Esc.
- `vsync` waits for the next 100 Hz tick with interrupts on, so a game runs at up to 100 frames per second.

`run NAME` in the shell assembles one of `guest/*.s` (embedded at build time) and runs it; `pong` runs `guest/pong.s`. The guest's picture stays up until a key is pressed. The boot test proves the policy rather than trusting it. Each `guest/bad_*.s` breaks one rule, and must die with exactly the expected report:

| Program | Breaks | Report |
| --- | --- | --- |
| `bad_wx` | writes its own code | `#PF` err `0x7`, `cr2 0x40000000`, line 4 |
| `bad_nx` | jumps into its data | `#PF` err `0x15` (instruction fetch), `cr2 0x40100000` |
| `bad_kernel` | reads `0x100000` through the identity map | `#PF` err `0x5`, `cr2 0x100000`, line 4 |
| `bad_fb` | writes the framebuffer directly | `#PF` err `0x7`, line 5 |
| `bad_div` | divides by zero | `#DE`, line 6 |
| `bad_loop` | spins without `vsync` | timeout after 2 s, on the loop's line |
| `bad_stack` | recurses past 64 KiB | `#PF` err `0x6`, `cr2 0x401ffff8` |

Pong is the `run_ok` oracle: the test checks that `w` moves the left paddle up (by screendump, not by trusting the guest), that it runs without a fault, and that `q` halts it. With `BOOT_TEST_PONG_SECONDS=60` under KVM: 60.1 s, 6,007 frames, no fault.

## App ABI

System V. Integer arguments in `rdi`, `rsi`, `rdx`, `rcx`, `r8`, `r9`. Return in `rax`. These numbers are the `int 0x80` service ids. They are stable, because the training set will hard-code the names.

| Call | id | Arguments | Returns |
| --- | --- | --- | --- |
| `putpixel` | 0 | x, y, `0xRRGGBB` | |
| `fillrect` | 1 | x, y, w, h, color | |
| `getkey` | 2 | | ASCII, or 0 |
| `vsync` | 3 | | |
| `ticks` | 4 | | monotonic counter |
| `rand` | 5 | | uint32 |
| `fb_width` | 6 | | pixels |
| `fb_height` | 7 | | pixels |
| `halt_guest` | 8 | | does not return |
| `map_w` | 9 | | cells |
| `map_h` | 10 | | cells |
| `map_cell` | 11 | x, y cell | 0 if empty, else `0xRRGGBB` with bit 24 set for a door |
| `spawn_x` | 12 | | 16.16 cell position |
| `spawn_y` | 13 | | 16.16 cell position |
| `spawn_ang` | 14 | | 0..255. 0 faces +x, 64 faces +y |
| `door_open` | 15 | cell column, cell row | 1 if that cell was a door and is now empty |
| `sprite_n` | 16 | | how many sprites |
| `sprite_x` | 17 | index | 16.16 cell position |
| `sprite_y` | 18 | index | 16.16 cell position |
| `sprite_rgb` | 19 | index | `0xRRGGBB`, the down color after `sprite_hit` |
| `sprite_hit` | 20 | index | 1 if that sprite was up and is now down |

Ids already in a training set do not move. New calls are appended. `sprite_hit` is one of those. The training prefix still ends at `sprite_rgb`.

`getkey` is non-blocking. The guest does not know the resolution; it asks. Colors are `0xRRGGBB` and the kernel packs them into the framebuffer format. A guest that writes the framebuffer pointer directly takes a page fault, which is the lesson the repair loop is for.

The map is the kernel's (`kernel/world.c`). A listing reads it with `map_cell` and does not embed the grid. Out of range is a wall, so a ray ends. Bit 24 marks a door. The column generation draws the low 24 bits. `door_open` clears that cell, and the next `map_cell` returns 0. The column copies the grid at the start of `ray` and reads the copy. `door_open` still clears the kernel cell, and the column clears its copy of that cell. Sprites are not cells. `sprite_n`, `sprite_x`, `sprite_y`, and `sprite_rgb` describe them. `sprite_hit` marks one down, and the next `sprite_rgb` returns the down color; a second hit returns 0. `world_reset` runs at the start of `ray`, so the doors are shut and the enemy is up again. `spawn_x` and `spawn_y` are the player start in 16.16 cell units, one cell being 65536. `ray` concatenates `ray_column`, `ray_door`, `ray_sprite`, and `ray_shot`, in that order, and runs that listing. The column calls `more_keys` and `draw_sprites`. The door owns `more_keys` and sends any other key to `shot_key`.

```asm
start:
    mov rdi, 40
    mov rsi, 40
    mov rdx, 80
    mov rcx, 24
    mov r8, 0xF0A202
    call fillrect
    call vsync
    call halt_guest
```

The smoke test for that program is a screendump with a count of amber pixels, not a human looking at it.

## Repair loop

On `#PF`, `#UD`, `#GP`, `#DE`, or the timeout, the kernel records the vector, the error code, `CR2` when it is a page fault, `RIP`, and the source line from the line table. It does not try to skip the instruction. The guest is dead. The prompt back to the model is short and concrete:

```
program failed.
line 12: mov eax, [rbx]
vector PF  cr2 0x0
only the data window at 0x40100000 and the stack at 0x40200000 are writable.
emit a replacement for line 12, nothing else.
```

Cap the loop at 6 rounds. If the sixth fault still fires, print the last fault and return to the shell. A patch is a line replacement, then a full reassembly, then the same W^X transition. The line table stays aligned with the bytes because nothing edits the bytes in place.

The pairs this loop produces are the repair half of the training set. The shape is in `docs/TRAINING.md`. Real `#PF` and `#DE` pairs come from the sandbox, not from a Python guess.

As built (`kernel/repair.c`): `repair NAME` runs a listing at most 6 times. A run that halts, or reaches 300 `vsync`s without a fault (`run_ok`), ends the loop. Otherwise the kernel prints the prompt above, built from the fault (or the assembler's message, which counts as a failed round), and asks a `patch_fn` for a line. The patch replaces that line, keeping its indentation, and the whole listing is reassembled and run again; nothing edits bytes in place. Until there is a model, patches are scripted: `;patch N: text` lines at the end of a listing, used one per failed round (`;patch : text` means the line the failure names). The model replaces the script behind the same function.

Every applied patch is written to serial as `repair-pair {json}`, the record in `docs/TRAINING.md` plus `repair_prompt`, `repair_line`, `round`, and `fixed`. `fixed` is strict: the patched listing then ran clean. A patch that trades one fault for another is recorded but is not a training target.

`load` reads a listing from the console until a line `.end` and makes it program `user`, which is how a host feeds the loop. `make repair-pairs` (`scripts/repair_pairs.py`) breaks one `mov reg, imm` line of each seed at a time (a null dereference through `r15`, a divide by `r15`, a write into the code window, an unknown label, an excluded register), loads it with the original line as its patch, and collects the pairs into `training/out/`. On the current seeds: 55 pairs, every one producing the failure it was built for, all fixed.

The boot test checks the loop itself: `bad_wx` takes two patches (the first one does not assemble, which is the second round's prompt), `bad_stubborn` stops at round 6 with five unfixed pairs, and a broken listing sent with `load` comes back as one fixed pair with the right fault.

## Roadmap

Generating a whole Doom as one assembly listing from a 0.6B model will not work. The inspiration's result is the calibration: a fine-tuned 2B model writes Flappy-sized programs, on the order of 200 instructions, after reinforcement learning against a live QEMU oracle, and supervised fine-tuning alone compiled none of a 32-prompt holdout. Pong is the first program the model is allowed to be proud of. Flappy is the second, and it wants the fine-tune, not the base checkpoint. A raycaster is several generations the kernel links. A Doom-like is that plus an entity and a weapon, on a map we drew. A 7B model does not repair a missing ABI, and it makes CPU inference in this kernel worse. Stay in the Qwen3 family.

The corpus is original programs written against the ABI. It is not id's source and it is not a WAD.

1. **Boot scaffold.** Done. Hybrid BIOS/UEFI ISO, long mode, framebuffer console, PS/2 and serial, prompt. `arch/x86_64` behind `hal.h`. Identity map plus `arch_map_physical`.
2. **Boot protocol and memory.** Done. A native UEFI entry that fills `boot_info` from GOP and the EFI memory map and calls `kernel_main`. Page allocator. Load a Multiboot module and print its size. APIC timer behind `hal_ticks`. The 8259 path stays for GRUB-on-BIOS until nothing uses it. The AP trampoline page at `0x8000` stays reserved.
3. **Host assembler.** Done. The dialect above, golden bytes for the seed programs, the forbidden-encoding scan. No kernel changes required to land this.
4. **Ring-3 sandbox.** Done. The windows, the TSS, the trampoline, `iretq`. A hand-written Pong runs for 60 seconds, paddles answer the keyboard, the ball is not a fault. This is the `run_ok` oracle. The model is not involved.
5. **Repair loop.** Done. Scripted patches, not a model. Faults print the line and `CR2`, the listing is reassembled, the cap is enforced. This is what emits real repair pairs.
6. **CPU inference.** Done. Qwen3-0.6B Q8_0, one core, AVX2, the flat image from the packer, loaded as a module if GRUB can hold it. Token stream on the console. No games yet.
7. **Fine-tune.** The corpus, the full Qwen3-0.6B trainer, the Q8_0 export, and the packer are in the tree (`scripts/flywheel.py`, `training/train_sft.py`, `training/export_q8.py`). The oracle is phase 3 plus phase 4, and the repair pairs are phase 5. Closing the phase means a CUDA checkpoint whose holdout `assemble_ok` and `run_ok` beat the base model. The first measured run did that. The numbers are in `docs/TRAINING.md`. Pong `smoke_ok` is still open.
8. **Model-written Pong.** `scripts/eval_holdout.py` scores `smoke_ok` on the held-out prompts, which are frozen in `training/holdout.py` and rejected from the corpus by a 5-word gram check. The curriculum target for that predicate is `training/seeds/volley.s`, and the flywheel keeps a game only when the same judge passes. The milestone is not closed until a fine-tuned checkpoint, packed into the ISO, passes that bar. The hand-written guests are the judge's self-test (`--self-test`), not the model.
9. **Flappy.** Same bar. Expect to need the fine-tune. If `smoke_ok` is still ~0 after a real data flywheel, that is the signal to full-fine-tune Qwen3-1.7B, not to jump to a 7B.
10. **Raycaster.** Done. The map, the DDA column, one sprite, and a door that opens are in. `kernel/world.c` is the grid (empty, a wall color, a door bit), the player start, and the sprite. `guest/ray_column.s` casts every column, copies the grid once, and draws a run of columns whose wall height matches within 8 pixels as one rectangle. A flat wall is one rectangle. `w`/`s`/`a`/`d` move. A step slides along a wall when the other axis is open. `guest/ray_door.s` answers `e` by clearing the door on the facing axis. `guest/ray_sprite.s` draws each sprite as a square billboard after the columns, in front of the wall it covers. The shot that changes the sprite landed in phase 11. A single prompt that emits the whole view is not the plan.
11. **Doom-like.** Done. Same link, plus `guest/ray_shot.s`. Original geometry, the phase 10 map, no IWAD. `f` (or space) is a hitscan along the facing: the nearest sprite within a quarter cell of that ray, with every crossed cell empty, is marked down and the billboard changes color. A diagonal step of that walk tests both side cells, so a corner does not hide a wall. From the spawn, facing the door, the enemy is one cell to the east, so that shot misses; five `d` taps bring it inside the radius. The boot test checks each stage in one run: the map on the opening view, three steps back and forward, five steps into the east wall and five back (eight extra forward steps must not stick), the enemy on the north view, the door opening, the miss, and the hit. A second run steps into the east wall at 45 degrees and checks that the free axis kept moving. One frame of the opening view is three `fillrect` calls, and the guest report counts them. "Playable" means WASD, a wall you cannot walk through, something you can shoot, and a door that opens. It does not mean shareware Doom compatibility. The enemy does not move, and there is no drawn weapon.
12. **Bare metal: Framework Laptop 13.** Below.
13. **Not scheduled: aarch64.** Below.

### Bare metal: Framework Laptop 13

The machine is a Framework Laptop 13, Intel or AMD. No serial number, no board revision, no claim about one CPU. The OS on it can be wiped. The first experiment is the phase-1 ISO on a USB stick, Secure Boot off, before any new driver. GRUB already programs GOP and hands us a framebuffer; the OVMF run is that path. If the internal keyboard shows up as an 8042, the prompt is usable that day. If it does not, we can see the prompt and cannot type, and that is the result that justifies xHCI rather than a surprise.

There is no dependable UART on this laptop. The COM1 driver is for QEMU and for a Proxmox serial socket. A USB serial adapter is a debug aid that itself needs xHCI, so it is not the bring-up console. The bring-up console is the GOP framebuffer. Keep GRUB until a native stub has drawn a character to that same buffer.

Drivers, in the order they unblock something:

| Driver | Why |
| --- | --- |
| Native UEFI stub, GOP, `ExitBootServices` | Drops GRUB once the framebuffer path is proven. Do not call runtime services after installing our page tables. Skipping `SetVirtualAddressMap` and abandoning runtime services is the simple choice. |
| 8042 probe | Internal keyboard on the EC, when the firmware exposes it. |
| xHCI + HID boot protocol | The ports, and the keyboard when the 8042 is absent. One controller, one port, then the rest. |
| xHCI mass storage | The USB stick that holds the model, once a module no longer fits. |
| FAT32, read-only, on a GPT partition | Copy the GGUF on from another OS. No journal, no writes. |
| ACPI: RSDP, XSDT, MADT, FADT, MCFG | LAPIC and I/O APIC from the MADT, reset register from the FADT, PCIe extended config from the MCFG. |
| APIC timer, then SMP | The APIC timer already replaces the PIT behind `hal_ticks`. Application processors are started from the page at `0x8000` and split matrix rows. |
| NVMe | The internal SSD. This machine is not AHCI. NVMe is how the weights survive without the stick. |

Out of scope: Wi-Fi, audio, the I2C touchpad, Thunderbolt enumeration past the xHCI the keyboard and the stick need, suspend.

Risks, in the order they will actually hurt:

- A wrong GOP mode or a native stub that exits boot services and then cannot draw is a blind boot. There is no serial fallback. Land the stub by drawing through GOP before `ExitBootServices`, and keep the GRUB ISO as the known-good stick.
- xHCI is the long pole, and a wedged controller takes the only boot device with it. Bring up HID on one port before mass storage, and do not put the only copy of the kernel on the device the driver is learning to read.
- Assuming the 8042 exists. It might. Probe, and have the USB path before calling the laptop done.
- The PIT and the 8259 are the wrong timers and the wrong interrupt controller on this SoC. The phase-1 code is allowed to keep them for QEMU. The laptop port uses the APIC. `hal_ticks` is the seam. Do not let the shell grow a PIT dependency.
- PCIe extended config (MCFG) is how NVMe and xHCI are found. Port I/O config space is not enough on this machine.
- Writing EFI variables, or calling runtime services, after our own `CR3` is installed. Don't.

### Future ports: aarch64 (Jetson Orin Nano, Raspberry Pi)

Out of scope for v1. The kernel stays x86-64. The porting surface is `include/hal.h` and `struct boot_info`: a framebuffer, a memory map, a module list, a poll for ASCII, a tick counter. Boot, the interrupt controller, and the assembler backend are arch code and live under `arch/`. An aarch64 port would be a new `arch/aarch64` (UEFI stub, GICv2 or GICv3, a generic timer, GPIO or USB for the keyboard) and a second assembler backend for AArch64, which is a different ISA and a different training set. The QEMU test, the sandbox, and the Qwen3 weights do not transfer to that backend. Nothing is built for the Jetson Orin Nano or the Raspberry Pi now. Do not put `#ifdef __aarch64__` in `kernel/`.
