# Phase 1 image. `make run` boots it in QEMU. `make image` is the ISO
# Proxmox and a USB stick both boot.

-include local.mk

ARCH    ?= x86_64
BUILD   ?= build
CC      ?= gcc
NASM    ?= nasm
QEMU    ?= qemu-system-x86_64
QEMU_MEM ?= 512M
QEMU_SMP ?= 2
QEMU_EXTRA ?=

ifeq ($(origin QEMU_DISPLAY), undefined)
  ifneq ($(DISPLAY),)
    QEMU_DISPLAY := -display gtk,zoom-to-fit=on
  else
    QEMU_DISPLAY := -display none
  endif
endif

# Pin the baseline ISA. Some distro compilers default to x86-64-v3 and emit
# BMI2/AVX2, which faults with #UD on QEMU's qemu64 and Proxmox's
# x86-64-v2-AES CPU types before the IDT exists, so the guest triple faults.
CFLAGS := -std=c11 -ffreestanding -fno-stack-protector -fno-pic -fno-pie \
	-fno-asynchronous-unwind-tables -fno-builtin -mno-red-zone \
	-mgeneral-regs-only -m64 -march=x86-64 -mtune=generic \
	-Wall -Wextra -Werror -O2 \
	-I include -I arch/$(ARCH) -MMD -MP

LDFLAGS := -nostdlib -static -z max-page-size=0x1000 \
	-T arch/$(ARCH)/linker.ld

C_SRCS := \
	kernel/main.c \
	kernel/console.c \
	kernel/shell.c \
	kernel/printf.c \
	kernel/string.c \
	kernel/font.c \
	kernel/mem.c \
	kernel/asm.c \
	kernel/guest.c \
	kernel/world.c \
	kernel/repair.c \
	kernel/model.c \
	kernel/tools.c \
	kernel/json.c \
	kernel/diag.c \
	arch/$(ARCH)/multiboot.c \
	arch/$(ARCH)/bringup.c \
	arch/$(ARCH)/paging.c \
	arch/$(ARCH)/hal.c \
	arch/$(ARCH)/serial.c \
	arch/$(ARCH)/irq.c \
	arch/$(ARCH)/apic.c \
	arch/$(ARCH)/sandbox.c \
	arch/$(ARCH)/idt.c \
	arch/$(ARCH)/ps2.c

# The model engine is the one part built with vector instructions (AVX2,
# FMA, F16C: x86-64-v3). Nothing else may use SSE: interrupt handlers do not
# save vector state. Its API takes no floats, so callers stay integer-only.
LLM_SRCS := kernel/llm/qwen3.c kernel/llm/tokenizer.c
LLM_OBJS := $(patsubst %.c,$(BUILD)/%.o,$(LLM_SRCS))
LLM_CFLAGS := $(filter-out -mgeneral-regs-only -march=x86-64,$(CFLAGS)) \
	-march=x86-64-v3 -fno-math-errno -I kernel/llm

# Guest listings, embedded as C strings (the shell's progs and run).
GUEST_SRCS := $(sort $(wildcard guest/*.s))
GUEST_C := $(BUILD)/gen/guest_progs.c

# The kernel's own source, for the model's read_source and propose_patch.
SELF_SRCS := $(sort $(wildcard kernel/*.c kernel/llm/*.c kernel/llm/*.h include/*.h \
	arch/$(ARCH)/*.c arch/$(ARCH)/*.h arch/$(ARCH)/*.asm arch/$(ARCH)/*.ld guest/*.s) Makefile)

C_OBJS := $(patsubst %.c,$(BUILD)/%.o,$(C_SRCS)) $(BUILD)/gen/guest_progs.o \
	$(BUILD)/gen/source_blob.o $(LLM_OBJS)
ASM_OBJS := $(BUILD)/arch/$(ARCH)/boot.o $(BUILD)/arch/$(ARCH)/idt_asm.o \
	$(BUILD)/arch/$(ARCH)/sandbox_asm.o
OBJS := $(ASM_OBJS) $(C_OBJS)
DEPS := $(C_OBJS:.o=.d)

ELF := $(BUILD)/llm-unikernel.elf
ISO := $(BUILD)/llm-unikernel.iso
EFI := $(BUILD)/BOOTX64.EFI
EFI_IMG := $(BUILD)/llm-unikernel-efi.img

# The native UEFI stub is a PE32+ app, so it is built with mingw-w64.
MINGW_CC ?= x86_64-w64-mingw32-gcc
EFI_CFLAGS := -std=c11 -ffreestanding -fno-stack-protector -fno-builtin \
	-mno-red-zone -mgeneral-regs-only -O2 -Wall -Wextra -Werror \
	-I include -I arch/$(ARCH)/efi
EFI_LDFLAGS := -nostdlib -Wl,--subsystem,10 -e efi_main -s

.PHONY: all image iso efi efi-img model-bin iso-model test-llm run test test-uefi test-native test-bringup \
	usb asm-test repair-pairs flywheel test-pipeline eval-self train-smoke clean

# The hybrid GRUB ISO is the default (`make`, `make image`, `make usb`).
# NATIVE_EFI=1 also builds the stub disk. `make efi-img` builds that disk alone.
NATIVE_EFI ?= 0
ifeq ($(NATIVE_EFI),1)
all: iso efi-img
else
all: iso
endif

image: iso

iso: $(ISO)

$(ISO): $(ELF) boot/grub/grub.cfg
	rm -rf $(BUILD)/isodir
	mkdir -p $(BUILD)/isodir/boot/grub
	cp $(ELF) $(BUILD)/isodir/boot/llm-unikernel.elf
	cp boot/grub/grub.cfg $(BUILD)/isodir/boot/grub/grub.cfg
	grub-mkrescue -o $(ISO) $(BUILD)/isodir

# The model. MODEL_GGUF (scripts/fetch-model.sh) -> MODEL_BIN, the packed
# image the kernel reads, then an ISO whose GRUB loads it as module "model".
# Boot that ISO on a q35 VM: the module loads in seconds over AHCI, and in
# about a minute over i440fx IDE.
MODEL_GGUF ?= models/Qwen3-0.6B-Q8_0.gguf
MODEL_BIN ?= $(BUILD)/model.bin
MODEL_ISO ?= $(BUILD)/llm-unikernel-model.iso

model-bin: $(MODEL_BIN)

# With MODEL_GGUF empty, MODEL_BIN is a prebuilt image used as it is.
ifneq ($(MODEL_GGUF),)
$(MODEL_BIN): $(MODEL_GGUF) tools/pack_model.py tools/gguf.py
	@mkdir -p $(dir $@)
	python3 tools/pack_model.py $(MODEL_GGUF) $@
endif

iso-model: $(MODEL_ISO)

$(MODEL_ISO): $(ELF) $(MODEL_BIN)
	rm -rf $(BUILD)/isodir-model
	mkdir -p $(BUILD)/isodir-model/boot/grub
	cp $(ELF) $(BUILD)/isodir-model/boot/llm-unikernel.elf
	cp $(MODEL_BIN) $(BUILD)/isodir-model/boot/model.bin
	printf '%s\n' 'set timeout=0' 'set default=0' 'insmod all_video' \
		'set gfxpayload=1024x768x32' '' 'menuentry "llm-unikernel with model" {' \
		'    multiboot2 /boot/llm-unikernel.elf' '    module2 /boot/model.bin model' \
		'    boot' '}' > $(BUILD)/isodir-model/boot/grub/grub.cfg
	grub-mkrescue -o $@ $(BUILD)/isodir-model

# The engine on the host, for checking it against llama.cpp.
$(BUILD)/host/llm_host: $(LLM_SRCS) tools/llm_host.c include/llm.h kernel/llm/llm_internal.h
	@mkdir -p $(dir $@)
	$(HOST_CC) -std=c11 -D_DEFAULT_SOURCE -O2 -march=x86-64-v3 -fno-math-errno -Wall -Wextra -Werror \
		-I include -I kernel/llm -o $@ $(LLM_SRCS) tools/llm_host.c

# The engine in the kernel against the engine on the host, on a tiny random
# model: no download, fast enough for CI under TCG. Its ISO has its own name
# so it never replaces the real model's.
test-llm: $(BUILD)/host/llm_host $(ELF)
	python3 tools/pack_model.py --synthetic $(BUILD)/tiny.bin
	$(BUILD)/host/llm_host $(BUILD)/tiny.bin prefillcheck 70
	$(MAKE) iso-model MODEL_BIN=$(BUILD)/tiny.bin MODEL_GGUF= MODEL_ISO=$(BUILD)/llm-unikernel-tiny.iso
	python3 scripts/llm_test.py

efi: $(EFI)

$(EFI): arch/$(ARCH)/efi/stub.c arch/$(ARCH)/efi/efi.h include/bootinfo.h
	@mkdir -p $(dir $@)
	$(MINGW_CC) $(EFI_CFLAGS) $(EFI_LDFLAGS) -o $@ $<

# A raw disk image with an EFI system partition: the stub as
# \EFI\BOOT\BOOTX64.EFI and the kernel ELF. Write it to a USB stick, or
# attach it to a VM. MODEL=path adds \boot\model.bin.
efi-img: $(EFI_IMG)

$(EFI_IMG): $(EFI) $(ELF) scripts/mkefiimg.sh
	sh scripts/mkefiimg.sh $@ $(EFI) $(ELF) $(MODEL)

$(ELF): $(OBJS) arch/$(ARCH)/linker.ld
	ld $(LDFLAGS) -o $@ $(OBJS)
	grub-file --is-x86-multiboot2 $@

$(BUILD)/arch/$(ARCH)/boot.o: arch/$(ARCH)/boot.asm
	@mkdir -p $(dir $@)
	$(NASM) -f elf64 -o $@ $<

$(GUEST_C): $(GUEST_SRCS) scripts/embed_guest.py
	python3 scripts/embed_guest.py $@ $(GUEST_SRCS)

$(BUILD)/kernel/llm/%.o: kernel/llm/%.c
	@mkdir -p $(dir $@)
	$(CC) $(LLM_CFLAGS) -c $< -o $@

$(BUILD)/gen/source_blob.c: $(SELF_SRCS) scripts/embed_source.py
	python3 scripts/embed_source.py $@ $(SELF_SRCS)

$(BUILD)/gen/source_blob.o: $(BUILD)/gen/source_blob.c
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD)/gen/guest_progs.o: $(GUEST_C)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD)/arch/$(ARCH)/sandbox_asm.o: arch/$(ARCH)/sandbox_asm.asm
	@mkdir -p $(dir $@)
	$(NASM) -f elf64 -o $@ $<

$(BUILD)/arch/$(ARCH)/idt_asm.o: arch/$(ARCH)/idt.asm
	@mkdir -p $(dir $@)
	$(NASM) -f elf64 -o $@ $<

$(BUILD)/%.o: %.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

QEMU_BASE := -machine pc -cpu qemu64 -m $(QEMU_MEM) -smp $(QEMU_SMP) \
	-vga std -nic none -boot order=d -no-reboot $(QEMU_EXTRA)

run: iso
	$(QEMU) $(QEMU_BASE) -cdrom $(ISO) -serial stdio $(QEMU_DISPLAY)

test: iso
	python3 scripts/boot_test.py --firmware bios

test-uefi: iso
	python3 scripts/boot_test.py --firmware uefi

# Missing 8042, missing ACPI, and one qemu-xhci, on SeaBIOS and OVMF.
test-bringup: iso
	python3 scripts/boot_test.py --firmware bios --profile qemu --bringup
	python3 scripts/boot_test.py --firmware uefi --profile qemu --bringup

# Write the hybrid ISO to a whole-disk USB stick. Without CONFIRM=yes this
# prints the plan and does not write. DEV is the disk, not a partition.
usb: iso
	@test -n "$(DEV)" || { echo 'usage: make usb DEV=/dev/sdX'; echo 'add CONFIRM=yes to overwrite that whole disk'; exit 1; }
	sh scripts/write-usb.sh "$(ISO)" "$(DEV)" "$(CONFIRM)"

# The guest assembler on the host: differential against NASM, golden bytes,
# expected errors, and the forbidden-encoding scan.
HOST_CC ?= cc
$(BUILD)/host/asmc: kernel/asm.c tools/asmc.c include/asm.h include/abi.h
	@mkdir -p $(dir $@)
	$(HOST_CC) -std=c11 -O2 -Wall -Wextra -Werror -I include -o $@ kernel/asm.c tools/asmc.c

asm-test: $(BUILD)/host/asmc
	python3 scripts/asm_test.py

# Real repair pairs from the sandbox into training/out/ (gitignored).
repair-pairs: iso
	python3 scripts/repair_pairs.py

# Phase 7 corpus. Oracle-filtered; the JSONL stays in training/out/.
flywheel: iso $(BUILD)/host/asmc
	python3 scripts/flywheel.py

# Assembler, leak gate, Q8 export, pack, prefill check. No qemu.
test-pipeline: $(BUILD)/host/asmc $(BUILD)/host/llm_host
	python3 training/test_pipeline.py

# The smoke_ok judge against the hand-written guests. Needs the ISO.
eval-self: iso
	python3 scripts/eval_holdout.py --self-test

# One CPU step of a tiny Qwen3, then Q8_0 and the packer. Not a real checkpoint.
train-smoke: $(BUILD)/host/llm_host
	test -s training/out/sft.jsonl || python3 scripts/flywheel.py --no-qemu
	uv run --project training python training/train_sft.py --smoke \
		--data training/out/sft.jsonl --out training/out/smoke-hf
	python3 training/export_q8.py --hf training/out/smoke-hf \
		--out training/out/smoke.gguf --vocab synthetic
	python3 tools/pack_model.py training/out/smoke.gguf training/out/smoke.bin
	$(BUILD)/host/llm_host training/out/smoke.bin prefillcheck 32

test-native: efi-img
	python3 scripts/boot_test.py --firmware uefi-native

clean:
	rm -rf $(BUILD)

-include $(DEPS)
