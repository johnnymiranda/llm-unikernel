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
	kernel/repair.c \
	arch/$(ARCH)/multiboot.c \
	arch/$(ARCH)/paging.c \
	arch/$(ARCH)/hal.c \
	arch/$(ARCH)/serial.c \
	arch/$(ARCH)/irq.c \
	arch/$(ARCH)/apic.c \
	arch/$(ARCH)/sandbox.c \
	arch/$(ARCH)/idt.c \
	arch/$(ARCH)/ps2.c

# Guest listings, embedded as C strings (the shell's progs and run).
GUEST_SRCS := $(sort $(wildcard guest/*.s))
GUEST_C := $(BUILD)/gen/guest_progs.c

C_OBJS := $(patsubst %.c,$(BUILD)/%.o,$(C_SRCS)) $(BUILD)/gen/guest_progs.o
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

.PHONY: all image iso efi efi-img run test test-uefi test-native asm-test repair-pairs clean

all: iso

image: iso

iso: $(ISO)

$(ISO): $(ELF) boot/grub/grub.cfg
	rm -rf $(BUILD)/isodir
	mkdir -p $(BUILD)/isodir/boot/grub
	cp $(ELF) $(BUILD)/isodir/boot/llm-unikernel.elf
	cp boot/grub/grub.cfg $(BUILD)/isodir/boot/grub/grub.cfg
	grub-mkrescue -o $(ISO) $(BUILD)/isodir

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

test-native: efi-img
	python3 scripts/boot_test.py --firmware uefi-native

clean:
	rm -rf $(BUILD)

-include $(DEPS)
