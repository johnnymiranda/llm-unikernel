; Multiboot2 entry. GRUB (BIOS or UEFI) jumps here in 32-bit protected mode
; with paging off. This file builds a 4 GiB identity map and enters long mode.
; A native UEFI stub will skip this file and call kentry's successor, kernel_main.

BITS 32

section .multiboot
align 8
mb_header:
    dd 0xe85250d6
    dd 0
    dd mb_header_end - mb_header
    dd -(0xe85250d6 + 0 + (mb_header_end - mb_header))

    align 8
    dw 5
    dw 1
    dd 20
    dd 1024
    dd 768
    dd 32

    align 8
    dw 0
    dw 0
    dd 8
mb_header_end:

; The native EFI stub (arch/x86_64/efi/stub.c) finds the 64-bit entry by
; this marker rather than by symbol, so it can load the same ELF GRUB loads.
align 8
    dq 0x003436554b4d4c4c ; "LLMUK64"
    dq _start64

section .data
align 4
mb_magic: dd 0
mb_info:  dd 0

section .rodata
msg_boot: db "llm-unikernel: multiboot entry", 13, 10, 0
msg_lm:   db "llm-unikernel: long mode", 13, 10, 0
msg_no64: db "llm-unikernel: CPU has no long mode", 13, 10, 0

section .boot
global _start
extern kentry
extern kentry_efi
extern __bss_start
extern __bss_end
extern __pages_start
extern __pages_end

_start:
    cli
    cld
    ; Multiboot2 leaves ESP undefined, so take our own stack before the first
    ; call. Zeroing .bss below clears this stack too; no frame is live then.
    mov esp, stack_top
    mov [mb_magic], eax
    mov [mb_info], ebx

    call serial_init32
    mov esi, msg_boot
    call puts32

    mov eax, 0x80000000
    cpuid
    cmp eax, 0x80000001
    jb .no64
    mov eax, 0x80000001
    cpuid
    test edx, 1 << 29
    jz .no64

    mov edi, __pages_start
    mov ecx, __pages_end
    sub ecx, edi
    shr ecx, 2
    xor eax, eax
    rep stosd

    mov edi, __bss_start
    mov ecx, __bss_end
    sub ecx, edi
    shr ecx, 2
    xor eax, eax
    rep stosd

    mov eax, pdpt
    or eax, 3
    mov [pml4], eax

    xor ecx, ecx
.pdpt:
    mov eax, ecx
    shl eax, 12
    add eax, pd
    or eax, 3
    mov [pdpt + ecx * 8], eax
    inc ecx
    cmp ecx, 4
    jb .pdpt

    xor ecx, ecx
    mov edi, pd
.pd:
    mov eax, ecx
    shl eax, 21
    or eax, 0x83
    mov [edi], eax
    mov dword [edi + 4], 0
    add edi, 8
    inc ecx
    cmp ecx, 2048
    jb .pd

    lgdt [gdtr]
    mov eax, pml4
    mov cr3, eax

    mov eax, cr4
    or eax, 1 << 5
    mov cr4, eax

    mov ecx, 0xC0000080
    rdmsr
    or eax, 1 << 8
    wrmsr

    mov eax, cr0
    or eax, 1 << 31
    mov cr0, eax

    jmp 0x08:lm_entry

.no64:
    mov esi, msg_no64
    call puts32
.hang32:
    cli
    hlt
    jmp .hang32

serial_init32:
    mov dx, 0x3F8 + 3
    mov al, 0x80
    out dx, al
    mov dx, 0x3F8
    mov al, 1
    out dx, al
    mov dx, 0x3F8 + 1
    xor al, al
    out dx, al
    mov dx, 0x3F8 + 3
    mov al, 0x03
    out dx, al
    mov dx, 0x3F8 + 2
    mov al, 0xC7
    out dx, al
    mov dx, 0x3F8 + 4
    mov al, 0x0B
    out dx, al
    ret

putc32:
    mov dx, 0x3F8 + 5
.wait:
    in al, dx
    test al, 0x20
    jz .wait
    mov dx, 0x3F8
    mov al, bl
    out dx, al
    ret

puts32:
    lodsb
    test al, al
    jz .done
    mov bl, al
    call putc32
    jmp puts32
.done:
    ret

align 8
gdt:
    dq 0
    dq 0x00AF9A000000FFFF
    dq 0x00CF92000000FFFF
gdt_end:

gdtr:
    dw gdt_end - gdt - 1
    dd gdt

align 8
gdtr64:
    dw gdt_end - gdt - 1
    dq gdt

BITS 64
; Entry from the native EFI stub: already in long mode on the firmware's
; page tables and GDT, interrupts off, rdi = struct boot_info * below 4 GiB.
; Take our own stack, tables, and GDT, then hand boot_info to C.
global _start64
_start64:
    cli
    cld
    mov r12, rdi
    mov rsp, stack_top

    mov rdi, __pages_start
    mov rcx, __pages_end
    sub rcx, rdi
    xor eax, eax
    rep stosb
    mov rdi, __bss_start
    mov rcx, __bss_end
    sub rcx, rdi
    rep stosb

    mov rax, pdpt
    or rax, 3
    mov [pml4], rax
    xor ecx, ecx
.pdpt64:
    mov rax, rcx
    shl rax, 12
    add rax, pd
    or rax, 3
    mov [pdpt + rcx * 8], rax
    inc ecx
    cmp ecx, 4
    jb .pdpt64
    xor ecx, ecx
    mov rdi, pd
.pd64:
    mov rax, rcx
    shl rax, 21
    or rax, 0x83
    mov [rdi], rax
    add rdi, 8
    inc ecx
    cmp ecx, 2048
    jb .pd64

    lgdt [gdtr64]
    mov rax, pml4
    mov cr3, rax
    push 0x08
    lea rax, [rel .cs64]
    push rax
    retfq
.cs64:
    mov ax, 0x10
    mov ds, ax
    mov es, ax
    mov ss, ax
    xor ax, ax
    mov fs, ax
    mov gs, ax
    mov rsp, stack_top
    mov rdi, r12
    call kentry_efi
.hang64:
    cli
    hlt
    jmp .hang64

lm_entry:
    mov ax, 0x10
    mov ds, ax
    mov es, ax
    mov ss, ax
    xor ax, ax
    mov fs, ax
    mov gs, ax
    mov rsp, stack_top
    and rsp, -16
    cld

    mov esi, msg_lm
    call puts64

    xor rdi, rdi
    mov edi, [rel mb_magic]
    xor rsi, rsi
    mov esi, [rel mb_info]
    call kentry

.hang:
    cli
    hlt
    jmp .hang

putc64:
    mov dx, 0x3F8 + 5
.wait:
    in al, dx
    test al, 0x20
    jz .wait
    mov dx, 0x3F8
    mov al, bl
    out dx, al
    ret

puts64:
    lodsb
    test al, al
    jz .done
    mov bl, al
    call putc64
    jmp puts64
.done:
    ret

section .pages nobits align=4096
global pml4
global pdpt
global pd
global spare_pd
pml4:     resq 512
pdpt:     resq 512
pd:       resq 512 * 4
spare_pd: resq 512 * 60   ; arch/x86_64/paging.c SPARE_PDS

section .bss nobits align=16
global stack_bottom
stack_bottom:
    resb 65536
global stack_top
stack_top:

section .note.GNU-stack noalloc noexec nowrite progbits
