; Application-processor trampoline. The BSP copies this image to physical
; 0x8000 and patches the three slots, then sends INIT-SIPI-SIPI. The CPU
; enters in real mode at 0x8000. The first instruction jumps over the slots.
;
; Offsets from the start of the image, also checked by the BSP:
;   0x20 cr3     (uint32, physical)
;   0x28 stack   (uint64)
;   0x30 entry   (uint64)
;   0x38 magic   0x41505452

ORG 0x8000
BITS 16

    cli
    cld
    jmp code16

times 0x20 - ($ - $$) db 0

cr3_slot:   dd 0
            dd 0
stack_slot: dq 0
entry_slot: dq 0
magic:      dd 0x41505452
            dd 0

times 0x40 - ($ - $$) db 0

code16:
    xor ax, ax
    mov ds, ax
    mov es, ax
    mov ss, ax
    mov sp, 0x7000
    ; 32-bit base. The address fits in 24 bits, but load all 32.
    o32 lgdt [gdtr]
    ; INIT leaves CR0.CD and CR0.NW set. Clear them or every later load is
    ; uncached. PE on, still no paging.
    mov eax, cr0
    and eax, ~0x60000000
    or eax, 1
    mov cr0, eax
    jmp dword 0x18:pm32

BITS 32
pm32:
    mov ax, 0x10
    mov ds, ax
    mov es, ax
    mov fs, ax
    mov gs, ax
    mov ss, ax
    mov esp, 0x7000
    mov eax, cr4
    or eax, 1 << 5
    mov cr4, eax
    mov eax, [cr3_slot]
    mov cr3, eax
    mov ecx, 0xC0000080
    rdmsr
    or eax, 1 << 8
    wrmsr
    mov eax, cr0
    and eax, ~0x60000000
    or eax, 1 << 31
    mov cr0, eax
    jmp 0x08:lm64

align 8
gdt:
    dq 0
    dq 0x00AF9A000000FFFF
    dq 0x00CF92000000FFFF
    dq 0x00CF9A000000FFFF
gdt_end:

gdtr:
    dw gdt_end - gdt - 1
    dd gdt

BITS 64
lm64:
    mov ax, 0x10
    mov ds, ax
    mov es, ax
    mov ss, ax
    xor eax, eax
    mov fs, ax
    mov gs, ax
    mov rsp, [rel stack_slot]
    mov rax, [rel entry_slot]
    jmp rax
