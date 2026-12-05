; Ring 3 entry and the way back. sandbox_enter saves the kernel's
; callee-saved registers and stack pointer, then iretq's into the guest with
; every general register zeroed. A trap handler that decides the guest is
; finished calls sandbox_leave, which abandons the trap frame and returns
; from sandbox_enter with the exit code, like longjmp.

BITS 64

section .text

global sandbox_enter
global sandbox_leave

; uint64_t sandbox_enter(uint64_t rip, uint64_t rsp, const uint64_t args[3])
; The guest starts with args in rdi, rsi, rdx and every other register zero.
sandbox_enter:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov [rel kernel_rsp], rsp
    push 0x1B           ; ss: user data, RPL 3
    push rsi            ; rsp
    push 0x202          ; rflags: IF
    push 0x23           ; cs: user code, RPL 3
    push rdi            ; rip
    mov r11, rdx        ; args
    xor eax, eax
    xor ebx, ebx
    xor ecx, ecx
    xor edx, edx
    xor esi, esi
    xor edi, edi
    xor ebp, ebp
    xor r8d, r8d
    xor r9d, r9d
    xor r10d, r10d
    mov rdi, [r11]
    mov rsi, [r11 + 8]
    mov rdx, [r11 + 16]
    xor r11d, r11d
    xor r12d, r12d
    xor r13d, r13d
    xor r14d, r14d
    xor r15d, r15d
    iretq

; void sandbox_leave(uint64_t code)  -- does not return to its caller
sandbox_leave:
    mov rax, rdi
    mov rsp, [rel kernel_rsp]
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

section .bss
align 8
kernel_rsp: resq 1

section .note.GNU-stack noalloc noexec nowrite progbits
