; Every construct the dialect has, once: labels before and on a line, equ,
; data of every width, strings, reservations, data references with and
; without an index, branches both ways, ABI calls, indirect jumps.
WIDTH equ 320
COLOR equ 0x00ff00

start:
    mov rbx, table              ; label as an immediate
    xor ecx, ecx
.loop:
    mov rax, [table + rcx*8]    ; label plus index
    add rax, WIDTH
    mov [scratch + rcx*8], rax
    inc rcx
    cmp rcx, 4
    jl .loop
    movzx eax, byte [msg]
    movsx rdx, byte [msg + 1]
    lea rsi, [msg + 2]
    mov qword [counter], 0
    add qword [counter], 1000
    cmp byte [flag], 0
    je skip
    call helper
skip:
    mov rdi, 10
    mov rsi, 20
    mov rdx, COLOR
    call putpixel
    call getkey
    test rax, rax
    jz done
    lea r11, [rel_target]
    jmp r11
rel_target:
    call ticks
    cqo
    mov rcx, 7
    idiv rcx
done:
    call halt_guest

helper:
    push rbp
    mov rbp, rsp
    sub rsp, 16
    mov dword [rbp-4], 5
    shl qword [counter], 3
    sar rax, 1
    imul rax, rax, 17
    mov rsp, rbp
    pop rbp
    ret

table:  dq 1, 2, 3, -4
msg:    db "hi", 0, 'x'
words:  dw 0x1234, 65535
dwords: dd 0xdeadbeef, -1
flag:   db 1
ptrs:   dq start, done, table
counter:
        resq 1
scratch: resq 4
pad:    resb 3
