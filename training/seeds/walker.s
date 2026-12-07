; a block that walks right and wraps
BG equ 0x181410
FG equ 0xE07020
x: dq 0

start:
    mov qword [x], 20
frame:
    mov rdi, [x]
    mov rsi, 80
    mov rdx, 40
    mov rcx, 28
    mov r8, BG
    call fillrect
    add qword [x], 5
    mov rax, [x]
    cmp rax, 900
    jl draw
    mov qword [x], 20
draw:
    mov rdi, [x]
    mov rsi, 80
    mov rdx, 40
    mov rcx, 28
    mov r8, FG
    call fillrect
    call vsync
    jmp frame
