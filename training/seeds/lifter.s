; a block that falls, rises on space, and stops on a column or the bottom
BLOCK equ 0xC0A030
COLUMN equ 0x2060E0
FIELD equ 0x181410
BLOCK_W equ 20
BLOCK_H equ 20
COLUMN_W equ 28
OPENING equ 160
OPEN_Y equ 180

start:
    call fb_height
    mov [screen_h], rax
    mov qword [block_x], 90
    mov qword [block_y], 100
    mov qword [rise], 0
    mov qword [column_x], 640

frame:
    mov rdi, [block_x]
    mov rsi, [block_y]
    mov rdx, BLOCK_W
    mov rcx, BLOCK_H
    mov r8, FIELD
    call fillrect

    call getkey
    cmp rax, ' '
    jne no_lift
    mov qword [rise], 12
no_lift:
    mov rax, 3
    cmp qword [rise], 0
    je apply
    sub qword [rise], 1
    mov rax, -7
apply:
    add [block_y], rax
    mov rax, [block_y]
    cmp rax, 0
    jge y_ok
    mov qword [block_y], 0
y_ok:
    mov rcx, [screen_h]
    sub rcx, BLOCK_H
    cmp [block_y], rcx
    jg dead

    sub qword [column_x], 4
    mov rdi, [column_x]
    mov rsi, 0
    mov rdx, COLUMN_W
    mov rcx, OPEN_Y
    mov r8, COLUMN
    call fillrect
    mov rdi, [column_x]
    mov rsi, OPEN_Y
    add rsi, OPENING
    mov rdx, COLUMN_W
    mov rcx, [screen_h]
    mov r8, COLUMN
    call fillrect

    mov rax, [block_x]
    add rax, BLOCK_W
    cmp rax, [column_x]
    jle nohit
    mov rax, [column_x]
    add rax, COLUMN_W
    cmp [block_x], rax
    jge nohit
    mov rax, [block_y]
    cmp rax, OPEN_Y
    jl dead
    add rax, BLOCK_H
    mov rcx, OPEN_Y
    add rcx, OPENING
    cmp rax, rcx
    jg dead
nohit:
    mov rdi, [block_x]
    mov rsi, [block_y]
    mov rdx, BLOCK_W
    mov rcx, BLOCK_H
    mov r8, BLOCK
    call fillrect
    call vsync
    jmp frame
dead:
    call halt_guest

screen_h: dq 0
block_x: dq 0
block_y: dq 0
rise: dq 0
column_x: dq 0
