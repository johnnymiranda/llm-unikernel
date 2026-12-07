; a square falls, b lifts it, a column approaches, a hit or the bottom stops
FIELD equ 0x181410
BODY equ 0x8040C0
POST equ 0x20C0A0
BODY_W equ 18
BODY_H equ 18
POST_W equ 22
GAP equ 150
GAP_Y equ 220

view_h: dq 0
body_x: dq 0
body_y: dq 0
rise: dq 0
post_x: dq 0

start:
    call fb_height
    mov [view_h], rax
    mov qword [body_x], 80
    mov qword [body_y], 60
    mov qword [rise], 0
    mov qword [post_x], 720
frame:
    mov rdi, 0
    mov rsi, 0
    mov rdx, 1024
    mov rcx, [view_h]
    mov r8, FIELD
    call fillrect
    call getkey
    cmp rax, 'b'
    jne coast
    mov qword [rise], 11
coast:
    mov rax, 3
    cmp qword [rise], 0
    je apply
    sub qword [rise], 1
    mov rax, -7
apply:
    add [body_y], rax
    cmp qword [body_y], 0
    jge fall_ok
    mov qword [body_y], 0
fall_ok:
    sub qword [post_x], 4
    mov rax, [view_h]
    sub rax, BODY_H
    cmp [body_y], rax
    jge dead
    mov rax, [post_x]
    add rax, POST_W
    cmp rax, [body_x]
    jl draw
    mov rax, [body_x]
    add rax, BODY_W
    cmp [post_x], rax
    jge draw
    mov rax, [body_y]
    cmp rax, GAP_Y
    jl dead
    add rax, BODY_H
    mov rcx, GAP_Y
    add rcx, GAP
    cmp rax, rcx
    jg dead
draw:
    mov rdi, [post_x]
    mov rsi, 0
    mov rdx, POST_W
    mov rcx, GAP_Y
    mov r8, POST
    call fillrect
    mov rdi, [post_x]
    mov rsi, GAP_Y
    add rsi, GAP
    mov rdx, POST_W
    mov rcx, 400
    mov r8, POST
    call fillrect
    mov rdi, [body_x]
    mov rsi, [body_y]
    mov rdx, BODY_W
    mov rcx, BODY_H
    mov r8, BODY
    call fillrect
    call vsync
    jmp frame
dead:
    call halt_guest
