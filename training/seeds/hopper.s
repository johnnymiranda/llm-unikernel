; a square that falls, rises on space, and stops on the ground or a bar
BIRD equ 0xF0C020
PIPE equ 0x3A7A3A
BG   equ 0x101218
BIRD_W equ 16
BIRD_H equ 16
PIPE_W equ 24
GAP  equ 140
GAPY equ 200

start:
    call fb_height
    mov [screen_h], rax
    mov qword [bird_x], 70
    mov qword [bird_y], 80
    mov qword [rise], 0
    mov qword [pipe_x], 700

frame:
    mov rdi, [bird_x]
    mov rsi, [bird_y]
    mov rdx, BIRD_W
    mov rcx, BIRD_H
    mov r8, BG
    call fillrect

    call getkey
    cmp rax, ' '
    jne noflap
    mov qword [rise], 10
noflap:
    mov rax, 2
    cmp qword [rise], 0
    je apply
    sub qword [rise], 1
    mov rax, -6
apply:
    add [bird_y], rax
    mov rax, [bird_y]
    cmp rax, 0
    jge y_ok
    mov qword [bird_y], 0
y_ok:
    mov rcx, [screen_h]
    sub rcx, BIRD_H
    cmp [bird_y], rcx
    jg dead

    sub qword [pipe_x], 3
    mov rdi, [pipe_x]
    mov rsi, 0
    mov rdx, PIPE_W
    mov rcx, GAPY
    mov r8, PIPE
    call fillrect
    mov rdi, [pipe_x]
    mov rsi, GAPY
    add rsi, GAP
    mov rdx, PIPE_W
    mov rcx, [screen_h]
    mov r8, PIPE
    call fillrect

    mov rax, [bird_x]
    add rax, BIRD_W
    cmp rax, [pipe_x]
    jle nohit
    mov rax, [pipe_x]
    add rax, PIPE_W
    cmp [bird_x], rax
    jge nohit
    mov rax, [bird_y]
    cmp rax, GAPY
    jl dead
    add rax, BIRD_H
    mov rcx, GAPY
    add rcx, GAP
    cmp rax, rcx
    jg dead
nohit:
    mov rdi, [bird_x]
    mov rsi, [bird_y]
    mov rdx, BIRD_W
    mov rcx, BIRD_H
    mov r8, BIRD
    call fillrect
    call vsync
    jmp frame
dead:
    call halt_guest

screen_h: dq 0
bird_x: dq 0
bird_y: dq 0
rise: dq 0
pipe_x: dq 0
