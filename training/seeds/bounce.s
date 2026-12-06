; a block that travels and reverses at the screen edges
FIELD equ 0x181410
DOT   equ 0x44AAFF
SIDE  equ 16

start:
    call fb_width
    mov [wide], rax
    call fb_height
    mov [tall], rax
    mov qword [x], 40
    mov qword [y], 60
    mov qword [vx], 7
    mov qword [vy], 4

frame:
    mov rdi, [x]
    mov rsi, [y]
    mov rdx, SIDE
    mov rcx, SIDE
    mov r8, FIELD
    call fillrect
    mov rax, [vx]
    add [x], rax
    mov rax, [vy]
    add [y], rax
    cmp qword [x], 0
    jge x_lo
    mov qword [x], 0
    neg qword [vx]
x_lo:
    mov rax, [wide]
    sub rax, SIDE
    cmp [x], rax
    jle x_hi
    mov [x], rax
    neg qword [vx]
x_hi:
    cmp qword [y], 0
    jge y_lo
    mov qword [y], 0
    neg qword [vy]
y_lo:
    mov rax, [tall]
    sub rax, SIDE
    cmp [y], rax
    jle y_hi
    mov [y], rax
    neg qword [vy]
y_hi:
    mov rdi, [x]
    mov rsi, [y]
    mov rdx, SIDE
    mov rcx, SIDE
    mov r8, DOT
    call fillrect
    call vsync
    jmp frame

wide: dq 0
tall: dq 0
x: dq 0
y: dq 0
vx: dq 0
vy: dq 0
