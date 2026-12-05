; compact paddle rally: w and s move the left paddle, the right one follows, q quits
FIELD equ 0x101218
BAT   equ 0x7DCEA0
BALLC equ 0xF0A202
MARK  equ 0xE6E1D4
BAT_W equ 12
BAT_H equ 80
BALLW equ 10

start:
    call fb_width
    mov [wide], rax
    call fb_height
    mov [tall], rax
    mov qword [lx], 24
    mov rax, [wide]
    sub rax, 36
    mov [rx], rax
    mov rax, [tall]
    shr rax, 1
    sub rax, 40
    mov [ly], rax
    mov [ry], rax
    mov rax, [wide]
    shr rax, 1
    mov [px], rax
    mov rax, [tall]
    shr rax, 1
    mov [py], rax
    mov qword [pdx], 6
    mov qword [pdy], 3
    ; The shell's status line is the bat color and its text is the tally color.
    mov rdi, 0
    mov rsi, 0
    mov rdx, [wide]
    mov rcx, [tall]
    mov r8, FIELD
    call fillrect

frame:
    mov rdi, [lx]
    mov rsi, [ly]
    mov rdx, BAT_W
    mov rcx, BAT_H
    mov r8, FIELD
    call fillrect
    mov rdi, [rx]
    mov rsi, [ry]
    mov rdx, BAT_W
    mov rcx, BAT_H
    mov r8, FIELD
    call fillrect
    mov rdi, [px]
    mov rsi, [py]
    mov rdx, BALLW
    mov rcx, BALLW
    mov r8, FIELD
    call fillrect

keys:
    call getkey
    test rax, rax
    jz keys_done
    cmp rax, 'q'
    je quit
    cmp rax, 'w'
    jne not_w
    sub qword [ly], 16
not_w:
    cmp rax, 's'
    jne keys
    add qword [ly], 16
    jmp keys
keys_done:
    cmp qword [ly], 0
    jge ly_top
    mov qword [ly], 0
ly_top:
    mov rax, [tall]
    sub rax, BAT_H
    cmp [ly], rax
    jle ly_bot
    mov [ly], rax
ly_bot:

    mov rax, [ry]
    add rax, 40
    mov rcx, [py]
    cmp rax, rcx
    jl ry_down
    jg ry_up
    jmp ry_clamped
ry_down:
    add qword [ry], 5
    jmp ry_clamped
ry_up:
    sub qword [ry], 5
ry_clamped:
    cmp qword [ry], 0
    jge ry_top
    mov qword [ry], 0
ry_top:
    mov rax, [tall]
    sub rax, BAT_H
    cmp [ry], rax
    jle ry_bot
    mov [ry], rax
ry_bot:

    mov rax, [pdx]
    add [px], rax
    mov rax, [pdy]
    add [py], rax
    cmp qword [py], 0
    jge py_top
    mov qword [py], 0
    neg qword [pdy]
py_top:
    mov rax, [tall]
    sub rax, BALLW
    cmp [py], rax
    jle py_bot
    mov [py], rax
    neg qword [pdy]
py_bot:

    mov rax, [pdx]
    test rax, rax
    jns no_left
    mov rax, [lx]
    add rax, BAT_W
    cmp [px], rax
    jg no_left
    mov rax, [py]
    add rax, BALLW
    cmp rax, [ly]
    jl no_left
    mov rax, [ly]
    add rax, BAT_H
    cmp [py], rax
    jg no_left
    neg qword [pdx]
    mov rax, [lx]
    add rax, BAT_W
    mov [px], rax
no_left:

    mov rax, [pdx]
    test rax, rax
    jle no_right
    mov rax, [px]
    add rax, BALLW
    cmp rax, [rx]
    jl no_right
    mov rax, [py]
    add rax, BALLW
    cmp rax, [ry]
    jl no_right
    mov rax, [ry]
    add rax, BAT_H
    cmp [py], rax
    jg no_right
    neg qword [pdx]
    mov rax, [rx]
    sub rax, BALLW
    mov [px], rax
no_right:

    cmp qword [px], 0
    jge not_out_left
    inc qword [score_r]
    mov rax, [wide]
    shr rax, 1
    mov [px], rax
    neg qword [pdx]
not_out_left:
    mov rax, [wide]
    sub rax, BALLW
    cmp [px], rax
    jle not_out_right
    inc qword [score_l]
    mov rax, [wide]
    shr rax, 1
    mov [px], rax
    neg qword [pdx]
not_out_right:

    mov rdi, [lx]
    mov rsi, [ly]
    mov rdx, BAT_W
    mov rcx, BAT_H
    mov r8, BAT
    call fillrect
    mov rdi, [rx]
    mov rsi, [ry]
    mov rdx, BAT_W
    mov rcx, BAT_H
    mov r8, BAT
    call fillrect
    mov rdi, [px]
    mov rsi, [py]
    mov rdx, BALLW
    mov rcx, BALLW
    mov r8, BALLC
    call fillrect
    xor ebx, ebx
score_loop:
    cmp rbx, [score_l]
    jge score_done
    mov rdi, rbx
    imul rdi, rdi, 14
    add rdi, 36
    mov rsi, 12
    mov rdx, 8
    mov rcx, 8
    mov r8, MARK
    call fillrect
    inc rbx
    jmp score_loop
score_done:
    xor ebx, ebx
score_r_loop:
    cmp rbx, [score_r]
    jge score_r_done
    mov rdi, rbx
    imul rdi, rdi, 14
    neg rdi
    add rdi, [wide]
    sub rdi, 48
    mov rsi, 12
    mov rdx, 8
    mov rcx, 8
    mov r8, MARK
    call fillrect
    inc rbx
    jmp score_r_loop
score_r_done:
    call vsync
    jmp frame

quit:
    call halt_guest

wide: dq 0
tall: dq 0
lx: dq 0
ly: dq 0
rx: dq 0
ry: dq 0
px: dq 0
py: dq 0
pdx: dq 0
pdy: dq 0
score_l: dq 0
score_r: dq 0
