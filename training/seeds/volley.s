; short volley: w and s move the near bat, the far bat follows, q quits.
; The ball crosses the field. Passing either side adds a tally and restarts at center.
FIELD equ 0x101218
BAT   equ 0x7DCEA0
BALLC equ 0xF0A202
MARK  equ 0xE6E1D4
BAT_W equ 12
BAT_H equ 72
BALLW equ 10
STEP  equ 16

start:
    call fb_width
    mov [wide], rax
    call fb_height
    mov [tall], rax
    mov qword [lx], 20
    mov rax, [wide]
    sub rax, 32
    mov [rx], rax
    mov rax, [tall]
    shr rax, 1
    sub rax, 36
    mov [ly], rax
    mov [ry], rax
    mov rax, [wide]
    shr rax, 1
    mov [px], rax
    mov rax, [tall]
    shr rax, 1
    mov [py], rax
    mov qword [pdx], -8
    mov qword [pdy], 5

frame:
    mov rdi, 0
    mov rsi, 0
    mov rdx, [wide]
    mov rcx, [tall]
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
    sub qword [ly], STEP
not_w:
    cmp rax, 's'
    jne keys
    add qword [ly], STEP
    jmp keys
keys_done:
    mov rdi, ly
    call clamp_bat
    mov rax, [ry]
    add rax, 36
    cmp rax, [py]
    jl ry_down
    jg ry_up
    jmp ry_done
ry_down:
    add qword [ry], 10
    jmp ry_done
ry_up:
    sub qword [ry], 10
ry_done:
    mov rdi, ry
    call clamp_bat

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
    cmp qword [px], 0
    jge not_left
    inc qword [score_r]
    call restart
not_left:
    mov rax, [wide]
    sub rax, BALLW
    cmp [px], rax
    jle not_right
    inc qword [score_l]
    call restart
not_right:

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
    mov rax, [score_l]
    mov rdi, 36
    mov r12, 14
    call marks
    mov rax, [score_r]
    mov rdi, [wide]
    sub rdi, 28
    mov r12, -14
    call marks
    call vsync
    jmp frame

quit:
    call halt_guest

restart:
    mov rax, [wide]
    shr rax, 1
    mov [px], rax
    mov rax, [tall]
    shr rax, 1
    mov [py], rax
    neg qword [pdx]
    ret

; rdi is the address of a bat's y.
clamp_bat:
    cmp qword [rdi], 0
    jge clamp_lo
    mov qword [rdi], 0
clamp_lo:
    mov rax, [tall]
    sub rax, BAT_H
    cmp [rdi], rax
    jle clamp_ok
    mov [rdi], rax
clamp_ok:
    ret

; rax is how many marks, rdi is the first column, r12 is the column step.
; fillrect writes 0 to rax, so the count stays in r13.
marks:
    mov r13, rax
    xor rbx, rbx
marks_loop:
    cmp rbx, r13
    jge marks_done
    mov rsi, 12
    mov rdx, 8
    mov rcx, 8
    mov r8, MARK
    call fillrect
    add rdi, r12
    inc rbx
    jmp marks_loop
marks_done:
    ret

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
