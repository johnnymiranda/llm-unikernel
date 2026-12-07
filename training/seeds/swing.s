; closed loop: w and s move the near bat, q quits, the ball starts to the right
FIELD equ 0x101218
BAT equ 0x20C0A0
BALLC equ 0x8040C0
MARK equ 0xFFFFFF
STEP equ 10
wide: dq 0
lx: dq 0
ly: dq 0
ball_x: dq 0
ball_y: dq 0
bdx: dq 0
marks: dq 0

start:
    call fb_width
    mov [wide], rax
    mov qword [lx], 16
    mov qword [ly], 340
    mov qword [ball_x], 640
    mov qword [ball_y], 340
    mov qword [bdx], -11
    mov r13, 5
frame:
    mov rdi, 0
    mov rsi, 0
    mov rdx, [wide]
    mov rcx, 768
    mov r8, FIELD
    call fillrect
keys:
    call getkey
    test rax, rax
    jz move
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
move:
    mov rax, [bdx]
    add [ball_x], rax
    mov rax, [ball_x]
    cmp rax, 8
    jle hit
    mov rcx, [wide]
    sub rcx, 24
    cmp rax, rcx
    jl draw
hit:
    mov rax, [wide]
    shr rax, 1
    mov [ball_x], rax
    neg qword [bdx]
    inc qword [marks]
draw:
    mov rdi, [lx]
    mov rsi, [ly]
    mov rdx, 12
    mov rcx, 56
    mov r8, BAT
    call fillrect
    mov rdi, [ball_x]
    mov rsi, [ball_y]
    mov rdx, 10
    mov rcx, 10
    mov r8, BALLC
    call fillrect
mark:
    mov r13, [marks]
    mov rdi, 48
mark_row:
    test r13, r13
    jz frame_end
    mov rsi, 18
    mov rdx, 10
    mov rcx, 10
    mov r8, MARK
    call fillrect
    add rdi, 14
    dec r13
    jmp mark_row
frame_end:
    call vsync
    jmp frame
quit:
    call halt_guest
