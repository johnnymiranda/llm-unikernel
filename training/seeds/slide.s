; left bat slides on w and s, the ball travels on a diagonal, q quits
FIELD equ 0x101218
BAT equ 0x7DCEA0
BALLC equ 0xF0A202
MARK equ 0xE6E1D4
STEP equ 18

span: dq 0
bat_y: dq 0
ball_x: dq 0
ball_y: dq 0
bdx: dq 0
bdy: dq 0
marks: dq 0

start:
    call fb_width
    mov [span], rax
    mov qword [bat_y], 300
    mov qword [ball_x], 400
    mov qword [ball_y], 240
    mov qword [bdx], 9
    mov qword [bdy], 6
frame:
    mov rdi, 0
    mov rsi, 0
    mov rdx, [span]
    mov rcx, 768
    mov r8, FIELD
    call fillrect
    call getkey
    cmp rax, 'q'
    je quit
    cmp rax, 'w'
    jne not_w
    sub qword [bat_y], STEP
not_w:
    cmp rax, 's'
    jne move
    add qword [bat_y], STEP
move:
    mov rax, [bdx]
    add [ball_x], rax
    mov rax, [bdy]
    add [ball_y], rax
    cmp qword [ball_x], 24
    jg x_hi
    mov qword [ball_x], 400
    neg qword [bdx]
    inc qword [marks]
x_hi:
    mov rax, [span]
    sub rax, 20
    cmp [ball_x], rax
    jl y_lo
    mov [ball_x], rax
    neg qword [bdx]
y_lo:
    cmp qword [ball_y], 8
    jg y_hi
    mov qword [ball_y], 8
    neg qword [bdy]
y_hi:
    mov rax, 740
    cmp [ball_y], rax
    jl draw
    mov qword [ball_y], 740
    neg qword [bdy]
draw:
    mov rdi, 16
    mov rsi, [bat_y]
    mov rdx, 14
    mov rcx, 90
    mov r8, BAT
    call fillrect
    mov rdi, [ball_x]
    mov rsi, [ball_y]
    mov rdx, 12
    mov rcx, 12
    mov r8, BALLC
    call fillrect
    mov r13, [marks]
    mov rdi, 48
mark_row:
    test r13, r13
    jz frame_end
    mov rsi, 20
    mov rdx, 8
    mov rcx, 8
    mov r8, MARK
    call fillrect
    add rdi, 12
    dec r13
    jmp mark_row
frame_end:
    call vsync
    jmp frame
quit:
    call halt_guest
