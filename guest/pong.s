; Pong: w and s move the left paddle, the right one follows the ball, q quits.
; Hand-written against the App ABI, the phase 4 run_ok oracle.

BG       equ 0x101218
PADDLE   equ 0x7DCEA0
BALLCOL  equ 0xF0A202
SCORECOL equ 0xE6E1D4
PAD_W    equ 12
PAD_H    equ 96
PAD_HALF equ 48
BALL     equ 12
BALL_HALF equ 6
PAD_STEP equ 16
AI_STEP  equ 5
MARGIN   equ 30
WIN      equ 9

start:
    call fb_width
    mov [scr_w], rax
    call fb_height
    mov [scr_h], rax
    call clear_screen
    mov qword [lx], MARGIN
    mov rax, [scr_w]
    sub rax, MARGIN
    sub rax, PAD_W
    mov [rx], rax
    mov rax, [scr_h]
    shr rax, 1
    sub rax, PAD_HALF
    mov [ly], rax
    mov [ry], rax
    mov qword [ball_dx], 6
    call reset_ball

frame:
    ; erase the paddles and the ball where they were
    mov rdi, [lx]
    mov rsi, [ly]
    mov rdx, PAD_W
    mov rcx, PAD_H
    mov r8, BG
    call fillrect
    mov rdi, [rx]
    mov rsi, [ry]
    mov rdx, PAD_W
    mov rcx, PAD_H
    mov r8, BG
    call fillrect
    mov rdi, [ball_x]
    mov rsi, [ball_y]
    mov rdx, BALL
    mov rcx, BALL
    mov r8, BG
    call fillrect

read_keys:
    call getkey
    test rax, rax
    jz keys_done
    cmp rax, 'q'
    je quit
    cmp rax, 'w'
    jne not_up
    sub qword [ly], PAD_STEP
    jmp read_keys
not_up:
    cmp rax, 's'
    jne read_keys
    add qword [ly], PAD_STEP
    jmp read_keys
keys_done:
    mov rdi, ly
    call clamp_paddle

    ; the right paddle chases the ball's centre
    mov rax, [ry]
    add rax, PAD_HALF
    mov rcx, [ball_y]
    add rcx, BALL_HALF
    cmp rax, rcx
    jl ai_down
    jg ai_up
    jmp ai_done
ai_down:
    add qword [ry], AI_STEP
    jmp ai_done
ai_up:
    sub qword [ry], AI_STEP
ai_done:
    mov rdi, ry
    call clamp_paddle

    ; move the ball, bounce off the top and bottom
    mov rax, [ball_dx]
    add [ball_x], rax
    mov rax, [ball_dy]
    add [ball_y], rax
    mov rax, [ball_y]
    cmp rax, 0
    jge top_ok
    mov qword [ball_y], 0
    neg qword [ball_dy]
top_ok:
    mov rcx, [scr_h]
    sub rcx, BALL
    cmp [ball_y], rcx
    jle bottom_ok
    mov [ball_y], rcx
    neg qword [ball_dy]
bottom_ok:

    ; left paddle: moving left, reached its face, overlapping it vertically
    mov rax, [ball_dx]
    test rax, rax
    jns no_left
    mov rax, [lx]
    add rax, PAD_W
    cmp [ball_x], rax
    jg no_left
    mov rax, [ball_x]
    add rax, BALL
    cmp rax, [lx]
    jl no_left
    mov rax, [ball_y]
    add rax, BALL
    cmp rax, [ly]
    jl no_left
    mov rax, [ly]
    add rax, PAD_H
    cmp [ball_y], rax
    jg no_left
    neg qword [ball_dx]
    mov rax, [lx]
    add rax, PAD_W
    mov [ball_x], rax
no_left:

    ; right paddle, the mirror image
    mov rax, [ball_dx]
    test rax, rax
    jle no_right
    mov rax, [ball_x]
    add rax, BALL
    cmp rax, [rx]
    jl no_right
    mov rax, [rx]
    add rax, PAD_W
    cmp [ball_x], rax
    jg no_right
    mov rax, [ball_y]
    add rax, BALL
    cmp rax, [ry]
    jl no_right
    mov rax, [ry]
    add rax, PAD_H
    cmp [ball_y], rax
    jg no_right
    neg qword [ball_dx]
    mov rax, [rx]
    sub rax, BALL
    mov [ball_x], rax
no_right:

    ; a ball past either edge scores and is served again
    mov rax, [ball_x]
    cmp rax, 0
    jge not_out_left
    inc qword [score_r]
    call reset_ball
    jmp scored
not_out_left:
    mov rcx, [scr_w]
    sub rcx, BALL
    cmp rax, rcx
    jle scored
    inc qword [score_l]
    call reset_ball
scored:
    cmp qword [score_l], WIN
    jg new_match
    cmp qword [score_r], WIN
    jg new_match
    jmp draw
new_match:
    mov qword [score_l], 0
    mov qword [score_r], 0
    call clear_screen

draw:
    mov rdi, [lx]
    mov rsi, [ly]
    mov rdx, PAD_W
    mov rcx, PAD_H
    mov r8, PADDLE
    call fillrect
    mov rdi, [rx]
    mov rsi, [ry]
    mov rdx, PAD_W
    mov rcx, PAD_H
    mov r8, PADDLE
    call fillrect
    mov rdi, [ball_x]
    mov rsi, [ball_y]
    mov rdx, BALL
    mov rcx, BALL
    mov r8, BALLCOL
    call fillrect
    call draw_scores
    call vsync
    inc qword [frames]
    jmp frame

quit:
    call halt_guest

; rdi = address of a paddle's y. Keep the paddle on screen.
clamp_paddle:
    mov rax, [rdi]
    cmp rax, 0
    jge clamp_top_ok
    mov rax, 0
clamp_top_ok:
    mov rcx, [scr_h]
    sub rcx, PAD_H
    cmp rax, rcx
    jle clamp_bottom_ok
    mov rax, rcx
clamp_bottom_ok:
    mov [rdi], rax
    ret

; Serve from the centre toward whoever just conceded, at a random slope.
reset_ball:
    mov rax, [scr_w]
    shr rax, 1
    mov [ball_x], rax
    mov rax, [scr_h]
    shr rax, 1
    mov [ball_y], rax
    call rand
    mov rcx, rax
    and rax, 3
    inc rax
    test rcx, 4
    jz serve_down
    neg rax
serve_down:
    mov [ball_dy], rax
    neg qword [ball_dx]
    ret

; One small square per point, left score from the left, right from the right.
draw_scores:
    xor ebx, ebx
score_l_loop:
    cmp rbx, [score_l]
    jge score_l_done
    mov rdi, rbx
    imul rdi, rdi, 16
    add rdi, 40
    mov rsi, 16
    mov rdx, 10
    mov rcx, 10
    mov r8, SCORECOL
    call fillrect
    inc rbx
    jmp score_l_loop
score_l_done:
    xor ebx, ebx
score_r_loop:
    cmp rbx, [score_r]
    jge score_r_done
    mov rdi, rbx
    imul rdi, rdi, 16
    neg rdi
    add rdi, [scr_w]
    sub rdi, 50
    mov rsi, 16
    mov rdx, 10
    mov rcx, 10
    mov r8, SCORECOL
    call fillrect
    inc rbx
    jmp score_r_loop
score_r_done:
    ret

clear_screen:
    mov rdi, 0
    mov rsi, 0
    mov rdx, [scr_w]
    mov rcx, [scr_h]
    mov r8, BG
    call fillrect
    ret

scr_w:   dq 0
scr_h:   dq 0
lx:      dq 0
ly:      dq 0
rx:      dq 0
ry:      dq 0
ball_x:  dq 0
ball_y:  dq 0
ball_dx: dq 0
ball_dy: dq 0
score_l: dq 0
score_r: dq 0
frames:  dq 0
