; Billboard generation. One square per kernel sprite, after the columns.
; Depth is 16.16. ty <= 256 is behind the player or too close to divide.
; A sprite that is in front of every column it covers is the original
; rectangle. A mixed one is drawn only on the columns in front of the wall.

draw_sprites:
    call sprite_n
    mov [spr_n], rax
    mov qword [spr_i], 0
spr_loop:
    mov rax, [spr_i]
    cmp rax, [spr_n]
    jge spr_done
    mov rdi, rax
    call sprite_x
    sub rax, [pos_x]
    mov [spr_dx], rax
    mov rdi, [spr_i]
    call sprite_y
    sub rax, [pos_y]
    mov [spr_dy], rax
    mov rdi, [spr_i]
    call sprite_rgb
    mov [spr_rgb], rax

    mov rax, [plane_x]
    imul rax, [dir_y]
    mov rcx, rax
    mov rax, [dir_x]
    imul rax, [plane_y]
    sub rcx, rax
    cmp rcx, 0
    je spr_next
    mov [spr_det], rcx

    mov rax, [dir_y]
    imul rax, [spr_dx]
    mov rcx, rax
    mov rax, [dir_x]
    imul rax, [spr_dy]
    sub rcx, rax
    mov rax, rcx
    shl rax, 16
    cqo
    idiv qword [spr_det]
    mov [spr_tx], rax

    mov rax, [plane_y]
    neg rax
    imul rax, [spr_dx]
    mov rcx, rax
    mov rax, [plane_x]
    imul rax, [spr_dy]
    add rcx, rax
    mov rax, rcx
    shl rax, 16
    cqo
    idiv qword [spr_det]
    cmp rax, 256
    jle spr_next
    mov [spr_ty], rax

    mov rax, [fb_w]
    shr rax, 1
    mov [spr_half], rax
    imul rax, [spr_tx]
    cqo
    idiv qword [spr_ty]
    add rax, [spr_half]
    mov [spr_sx], rax

    mov rax, [fb_h]
    shl rax, 16
    cqo
    idiv qword [spr_ty]
    mov [spr_size], rax

    mov rax, [spr_size]
    cmp rax, 0
    jle spr_next
    shr rax, 1
    mov rdi, [spr_sx]
    sub rdi, rax
    mov [spr_left], rdi
    mov rax, rdi
    add rax, [spr_size]
    mov [spr_right], rax
    cmp rdi, [fb_w]
    jge spr_next
    cmp qword [spr_right], 0
    jle spr_next

    mov rax, [spr_left]
    cmp rax, 0
    jge spr_vis
    xor rax, rax
spr_vis:
    mov [spr_scan], rax
spr_zloop:
    mov rax, [spr_scan]
    cmp rax, [spr_right]
    jge spr_zdone
    cmp rax, [fb_w]
    jge spr_zdone
    cmp rax, ZCAP
    jge spr_znext
    mov rcx, [zbuf+rax*8]
    cmp rcx, [spr_ty]
    jg spr_znext
    jmp spr_sliced
spr_znext:
    inc qword [spr_scan]
    jmp spr_zloop
spr_zdone:
    mov rdi, [spr_left]
    mov rax, [fb_h]
    sub rax, [spr_size]
    sar rax, 1
    mov rsi, rax
    mov rdx, [spr_size]
    mov rcx, [spr_size]
    mov r8, [spr_rgb]
    call fillrect
    jmp spr_next
spr_sliced:
    mov rax, [spr_left]
    cmp rax, 0
    jge spr_slice0
    xor rax, rax
spr_slice0:
    mov [spr_scan], rax
spr_slice:
    mov rax, [spr_scan]
    cmp rax, [spr_right]
    jge spr_next
    cmp rax, [fb_w]
    jge spr_next
    cmp rax, ZCAP
    jge slice_run
    mov rcx, [zbuf+rax*8]
    cmp rcx, [spr_ty]
    jg slice_run
    inc qword [spr_scan]
    jmp spr_slice
slice_run:
    mov [spr_run], rax
spr_run2:
    inc rax
    cmp rax, [spr_right]
    jge spr_emit
    cmp rax, [fb_w]
    jge spr_emit
    cmp rax, ZCAP
    jge spr_run2
    mov rcx, [zbuf+rax*8]
    cmp rcx, [spr_ty]
    jle spr_emit
    jmp spr_run2
spr_emit:
    mov rdx, rax
    sub rdx, [spr_run]
    mov [spr_scan], rax
    mov rdi, [spr_run]
    mov rax, [fb_h]
    sub rax, [spr_size]
    sar rax, 1
    mov rsi, rax
    mov rcx, [spr_size]
    mov r8, [spr_rgb]
    call fillrect
    jmp spr_slice
spr_next:
    inc qword [spr_i]
    jmp spr_loop
spr_done:
    ret

spr_n:    dq 0
spr_i:    dq 0
spr_dx:   dq 0
spr_dy:   dq 0
spr_rgb:  dq 0
spr_det:  dq 0
spr_tx:   dq 0
spr_ty:   dq 0
spr_half: dq 0
spr_sx:   dq 0
spr_size: dq 0
spr_left: dq 0
spr_right: dq 0
spr_scan: dq 0
spr_run:  dq 0
