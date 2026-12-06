; Billboard generation. One square per kernel sprite, after the columns.
; Depth is 16.16. ty <= 256 is behind the player or too close to divide.
; A cleared sprite (color 0) is not drawn. aim_sprite is also the shot's aim.

draw_sprites:
    call sprite_n
    mov [spr_n], rax
    mov qword [spr_i], 0
spr_loop:
    mov rax, [spr_i]
    cmp rax, [spr_n]
    jge spr_done
    mov rdi, rax
    call sprite_rgb
    test rax, rax
    jz spr_next
    mov [spr_rgb], rax
    mov rdi, [spr_i]
    call aim_sprite
    cmp rax, 256
    jle spr_next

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
    shr rax, 1
    mov rdi, [spr_sx]
    sub rdi, rax
    mov rax, [fb_h]
    sub rax, [spr_size]
    sar rax, 1
    mov rsi, rax
    mov rdx, [spr_size]
    mov rcx, [spr_size]
    mov r8, [spr_rgb]
    call fillrect
spr_next:
    inc qword [spr_i]
    jmp spr_loop
spr_done:
    ret

; rdi is the sprite index. rax comes back as ty.
; spr_tx is valid when ty > 256. A zero determinant returns 0.
aim_sprite:
    mov [aim_i], rdi
    call sprite_x
    sub rax, [pos_x]
    mov [spr_dx], rax
    mov rdi, [aim_i]
    call sprite_y
    sub rax, [pos_y]
    mov [spr_dy], rax

    mov rax, [plane_x]
    imul rax, [dir_y]
    mov rcx, rax
    mov rax, [dir_x]
    imul rax, [plane_y]
    sub rcx, rax
    cmp rcx, 0
    jne aim_det
    xor rax, rax
    ret
aim_det:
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
    mov [spr_ty], rax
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
aim_i:    dq 0
