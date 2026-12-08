; Hitscan generation. shot_key is the door file's unknown-key hook.
; The fire key clears a sprite whose square covers the center column.
; In front means ty > 256. On the center means abs(tx) < (height<<16)/width,
; the same square draw_sprites paints.

shot_key:
    cmp rax, ' '
    jne read_keys
    call sprite_n
    mov [shot_n], rax
    mov qword [shot_i], 0
shot_loop:
    mov rax, [shot_i]
    cmp rax, [shot_n]
    jge shot_done
    mov rdi, rax
    call aim_sprite
    cmp rax, 256
    jle shot_next
    mov rcx, [spr_tx]
    cmp rcx, 0
    jge shot_abs
    neg rcx
shot_abs:
    mov rax, [fb_h]
    shl rax, 16
    cqo
    idiv qword [fb_w]
    cmp rcx, rax
    jge shot_next
    mov rdi, [shot_i]
    call sprite_hit
shot_next:
    inc qword [shot_i]
    jmp shot_loop
shot_done:
    jmp read_keys

shot_n: dq 0
shot_i: dq 0
