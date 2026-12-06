; Hitscan. f or space marks the sprite down when it stands in front of
; the view and no wall is between. Linked after the door: unknown keys
; arrive here as shot_key. The enemy is one cell off the north axis, so
; the unturned shot misses and five d taps from angle 192 land inside.

HIT_R    equ 16384
SHOT_FAR equ 0x7fffffff
SHOT_MIN equ 4096

shot_key:
    cmp rax, 'f'
    je fire_key
    cmp rax, ' '
    jne shot_done
fire_key:
    call fire
shot_done:
    jmp read_keys

; Aim is the angle now, not the view the frame drew. A burst of turns and
; a shot in one key drain would otherwise fire along the old facing.
; A sprite counts when its forward distance is positive and its side
; distance is inside HIT_R. The nearest clear one is the hit.
fire:
    mov rax, [ang]
    call cos_at
    mov [dir_x], rax
    mov rax, [ang]
    call sin_at
    mov [dir_y], rax
    call sprite_n
    mov [shot_n], rax
    mov qword [shot_i], 0
    mov qword [shot_best], -1
    mov qword [shot_dist], SHOT_FAR
fire_loop:
    mov rax, [shot_i]
    cmp rax, [shot_n]
    jge fire_pick
    mov rdi, rax
    call sprite_x
    sub rax, [pos_x]
    mov [shot_dx], rax
    mov rdi, [shot_i]
    call sprite_y
    sub rax, [pos_y]
    mov [shot_dy], rax

    mov rax, [shot_dx]
    imul rax, [dir_x]
    mov rcx, rax
    mov rax, [shot_dy]
    imul rax, [dir_y]
    add rax, rcx
    sar rax, 16
    cmp rax, SHOT_MIN
    jle fire_next
    mov [shot_fwd], rax

    mov rax, [shot_dx]
    imul rax, [dir_y]
    mov rcx, rax
    mov rax, [shot_dy]
    imul rax, [dir_x]
    sub rcx, rax
    mov rax, rcx
    sar rax, 16
    cmp rax, 0
    jge side_abs
    neg rax
side_abs:
    cmp rax, HIT_R
    jg fire_next
    mov rax, [shot_fwd]
    cmp rax, [shot_dist]
    jge fire_next
    call shot_clear
    test rax, rax
    jz fire_next
    mov rax, [shot_i]
    mov [shot_best], rax
    mov rax, [shot_fwd]
    mov [shot_dist], rax
fire_next:
    inc qword [shot_i]
    jmp fire_loop
fire_pick:
    mov rax, [shot_best]
    cmp rax, 0
    jl fire_miss
    mov rdi, rax
    call sprite_hit
fire_miss:
    ret

; 1 when the open cells between the player and the sprite stay empty.
; Steps are a quarter of the longer axis, which is shorter than a cell,
; and the last step is the sprite itself so it is not tested.
shot_clear:
    mov rax, [shot_dx]
    cmp rax, 0
    jge clear_dx
    neg rax
clear_dx:
    mov rcx, [shot_dy]
    cmp rcx, 0
    jge clear_dy
    neg rcx
clear_dy:
    cmp rax, rcx
    jge clear_span
    mov rax, rcx
clear_span:
    shr rax, 14
    cmp rax, 2
    jl clear_yes
    mov [shot_steps], rax
    mov rbx, 1
clear_loop:
    cmp rbx, [shot_steps]
    jge clear_yes
    mov rax, [shot_dx]
    imul rax, rbx
    cqo
    idiv qword [shot_steps]
    add rax, [pos_x]
    sar rax, 16
    mov [shot_cx], rax
    mov rax, [shot_dy]
    imul rax, rbx
    cqo
    idiv qword [shot_steps]
    add rax, [pos_y]
    sar rax, 16
    mov rsi, rax
    mov rdi, [shot_cx]
    call map_cell
    test rax, rax
    jnz clear_no
    inc rbx
    jmp clear_loop
clear_yes:
    mov rax, 1
    ret
clear_no:
    xor rax, rax
    ret

shot_n:     dq 0
shot_i:     dq 0
shot_best:  dq 0
shot_dist:  dq 0
shot_dx:    dq 0
shot_dy:    dq 0
shot_fwd:   dq 0
shot_steps: dq 0
shot_cx:    dq 0
