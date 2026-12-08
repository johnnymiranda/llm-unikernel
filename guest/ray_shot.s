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

; 1 when every cell the segment crosses is empty. A diagonal step
; also tests both side cells, so the ray cannot skip a corner. The
; sprite's own cell is not a wall.
shot_clear:
    mov rax, [pos_x]
    sar rax, 16
    mov [shot_x], rax
    mov rax, [pos_y]
    sar rax, 16
    mov [shot_y], rax
    mov rax, [pos_x]
    add rax, [shot_dx]
    sar rax, 16
    mov [shot_tx], rax
    mov rax, [pos_y]
    add rax, [shot_dy]
    sar rax, 16
    mov [shot_ty], rax
    mov rax, [shot_x]
    cmp rax, [shot_tx]
    jne clear_setup
    mov rax, [shot_y]
    cmp rax, [shot_ty]
    je clear_yes
clear_setup:
    mov rax, [shot_tx]
    sub rax, [shot_x]
    mov rcx, 1
    cmp rax, 0
    jge clear_sx
    neg rax
    mov rcx, -1
clear_sx:
    mov [shot_adx], rax
    mov [shot_sx], rcx
    mov rax, [shot_ty]
    sub rax, [shot_y]
    mov rcx, 1
    cmp rax, 0
    jge clear_sy
    neg rax
    mov rcx, -1
clear_sy:
    mov [shot_ady], rax
    mov [shot_sy], rcx
    mov rax, [shot_adx]
    sub rax, [shot_ady]
    mov [shot_err], rax
    xor rbx, rbx
clear_loop:
    inc rbx
    cmp rbx, 64
    jg clear_no
    mov rax, [shot_err]
    shl rax, 1
    mov r14, rax
    xor r12, r12
    xor r13, r13
    mov rcx, [shot_ady]
    neg rcx
    cmp r14, rcx
    jle clear_nox
    mov rcx, [shot_err]
    sub rcx, [shot_ady]
    mov [shot_err], rcx
    mov rcx, [shot_x]
    add rcx, [shot_sx]
    mov [shot_x], rcx
    mov r12, 1
clear_nox:
    cmp r14, [shot_adx]
    jge clear_noy
    mov rcx, [shot_err]
    add rcx, [shot_adx]
    mov [shot_err], rcx
    mov rcx, [shot_y]
    add rcx, [shot_sy]
    mov [shot_y], rcx
    mov r13, 1
clear_noy:
    test r12, r12
    jz clear_cell
    test r13, r13
    jz clear_cell
    mov rdi, [shot_x]
    sub rdi, [shot_sx]
    mov rsi, [shot_y]
    call cell_at
    test rax, rax
    jnz clear_no
    mov rdi, [shot_x]
    mov rsi, [shot_y]
    sub rsi, [shot_sy]
    call cell_at
    test rax, rax
    jnz clear_no
clear_cell:
    mov rax, [shot_x]
    cmp rax, [shot_tx]
    jne clear_solid
    mov rax, [shot_y]
    cmp rax, [shot_ty]
    je clear_yes
clear_solid:
    mov rdi, [shot_x]
    mov rsi, [shot_y]
    call cell_at
    test rax, rax
    jnz clear_no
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
shot_x:     dq 0
shot_y:     dq 0
shot_tx:    dq 0
shot_ty:    dq 0
shot_adx:   dq 0
shot_ady:   dq 0
shot_sx:    dq 0
shot_sy:    dq 0
shot_err:   dq 0
