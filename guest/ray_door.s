; Door generation. `e` opens the door along the facing axis.
; Linked after the column. more_keys is that file's unknown-key hook.

more_keys:
    cmp rax, 'e'
    jne shot_key
    call open_facing
    jmp read_keys

; Walk the dominant axis, at most 8 cells. A wall stops the walk.
; A door is cleared and the walk stops. The cell we stand in is not tested.
open_facing:
    mov rax, [ang]
    call cos_at
    mov r12, rax
    mov rax, [ang]
    call sin_at
    mov r13, rax
    mov rax, [pos_x]
    sar rax, 16
    mov r14, rax
    mov rax, [pos_y]
    sar rax, 16
    mov r15, rax
    xor rbx, rbx
open_step:
    cmp rbx, 8
    jge open_done
    mov rax, r12
    mov rcx, r13
    cmp rax, 0
    jge open_cos_abs
    neg rax
open_cos_abs:
    cmp rcx, 0
    jge open_sin_abs
    neg rcx
open_sin_abs:
    cmp rax, rcx
    jl open_step_row
    cmp r12, 0
    jl open_dec_col
    inc r14
    jmp open_look
open_dec_col:
    dec r14
    jmp open_look
open_step_row:
    cmp r13, 0
    jl open_dec_row
    inc r15
    jmp open_look
open_dec_row:
    dec r15
open_look:
    mov rdi, r14
    mov rsi, r15
    call cell_at
    test rax, rax
    jz open_next
    mov rcx, rax
    shr rcx, 24
    test rcx, rcx
    jz open_done
    mov rdi, r14
    mov rsi, r15
    call door_open
    test rax, rax
    jz open_done
    mov rax, [grid_on]
    test rax, rax
    jz open_done
    mov rax, r15
    imul rax, [grid_w]
    add rax, r14
    mov qword [grid+rax*8], 0
    jmp open_done
open_next:
    inc rbx
    jmp open_step
open_done:
    ret
