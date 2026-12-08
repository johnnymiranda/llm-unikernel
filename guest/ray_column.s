; DDA column. The kernel owns the map. load_grid copies it once per run and the
; cast reads the copy, so a step is not a syscall. door_open clears the kernel
; cell and the copy. A cell outside the copy still calls map_cell.
; `ray` links ray_door.s, ray_shot.s, and ray_sprite.s after this file. An unknown key
; jumps to more_keys. draw_view calls draw_sprites once the columns are up.
; w/s move, a/d turn, q quits. Positions are 16.16 cell units.
; draw_view reports the player with player_at. Within 1.25 cells the kernel
; walks the enemy off its row.

STRIDE equ 8
TURN   equ 4
ONE    equ 65536
FRAC   equ 65535
FOV    equ 43691
CEIL   equ 0x161210
FLOOR  equ 0x3C2A22
BIG    equ 0x7fffffff

start:
    call fb_width
    mov [fb_w], rax
    call fb_height
    mov [fb_h], rax
    call spawn_x
    mov [pos_x], rax
    call spawn_y
    mov [pos_y], rax
    call spawn_ang
    mov [ang], rax
    call load_grid

frame:
    call draw_view
    call vsync
    call read_keys
    jmp frame

quit:
    call halt_guest

; Drain the keyboard. A burst of keys applies in this frame.
read_keys:
    call getkey
    test rax, rax
    jz keys_done
    cmp rax, 'q'
    je quit
    cmp rax, 'w'
    je key_forward
    cmp rax, 's'
    je key_back
    cmp rax, 'a'
    je key_left
    cmp rax, 'd'
    je key_right
    jmp more_keys
key_forward:
    mov rax, [ang]
    call cos_at
    sar rax, 2
    mov rdi, rax
    mov rax, [ang]
    call sin_at
    sar rax, 2
    mov rsi, rax
    call try_move
    jmp read_keys
key_back:
    mov rax, [ang]
    call cos_at
    neg rax
    sar rax, 2
    mov rdi, rax
    mov rax, [ang]
    call sin_at
    neg rax
    sar rax, 2
    mov rsi, rax
    call try_move
    jmp read_keys
key_left:
    mov rax, [ang]
    sub rax, TURN
    and rax, 255
    mov [ang], rax
    jmp read_keys
key_right:
    mov rax, [ang]
    add rax, TURN
    and rax, 255
    mov [ang], rax
    jmp read_keys
keys_done:
    ret

; rdi, rsi are 16.16 deltas. Stay put if the destination cell is not empty.
try_move:
    mov rax, [pos_x]
    add rax, rdi
    mov rcx, [pos_y]
    add rcx, rsi
    mov [try_x], rax
    mov [try_y], rcx
    sar rax, 16
    sar rcx, 16
    mov rdi, rax
    mov rsi, rcx
    call cell_at
    test rax, rax
    jnz try_stop
    mov rax, [try_x]
    mov [pos_x], rax
    mov rax, [try_y]
    mov [pos_y], rax
try_stop:
    ret

draw_view:
    mov rdi, [pos_x]
    mov rsi, [pos_y]
    call player_at
    mov rax, [ang]
    call cos_at
    mov [dir_x], rax
    mov rax, [ang]
    call sin_at
    mov [dir_y], rax
    mov rax, [dir_y]
    neg rax
    imul rax, rax, FOV
    sar rax, 16
    mov [plane_x], rax
    mov rax, [dir_x]
    imul rax, rax, FOV
    sar rax, 16
    mov [plane_y], rax
    mov qword [col], 0
draw_col:
    mov rax, [col]
    cmp rax, [fb_w]
    jge draw_done
    call cast_column
    add qword [col], STRIDE
    jmp draw_col
draw_done:
    call draw_sprites
    ret

; One stripe. Fixed-point DDA: delta is abs(1/ray) in 16.16.
cast_column:
    mov rax, [col]
    shl rax, 1
    sub rax, [fb_w]
    imul rax, rax, ONE
    cqo
    mov rcx, [fb_w]
    idiv rcx
    mov [camera], rax
    mov rax, [plane_x]
    imul rax, [camera]
    sar rax, 16
    add rax, [dir_x]
    mov [ray_x], rax
    mov rax, [plane_y]
    imul rax, [camera]
    sar rax, 16
    add rax, [dir_y]
    mov [ray_y], rax
    mov rax, [ray_x]
    call delta_of
    mov [delta_x], rax
    mov rax, [ray_y]
    call delta_of
    mov [delta_y], rax
    mov rax, [pos_x]
    sar rax, 16
    mov [map_x], rax
    mov rax, [pos_y]
    sar rax, 16
    mov [map_y], rax

    mov rax, [ray_x]
    cmp rax, 0
    jl step_x_neg
    mov qword [step_x], 1
    mov rax, [pos_x]
    and rax, FRAC
    mov rcx, ONE
    sub rcx, rax
    jmp side_x_mul
step_x_neg:
    mov qword [step_x], -1
    mov rcx, [pos_x]
    and rcx, FRAC
side_x_mul:
    mov rax, [delta_x]
    imul rax, rcx
    sar rax, 16
    mov [side_x], rax

    mov rax, [ray_y]
    cmp rax, 0
    jl step_y_neg
    mov qword [step_y], 1
    mov rax, [pos_y]
    and rax, FRAC
    mov rcx, ONE
    sub rcx, rax
    jmp side_y_mul
step_y_neg:
    mov qword [step_y], -1
    mov rcx, [pos_y]
    and rcx, FRAC
side_y_mul:
    mov rax, [delta_y]
    imul rax, rcx
    sar rax, 16
    mov [side_y], rax

    xor rbx, rbx
dda_step:
    cmp rbx, 64
    jge dda_miss
    mov rax, [side_x]
    cmp rax, [side_y]
    jge dda_step_y
    mov rax, [delta_x]
    add [side_x], rax
    mov rax, [step_x]
    add [map_x], rax
    mov qword [hit_side], 0
    jmp dda_look
dda_step_y:
    mov rax, [delta_y]
    add [side_y], rax
    mov rax, [step_y]
    add [map_y], rax
    mov qword [hit_side], 1
dda_look:
    mov rdi, [map_x]
    mov rsi, [map_y]
    call cell_at
    test rax, rax
    jnz dda_hit
    inc rbx
    jmp dda_step

dda_hit:
    and rax, 0xFFFFFF
    mov [hit_color], rax
    mov rax, [hit_side]
    test rax, rax
    jnz perp_y
    mov rax, [side_x]
    sub rax, [delta_x]
    jmp perp_have
perp_y:
    mov rax, [side_y]
    sub rax, [delta_y]
perp_have:
    cmp rax, 0
    jg perp_pos
    mov rax, 1
perp_pos:
    mov rcx, rax
    mov rax, [fb_h]
    shl rax, 16
    cqo
    idiv rcx
    mov rcx, [fb_h]
    cmp rax, rcx
    jle height_ok
    mov rax, rcx
height_ok:
    mov [line_h], rax
    mov rcx, [fb_h]
    sub rcx, rax
    shr rcx, 1
    mov [draw_y], rcx
    mov rdi, [col]
    xor rsi, rsi
    mov rdx, STRIDE
    mov rcx, [draw_y]
    mov r8, CEIL
    call fillrect
    mov rdi, [col]
    mov rsi, [draw_y]
    mov rdx, STRIDE
    mov rcx, [line_h]
    mov r8, [hit_color]
    call fillrect
    mov rax, [draw_y]
    add rax, [line_h]
    mov rdi, [col]
    mov rsi, rax
    mov rdx, STRIDE
    mov rcx, [fb_h]
    sub rcx, rax
    mov r8, FLOOR
    call fillrect
    ret

dda_miss:
    mov rax, [fb_h]
    shr rax, 1
    mov [draw_y], rax
    mov rdi, [col]
    xor rsi, rsi
    mov rdx, STRIDE
    mov rcx, [draw_y]
    mov r8, CEIL
    call fillrect
    mov rdi, [col]
    mov rsi, [draw_y]
    mov rdx, STRIDE
    mov rcx, [fb_h]
    sub rcx, rsi
    mov r8, FLOOR
    call fillrect
    ret

; abs(1/ray) in 16.16. A zero ray gets a distance no column will step.
; The dividend is 2^32. shl by 32 is masked to 0 on this ISA, so it is loaded.
delta_of:
    test rax, rax
    jnz delta_live
    mov rax, BIG
    ret
delta_live:
    cmp rax, 0
    jge delta_pos
    neg rax
delta_pos:
    mov rcx, rax
    mov rax, 0x100000000
    cqo
    idiv rcx
    ret

; rdi, rsi are a cell. The copy covers map_w by map_h, up to 256 cells.
load_grid:
    call map_w
    mov [grid_w], rax
    call map_h
    mov [grid_h], rax
    imul rax, [grid_w]
    cmp rax, 256
    jg load_off
    mov qword [grid_on], 1
    xor r12, r12
load_y:
    cmp r12, [grid_h]
    jge load_done
    xor r13, r13
load_x:
    cmp r13, [grid_w]
    jge load_ny
    mov rdi, r13
    mov rsi, r12
    call map_cell
    mov rcx, r12
    imul rcx, [grid_w]
    add rcx, r13
    mov [grid+rcx*8], rax
    inc r13
    jmp load_x
load_ny:
    inc r12
    jmp load_y
load_off:
    mov qword [grid_on], 0
load_done:
    ret

; Preserves every register except rax. Out of range goes to the kernel.
cell_at:
    mov rax, [grid_on]
    test rax, rax
    jz cell_kern
    cmp rdi, 0
    jl cell_kern
    cmp rsi, 0
    jl cell_kern
    cmp rdi, [grid_w]
    jge cell_kern
    cmp rsi, [grid_h]
    jge cell_kern
    mov rax, rsi
    imul rax, [grid_w]
    add rax, rdi
    mov rax, [grid+rax*8]
    ret
cell_kern:
    call map_cell
    ret

cos_at:
    add rax, 64
sin_at:
    and rax, 255
    mov rax, [sintab+rax*8]
    ret

fb_w:     dq 0
fb_h:     dq 0
pos_x:    dq 0
pos_y:    dq 0
ang:      dq 0
col:      dq 0
dir_x:    dq 0
dir_y:    dq 0
plane_x:  dq 0
plane_y:  dq 0
camera:   dq 0
ray_x:    dq 0
ray_y:    dq 0
map_x:    dq 0
map_y:    dq 0
delta_x:  dq 0
delta_y:  dq 0
side_x:   dq 0
side_y:   dq 0
step_x:   dq 0
step_y:   dq 0
hit_side: dq 0
hit_color: dq 0
line_h:   dq 0
draw_y:   dq 0
try_x:    dq 0
try_y:    dq 0
grid_w:   dq 0
grid_h:   dq 0
grid_on:  dq 0
grid:     resq 256
sintab:
    dq 0, 1608, 3216, 4821, 6424, 8022, 9616, 11204
    dq 12785, 14359, 15924, 17479, 19024, 20557, 22078, 23586
    dq 25080, 26558, 28020, 29466, 30893, 32303, 33692, 35062
    dq 36410, 37736, 39040, 40320, 41576, 42806, 44011, 45190
    dq 46341, 47464, 48559, 49624, 50660, 51665, 52639, 53581
    dq 54491, 55368, 56212, 57022, 57798, 58538, 59244, 59914
    dq 60547, 61145, 61705, 62228, 62714, 63162, 63572, 63944
    dq 64277, 64571, 64827, 65043, 65220, 65358, 65457, 65516
    dq 65536, 65516, 65457, 65358, 65220, 65043, 64827, 64571
    dq 64277, 63944, 63572, 63162, 62714, 62228, 61705, 61145
    dq 60547, 59914, 59244, 58538, 57798, 57022, 56212, 55368
    dq 54491, 53581, 52639, 51665, 50660, 49624, 48559, 47464
    dq 46341, 45190, 44011, 42806, 41576, 40320, 39040, 37736
    dq 36410, 35062, 33692, 32303, 30893, 29466, 28020, 26558
    dq 25080, 23586, 22078, 20557, 19024, 17479, 15924, 14359
    dq 12785, 11204, 9616, 8022, 6424, 4821, 3216, 1608
    dq 0, -1608, -3216, -4821, -6424, -8022, -9616, -11204
    dq -12785, -14359, -15924, -17479, -19024, -20557, -22078, -23586
    dq -25080, -26558, -28020, -29466, -30893, -32303, -33692, -35062
    dq -36410, -37736, -39040, -40320, -41576, -42806, -44011, -45190
    dq -46341, -47464, -48559, -49624, -50660, -51665, -52639, -53581
    dq -54491, -55368, -56212, -57022, -57798, -58538, -59244, -59914
    dq -60547, -61145, -61705, -62228, -62714, -63162, -63572, -63944
    dq -64277, -64571, -64827, -65043, -65220, -65358, -65457, -65516
    dq -65536, -65516, -65457, -65358, -65220, -65043, -64827, -64571
    dq -64277, -63944, -63572, -63162, -62714, -62228, -61705, -61145
    dq -60547, -59914, -59244, -58538, -57798, -57022, -56212, -55368
    dq -54491, -53581, -52639, -51665, -50660, -49624, -48559, -47464
    dq -46341, -45190, -44011, -42806, -41576, -40320, -39040, -37736
    dq -36410, -35062, -33692, -32303, -30893, -29466, -28020, -26558
    dq -25080, -23586, -22078, -20557, -19024, -17479, -15924, -14359
    dq -12785, -11204, -9616, -8022, -6424, -4821, -3216, -1608
