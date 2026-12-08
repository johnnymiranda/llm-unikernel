; DDA column. The kernel owns the map. This file copies it once and
; reads the copy. `ray` links ray_door.s, ray_sprite.s, and ray_shot.s
; after this file. An unknown key jumps to more_keys. draw_view calls
; draw_sprites once the columns are up. w/s move, a/d turn, q quits.
; A step slides on an open axis and stays put on a solid one.
; Positions are 16.16 cell units. Columns whose wall height matches
; within BAND pixels are one rectangle. A flat wall does not change
; height, so it is one rectangle.

STRIDE equ 1
TURN   equ 4
ONE    equ 65536
FRAC   equ 65535
FOV    equ 43691
CEIL   equ 0x161210
FLOOR  equ 0x3C2A22
BIG    equ 0x7fffffff
COPY   equ 16
GRID   equ 256
ZCAP   equ 2048
BAND   equ 8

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
    call load_map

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

; rdi, rsi are 16.16 deltas. Each axis lands when that cell is empty,
; so a diagonal step slides along a wall instead of cutting the corner.
try_move:
    mov [move_dx], rdi
    mov [move_dy], rsi
    mov rax, [pos_x]
    add rax, rdi
    mov [try_x], rax
    sar rax, 16
    mov rdi, rax
    mov rax, [pos_y]
    sar rax, 16
    mov rsi, rax
    call cell_at
    test rax, rax
    jnz move_y
    mov rax, [try_x]
    mov [pos_x], rax
move_y:
    mov rax, [pos_y]
    add rax, [move_dy]
    mov [try_y], rax
    mov rax, [pos_x]
    sar rax, 16
    mov rdi, rax
    mov rax, [try_y]
    sar rax, 16
    mov rsi, rax
    call cell_at
    test rax, rax
    jnz try_stop
    mov rax, [try_y]
    mov [pos_y], rax
try_stop:
    ret

draw_view:
    mov qword [span_on], 0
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
    call flush_span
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
    mov [perp], rax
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
    add rax, BAND - 1
    and rax, -BAND
    cmp rax, rcx
    jle height_band
    mov rax, rcx
height_band:
    mov [line_h], rax
    mov rcx, [fb_h]
    sub rcx, rax
    shr rcx, 1
    mov [draw_y], rcx
    jmp consider_span

dda_miss:
    mov rax, [fb_h]
    shr rax, 1
    mov [draw_y], rax
    mov qword [line_h], 0
    mov qword [hit_color], 0
    mov qword [perp], BIG
    jmp consider_span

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

cos_at:
    add rax, 64
sin_at:
    and rax, 255
    mov rax, [sintab+rax*8]
    ret

; 16 by 16 copy. The kernel stays the source of truth. Out of the copy
; is the solid value map_cell returns for a cell that does not exist.
load_map:
    call map_w
    mov [mapw], rax
    call map_h
    mov [maph], rax
    mov rdi, -1
    mov rsi, -1
    call map_cell
    mov [solid], rax
    xor r12, r12
load_row:
    cmp r12, [maph]
    jge load_done
    cmp r12, COPY
    jge load_done
    xor r13, r13
load_col:
    cmp r13, [mapw]
    jge load_next
    cmp r13, COPY
    jge load_next
    mov rdi, r13
    mov rsi, r12
    call map_cell
    mov r14, rax
    mov rdi, r13
    mov rsi, r12
    call cell_index
    cmp rax, 0
    jl load_skip
    mov [grid+rax*8], r14
load_skip:
    inc r13
    jmp load_col
load_next:
    inc r12
    jmp load_row
load_done:
    ret

; rdi, rsi cell. rax is the index, or -1.
cell_index:
    cmp rdi, 0
    jl cell_index_no
    cmp rsi, 0
    jl cell_index_no
    cmp rdi, COPY
    jge cell_index_no
    cmp rsi, COPY
    jge cell_index_no
    cmp rdi, [mapw]
    jge cell_index_no
    cmp rsi, [maph]
    jge cell_index_no
    mov rax, rsi
    imul rax, [mapw]
    add rax, rdi
    cmp rax, GRID
    jge cell_index_no
    ret
cell_index_no:
    mov rax, -1
    ret

cell_at:
    call cell_index
    cmp rax, 0
    jl cell_solid
    mov rax, [grid+rax*8]
    ret
cell_solid:
    mov rax, [solid]
    ret

cell_clear:
    call cell_index
    cmp rax, 0
    jl cell_clear_ret
    mov qword [grid+rax*8], 0
cell_clear_ret:
    ret

; Group this column with the open span, or flush and start one.
; perp is the 16.16 depth. A miss stores a far value. Columns past
; ZCAP are drawn and not depth-tested.
consider_span:
    mov rax, [col]
    cmp rax, ZCAP
    jge span_join
    mov rcx, [perp]
    mov [zbuf+rax*8], rcx
span_join:
    cmp qword [span_on], 0
    jz span_new
    mov rax, [draw_y]
    cmp rax, [span_y]
    jne span_flush_new
    mov rax, [line_h]
    cmp rax, [span_h]
    jne span_flush_new
    mov rax, [hit_color]
    cmp rax, [span_rgb]
    jne span_flush_new
    mov rax, [span_x]
    add rax, [span_w]
    cmp rax, [col]
    jne span_flush_new
    mov rax, [span_w]
    add rax, STRIDE
    mov [span_w], rax
    ret
span_flush_new:
    call flush_span
span_new:
    mov qword [span_on], 1
    mov rax, [col]
    mov [span_x], rax
    mov qword [span_w], STRIDE
    mov rax, [draw_y]
    mov [span_y], rax
    mov rax, [line_h]
    mov [span_h], rax
    mov rax, [hit_color]
    mov [span_rgb], rax
    ret

; Ceiling, wall, and floor. A band of height 0 is not a call.
flush_span:
    cmp qword [span_on], 0
    jz flush_ret
    mov qword [span_on], 0
    cmp qword [span_y], 0
    jle flush_wall
    mov rdi, [span_x]
    xor rsi, rsi
    mov rdx, [span_w]
    mov rcx, [span_y]
    mov r8, CEIL
    call fillrect
flush_wall:
    cmp qword [span_h], 0
    jle flush_floor
    mov rdi, [span_x]
    mov rsi, [span_y]
    mov rdx, [span_w]
    mov rcx, [span_h]
    mov r8, [span_rgb]
    call fillrect
flush_floor:
    mov rax, [span_y]
    add rax, [span_h]
    mov rcx, [fb_h]
    sub rcx, rax
    cmp rcx, 0
    jle flush_ret
    mov rdi, [span_x]
    mov rsi, rax
    mov rdx, [span_w]
    mov r8, FLOOR
    call fillrect
flush_ret:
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
move_dx:  dq 0
move_dy:  dq 0
perp:     dq 0
mapw:     dq 0
maph:     dq 0
solid:    dq 0
span_on:  dq 0
span_x:   dq 0
span_w:   dq 0
span_y:   dq 0
span_h:   dq 0
span_rgb: dq 0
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
grid:     resq 256
zbuf:     resq 2048
