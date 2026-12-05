; docs/DESIGN.md's example: one amber rectangle, then stop.
start:
    mov rdi, 40
    mov rsi, 40
    mov rdx, 80
    mov rcx, 24
    mov r8, 0xF0A202
    call fillrect
    call vsync
    call halt_guest
