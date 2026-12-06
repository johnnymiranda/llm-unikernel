; a blue block, then stop
start:
    mov rdi, 16
    mov rsi, 24
    mov rdx, 64
    mov rcx, 32
    mov r8, 0x2060E0
    call fillrect
    call vsync
    call halt_guest
