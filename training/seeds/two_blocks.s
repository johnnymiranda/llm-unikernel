; two still blocks, then stop
start:
    mov rdi, 20
    mov rsi, 30
    mov rdx, 48
    mov rcx, 20
    mov r8, 0xC04040
    call fillrect
    mov rdi, 90
    mov rsi, 70
    mov rdx, 36
    mov rcx, 36
    mov r8, 0x40A0C0
    call fillrect
    call vsync
    call halt_guest
