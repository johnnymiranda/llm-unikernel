; Writes its own code. The code window is never writable: #PF.
start:
    mov rdi, 10
    mov byte [start], 0x90
    call halt_guest
