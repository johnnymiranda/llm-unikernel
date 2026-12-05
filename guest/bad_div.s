; Divides by zero: #DE.
start:
    mov rax, 100
    xor ecx, ecx
    cqo
    div rcx
    call halt_guest
