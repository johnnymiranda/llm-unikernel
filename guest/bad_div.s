; Divides by zero: #DE.
start:
    mov rax, 100
    xor ecx, ecx
    cqo
    div rcx
    call halt_guest

; Scripted repairs for the repair command, one per failed round.
;patch 4: mov ecx, 3
