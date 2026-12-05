; Never gets fixed: each scripted patch trades one failure for another.
start:
    xor ecx, ecx
    div rcx
    call halt_guest

; Scripted repairs for the repair command, one per failed round.
;patch : mov rax, [rcx]
;patch : mov byte [start], 1
;patch : jmp nowhere
;patch : mov rax, [0x100000]
;patch : idiv rcx
;patch : mov rax, rax
