; Reads kernel memory through the identity map. Supervisor only: #PF.
start:
    mov rbx, 0x100000
    mov rax, [rbx]
    call halt_guest

; Scripted repairs for the repair command, one per failed round.
;patch : mov rax, rbx
