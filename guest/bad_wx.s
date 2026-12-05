; Writes its own code. The code window is never writable: #PF.
start:
    mov rdi, 10
    mov byte [start], 0x90
    call halt_guest

; Scripted repairs for the repair command, one per failed round.
;patch 4: mov byte [scratch], 0x90
;patch 4: mov byte [rsp-8], 0x90
