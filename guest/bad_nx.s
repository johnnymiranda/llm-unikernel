; Jumps into its data. The data window is never executable: #PF on fetch.
start:
    mov rax, payload
    jmp rax
payload: db 0xC3

; Scripted repairs for the repair command, one per failed round.
;patch 4: call halt_guest
