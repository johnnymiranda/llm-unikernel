; Spins without vsync. The watchdog ends it after 2 seconds.
start:
    mov rcx, 0
spin:
    inc rcx
    jmp spin

; Scripted repairs for the repair command, one per failed round.
;patch 6: call halt_guest
