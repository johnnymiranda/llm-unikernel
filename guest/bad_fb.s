; Writes the framebuffer directly instead of calling fillrect: #PF.
start:
    call fb_width
    mov rbx, 0x80000000
    mov dword [rbx], 0xFFFFFF
    call halt_guest

; Scripted repairs for the repair command, one per failed round.
;patch : call vsync
