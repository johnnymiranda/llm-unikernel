; one vertical strip of pixels, then stop
start:
    call fb_height
    mov rbx, rax
    xor rcx, rcx
col:
    cmp rcx, rbx
    jge done
    mov rdi, 160
    mov rsi, rcx
    mov rdx, 0x44AAFF
    call putpixel
    inc rcx
    jmp col
done:
    call vsync
    call halt_guest
