; forty random white pixels, then stop
start:
    xor rbx, rbx
loop:
    cmp rbx, 40
    jge done
    call rand
    mov rdi, rax
    and rdi, 511
    call rand
    mov rsi, rax
    and rsi, 255
    mov rdx, 0xFFFFFF
    call putpixel
    inc rbx
    jmp loop
done:
    call ticks
    call vsync
    call halt_guest
