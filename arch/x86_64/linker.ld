ENTRY(_start)
OUTPUT_FORMAT(elf64-x86-64)
OUTPUT_ARCH(i386:x86-64)

/* Image lives in the low identity map. Guest programs (phase 5) are mapped at
   0x40000000, so this file must not grow into that window. The AP trampoline
   is reserved at physical 0x8000 and is not part of this image.
   Code is executable, data and page tables are writable, nothing is both. */

PHDRS
{
    text   PT_LOAD FLAGS(5); /* PF_R|PF_X */
    rodata PT_LOAD FLAGS(4); /* PF_R */
    data   PT_LOAD FLAGS(6); /* PF_R|PF_W */
}

SECTIONS
{
    . = 1M;
    __image_start = .;

    .multiboot ALIGN(8) : {
        *(.multiboot)
    } :text

    .text ALIGN(16) : {
        *(.boot)
        *(.text .text.*)
    } :text

    .rodata ALIGN(16) : {
        *(.rodata .rodata.*)
    } :rodata

    .data ALIGN(16) : {
        *(.data .data.*)
    } :data

    . = ALIGN(4096);
    .pages : {
        __pages_start = .;
        *(.pages)
        __pages_end = .;
    } :data

    .bss ALIGN(16) : {
        __bss_start = .;
        *(.bss .bss.*)
        *(COMMON)
        . = ALIGN(16);
        __bss_end = .;
    } :data

    __image_end = .;

    ASSERT(__image_end > 1M, "empty image")
    ASSERT(__image_end <= 16M, "kernel image exceeds 16 MiB")

    /DISCARD/ : {
        *(.eh_frame)
        *(.eh_frame_hdr)
        *(.comment)
        *(.note.GNU-stack)
    }
}
