; Recurses until the 64 KiB stack runs out: #PF below the stack window.
start:
    call recurse
recurse:
    push rax
    call recurse
