; Recurses until the 64 KiB stack runs out: #PF below the stack window.
start:
    call recurse
recurse:
    push rax
    call recurse

; Scripted repairs for the repair command, one per failed round.
;patch 6: call halt_guest
