#!/bin/sh
# mkefiimg.sh OUT STUB ELF [MODEL] [TESTMOD]
# Raw disk image: MBR, one EFI system partition (type 0xEF) from 1 MiB, FAT32.
# Holds \EFI\BOOT\BOOTX64.EFI, \boot\llm-unikernel.elf, and optionally
# \boot\model.bin and \boot\test.mod. Needs sfdisk and mtools, no root.
set -eu
OUT=$1
STUB=$2
ELF=$3
MODEL=${4:-}
TESTMOD=${5:-}

bytes=0
for f in "$STUB" "$ELF" $MODEL $TESTMOD; do
    bytes=$((bytes + $(wc -c < "$f")))
done
# Files plus FAT overhead and slack, at least 64 MiB so FAT32 is valid.
mib=$((bytes / 1048576 * 105 / 100 + 32))
[ "$mib" -lt 64 ] && mib=64

rm -f "$OUT"
truncate -s "${mib}M" "$OUT"
printf 'label: dos\nstart=2048, type=ef\n' | sfdisk -q "$OUT"
sectors=$((mib * 2048 - 2048))
img="$OUT@@1M"
mformat -i "$img" -F -T "$sectors" -v LLMUK ::
mmd -i "$img" ::/EFI ::/EFI/BOOT ::/boot
mcopy -i "$img" "$STUB" ::/EFI/BOOT/BOOTX64.EFI
mcopy -i "$img" "$ELF" ::/boot/llm-unikernel.elf
if [ -n "$MODEL" ]; then
    mcopy -i "$img" "$MODEL" ::/boot/model.bin
fi
if [ -n "$TESTMOD" ]; then
    mcopy -i "$img" "$TESTMOD" ::/boot/test.mod
fi
echo "$OUT: $mib MiB"
