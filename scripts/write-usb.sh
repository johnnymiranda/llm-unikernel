#!/bin/sh
# Write the hybrid GRUB ISO to a whole-disk USB stick.
# Usage: scripts/write-usb.sh <iso> <disk> [yes]
# The third argument must be "yes" to overwrite the disk. Anything else
# prints the plan and leaves the disk alone.
set -eu

ISO=${1:?iso}
DEV=${2:?disk}
CONFIRM=${3:-}

if [ ! -f "$ISO" ]; then
    echo "missing $ISO; run make image" >&2
    exit 1
fi

DEV=$(readlink -f "$DEV")
if [ ! -b "$DEV" ]; then
    echo "$DEV is not a block device" >&2
    exit 1
fi

base=$(basename "$DEV")
sys="/sys/class/block/$base"
if [ -e "$sys/partition" ]; then
    echo "$DEV is a partition. Pass the whole disk." >&2
    exit 1
fi

bytes=$(wc -c < "$ISO" | tr -d ' ')
echo "image  $ISO"
echo "bytes  $bytes"
echo "disk   $DEV"
if [ -r "$sys/size" ]; then
    sectors=$(cat "$sys/size")
    need=$(((bytes + 511) / 512))
    if [ "$sectors" -lt "$need" ]; then
        echo "$DEV is smaller than the image" >&2
        exit 1
    fi
    echo "disk sectors  $sectors"
fi
if command -v lsblk >/dev/null 2>&1; then
    lsblk -d -o NAME,SIZE,TYPE,TRAN,MODEL "$DEV" || true
fi

if [ "$CONFIRM" != "yes" ]; then
    echo "dry run: disk not written. Repeat with CONFIRM=yes to overwrite it."
    exit 0
fi

dd if="$ISO" of="$DEV" bs=4M conv=fsync status=progress
sync
echo "wrote $ISO to $DEV"
echo "Secure Boot must be off. Boot this stick from the firmware menu."
