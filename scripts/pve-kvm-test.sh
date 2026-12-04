#!/bin/sh
# Run scripts/kvm-test.sh inside a Proxmox container that has /dev/kvm.
# Ships the working tree, uncommitted changes included, and copies the logs
# and screenshots back to build/pve-kvm/. Starts the container if it is
# stopped and shuts it down again afterwards.
#
# Set in proxmox.local.conf (gitignored):
#   PVE_HOST=root@<proxmox-host>   ssh target for the node
#   PVE_TEST_CT=<ctid>             container with /dev/kvm and the CI packages
#
# One-time container setup on the node (Debian 13 template):
#   pct create <ctid> local:vztmpl/debian-13-standard_<ver>_amd64.tar.zst \
#     --hostname kvm-test --unprivileged 1 --cores 4 --memory 8192 --swap 0 \
#     --rootfs local-lvm:32 --net0 name=eth0,bridge=vmbr0,ip=dhcp \
#     --features nesting=1 --dev0 /dev/kvm,mode=0666
#   pct start <ctid>
#   pct exec <ctid> -- apt-get install -y --no-install-recommends nasm gcc \
#     make binutils grub-pc-bin grub-efi-amd64-bin grub-common xorriso mtools \
#     qemu-system-x86 qemu-utils ovmf python3
# 8 GiB covers the 2048 MiB module test (4 GiB guest). The disk holds a 2 GiB
# module twice (staging tree and ISO) while that test runs.
#
# KVM_TEST_MODULES is passed through; see scripts/kvm-test.sh.
set -eu

ROOT=$(CDPATH= cd -- "$(dirname "$0")/.." && pwd)
if [ -f "$ROOT/proxmox.local.conf" ]; then
    # shellcheck disable=SC1091
    . "$ROOT/proxmox.local.conf"
fi
: "${PVE_HOST:?set PVE_HOST in proxmox.local.conf}"
: "${PVE_TEST_CT:?set PVE_TEST_CT in proxmox.local.conf}"
DEST=/root/llm-unikernel
OUT="$ROOT/build/pve-kvm"
CT=$PVE_TEST_CT

ct() {
    ssh "$PVE_HOST" "pct exec $CT -- $*"
}

started=0
if ! ssh "$PVE_HOST" "pct status $CT" | grep -q running; then
    ssh "$PVE_HOST" "pct start $CT"
    started=1
fi
cleanup() {
    if [ "$started" = 1 ]; then
        ssh "$PVE_HOST" "pct shutdown $CT" || true
    fi
}
trap cleanup EXIT

cd "$ROOT"
ct "sh -c 'rm -rf $DEST && mkdir -p $DEST'"
git ls-files -z -c -o --exclude-standard | COPYFILE_DISABLE=1 xargs -0 tar -czf - \
    | ssh "$PVE_HOST" "pct exec $CT -- tar -xzf - -C $DEST"

status=0
modules=${KVM_TEST_MODULES-"64 640 1024 1536 2047 2048"}
ct "env KVM_TEST_MODULES='$modules' sh $DEST/scripts/kvm-test.sh" || status=$?

mkdir -p "$OUT"
ct "sh -c 'cd $DEST/build && tar -czf - *.log *.png 2>/dev/null'" \
    | tar -xzf - -C "$OUT" || true
echo "logs and screenshots in $OUT"
exit "$status"
