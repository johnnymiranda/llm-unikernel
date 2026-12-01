#!/bin/sh
# Print generic Proxmox commands. Does not SSH and does not create a disk.
set -eu

ROOT=$(CDPATH= cd -- "$(dirname "$0")/.." && pwd)

VMID=9000
VMNAME=doomkern
MEMORY=512
CORES=2
BRIDGE=vmbr0
ISO_STORAGE=local
DISK_STORAGE=local-lvm
BIOS=seabios
ISO_NAME=doomkern.iso

if [ -f "$ROOT/proxmox.local.conf" ]; then
    # shellcheck disable=SC1091
    . "$ROOT/proxmox.local.conf"
fi

cat <<EOF
# Phase 1 has no disk. $DISK_STORAGE is the placeholder pool if a disk
# appears anyway and has to be removed. Upload the ISO first:
#
#   scp build/doomkern.iso root@<proxmox-host>:/var/lib/vz/template/iso/$ISO_NAME
#
# <proxmox-host> is a placeholder. Put a real target only in proxmox.local.conf,
# which is gitignored, and do not commit it.

qm create $VMID \\
  --name $VMNAME \\
  --memory $MEMORY \\
  --cores $CORES \\
  --cpu host \\
  --ostype other \\
  --bios $BIOS \\
  --machine pc \\
  --vga std \\
  --serial0 socket \\
  --net0 virtio,bridge=$BRIDGE \\
  --scsihw virtio-scsi-pci \\
  --ide2 ${ISO_STORAGE}:iso/${ISO_NAME},media=cdrom \\
  --boot order=ide2

qm config $VMID
# If a disk was created anyway (scsi0, virtio0, ...), delete it. Example:
#   qm set $VMID --delete scsi0

qm start $VMID
# Framebuffer: the noVNC console.
# Serial:      qm terminal $VMID

# OVMF instead of SeaBIOS:  qm set $VMID --bios ovmf
# The ISO is hybrid and was booted both ways under QEMU.
EOF
