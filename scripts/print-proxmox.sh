#!/bin/sh
# Print generic Proxmox commands. Does not SSH and does not create a disk.
set -eu

ROOT=$(CDPATH= cd -- "$(dirname "$0")/.." && pwd)

VMID=9000
VMNAME=llm-unikernel
MEMORY=512
CORES=2
BRIDGE=vmbr0
ISO_STORAGE=local
DISK_STORAGE=local-lvm
BIOS=seabios
ISO_NAME=llm-unikernel.iso

if [ -f "$ROOT/proxmox.local.conf" ]; then
    # shellcheck disable=SC1091
    . "$ROOT/proxmox.local.conf"
fi

cat <<EOF
# Phase 1 has no disk. $DISK_STORAGE is the placeholder pool if a disk
# appears anyway and has to be removed. Upload the ISO first:
#
#   scp build/llm-unikernel.iso root@<proxmox-host>:/var/lib/vz/template/iso/$ISO_NAME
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

# OVMF instead of SeaBIOS. Secure Boot must stay off: the image is unsigned,
# and with enrolled keys OVMF says "Access Denied". The web UI enrolls keys
# by default, so create the EFI disk here instead:
#   qm set $VMID --bios ovmf --efidisk0 ${DISK_STORAGE}:1,efitype=4m,pre-enrolled-keys=0

# Refresh the ISO after a rebuild:
#   scp build/llm-unikernel.iso root@<proxmox-host>:/var/lib/vz/template/iso/$ISO_NAME
#   qm stop $VMID && qm set $VMID --ide2 ${ISO_STORAGE}:iso/${ISO_NAME},media=cdrom && qm start $VMID
EOF
