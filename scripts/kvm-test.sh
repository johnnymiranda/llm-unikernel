#!/bin/sh
# The CI boot and module tests, run with KVM instead of TCG, so the timings
# come from real hardware. Needs a writable /dev/kvm and the CI packages (see
# .github/workflows/boot.yml). scripts/pve-kvm-test.sh runs this in a Proxmox
# container. Fails rather than falling back to TCG when KVM is missing.
#
#   KVM_TEST_MODULES="64 640"  module sizes in MiB (default: the CI matrix)
#   KVM_TEST_MODULES=          boot tests only
set -eu
cd "$(dirname "$0")/.."

if [ ! -w /dev/kvm ]; then
    echo "kvm-test: /dev/kvm is missing or not writable" >&2
    exit 1
fi
export BOOT_TEST_ACCEL=kvm
MODULES=${KVM_TEST_MODULES-"64 640 1024 1536 2047 2048"}

mkdir -p build
if ! make iso efi-img >build/make.log 2>&1; then
    cat build/make.log >&2
    exit 1
fi
fail=0
run() {
    if ! python3 scripts/boot_test.py "$@"; then
        fail=1
    fi
}

# All three profiles on both firmwares, as the CI boot job does.
run --firmware bios
run --firmware uefi
run --firmware uefi-native

for mib in $MODULES; do
    for fw in bios uefi; do
        # GRUB i386-pc stops at 2 GiB (docs/DESIGN.md). 2047 holds the BIOS
        # edge, so it only runs on BIOS, and 2048 only on UEFI.
        if [ "$mib" -ge 2048 ] && [ "$fw" = bios ]; then continue; fi
        if [ "$mib" = 2047 ] && [ "$fw" = uefi ]; then continue; fi
        run --firmware "$fw" --profile qemu --module-mib "$mib" --clean
    done
done

if [ "$fail" -ne 0 ]; then
    echo "kvm-test: FAILED" >&2
    exit 1
fi
echo "kvm-test: all passed"
