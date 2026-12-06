# Bare metal: Framework Laptop 13

First boot is the hybrid GRUB ISO, Secure Boot off. The framebuffer is the console. There is no UART on this machine. The native UEFI stub is a separate image and is not the stick this checklist uses.

## Write the stick

`make image` writes `build/llm-unikernel.iso`. That is the image `make test` and `make test-uefi` boot.

Check the USB disk by size with `lsblk`. Pass the whole disk, not a partition. `/dev/sdX` below is a placeholder for that disk.

```sh
make usb DEV=/dev/sdX
make usb DEV=/dev/sdX CONFIRM=yes
```

The first command prints the image size and the disk and does not write. `CONFIRM=yes` overwrites the disk. The target refuses a partition and a disk smaller than the image.

## Secure Boot

The image is unsigned.

1. Insert the stick. Power on and press F2 at the logo to open firmware setup.
2. On the Security page, turn Secure Boot off.
3. Press F10 to save and reset.
4. Press F12 at the logo and choose the USB entry. GRUB's timeout is 0, so the kernel starts on its own.

`Access Denied`, or a menu that finds no bootable option, means Secure Boot is still on or the stick is not the selected device.

## What to photograph

Wait for the `llm-unikernel>` prompt. The `bring-up` block above it is the record. If it has scrolled off, type `diag` and press Enter.

Photograph three things:

1. The `bring-up` block, from the `firmware` line through the `xhci` lines.
2. The prompt.
3. The screen after `help` and Enter.

## How to read the block

| Line | What it means |
| --- | --- |
| `firmware   uefi (grub multiboot2)` | UEFI boot. This is the line the laptop should show. |
| `firmware   bios (grub multiboot2)` | Legacy boot. The image still runs. The laptop port wants the UEFI line. |
| `framebuffer W x H x 32  pitch P  phys 0x...` | Linear 32 bpp framebuffer. `framebuffer absent` means there is nothing to draw on. |
| `acpi       rsdp 0x... rev R oem XXXXXX  xsdt` | RSDP checked out. `xsdt` or `rsdt` is the root that was walked. `oem` is the firmware's six-character id. `(xsdt bad)` means the XSDT failed and the RSDT was used. |
| `acpi       not found` | No usable RSDP. MADT and MCFG will say the same. Photograph this and stop. |
| `madt       lapic 0x...  cpus N  ioapic M` | Local APIC address, processor entries, I/O APIC count. Usable when `cpus` is at least 1 and `ioapic` is at least 1. |
| `madt       not found` or `madt       bad table` | No interrupt topology. The prompt can still appear. |
| `mcfg       ecam 0x...  buses A-B` | PCIe extended config is mapped, and the xHCI scan used it. |
| `mcfg       ecam ... unmapped` | The window could not be mapped. The scan used port I/O. |
| `mcfg       ecam ... empty, port io` | The window mapped and bus 0 was empty there. The scan used port I/O. |
| `mcfg       not found` | Port I/O only. A controller on a bus that mechanism cannot see is reported as no xHCI. |
| `mcfg       bad table` or `mcfg       no segment 0` | The table was present and not usable. The scan used port I/O. |
| `8042       present  config 0xNN` | The controller answered. `help` should echo. The internal keyboard is the one in use. |
| `8042       no response` | No controller, or it did not answer before the timeout. The prompt is visible and keys do nothing. That result is normal. The keyboard path is xHCI HID. |
| `xhci       none` | PCI config was readable and no xHCI (class `0x0c0330`) was found. |
| `xhci       N` plus `xhci 0  BB:DD.F  VVVV:DDDD` | N controllers. The first line is the one a HID driver would claim. |
| `xhci       pci config unavailable` | Bus 0 could not be read. Photograph this and stop. |

If `help` echoes, the 8042 is the keyboard. If the letters never appear, the `8042` line should already say `no response`.

## Native stub

`make` and `make image` build the GRUB ISO only. `make efi-img` builds the stub disk. `make NATIVE_EFI=1` builds both. `make test-native` boots the stub disk on OVMF.

The stub programs GOP, writes a short bone bar through that linear buffer, then calls `ExitBootServices`. The kernel draws the same bring-up block and clears the bar. A bone bar and no text means the stub drew and the kernel did not. Stay on the GRUB stick until the block above has been photographed from it.

## xHCI and HID, next

The image enumerates xHCI. It does not drive it. When the `8042` line is `no response`, or an external port has to work, the driver is one controller and one port:

1. Claim the first `xhci` bus/device/function. Read BAR0 at config `0x10`, and `0x14` when the BAR is 64-bit. Map it. A failed map is a printed line and a stop. Leave every other controller alone.
2. Walk the extended capabilities from `HCCPARAMS1` to `USBLEGSUP` and take ownership from the firmware, with a timeout. If the OS-owned bit never sets, print that and stop.
3. Halt, set `HCRST`, wait until `CNR` is clear. Install one device-context array, one command ring, and one event ring. Set the run bit.
4. Use the first port that reports a connected device. USB2 gets a port reset. USB3 gets a warm reset. Wait until the port is enabled. Leave the other ports alone.
5. Enable Slot, then Address Device with a single control endpoint. `SET_CONFIGURATION` for the boot keyboard interface, `SET_PROTOCOL` 0 (boot protocol), `SET_IDLE` 0.
6. One interrupt IN ring of 8-byte boot reports. Byte 0 is the modifiers. Bytes 2 through 7 are the key usages. Translate those to ASCII and deliver them through `hal_poll_char`.

Boot protocol only: no report protocol, no mouse, no hub on that first pass. On this laptop the keyboard is either on a root port or behind the embedded controller's internal hub. If the controller line is present and keys still do not arrive, the following change is that one hub. Mass storage waits until HID works. The stick that supplied the kernel stays on the firmware path that already loaded it. Resetting that controller while it holds the only copy of the kernel takes the boot device down with it.

## QEMU

`make test` and `make test-uefi` require the bring-up lines on SeaBIOS and OVMF: firmware, RSDP, MADT, a present 8042, and `xhci none`. `make test-bringup` boots the same ISO with the 8042 removed, with ACPI removed under SeaBIOS, and with one `qemu-xhci` device. `make test-native` boots the stub.
