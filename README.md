# doomkern

A diskless x86-64 kernel. Phase 1 boots in QEMU, enters long mode, draws a framebuffer console, and reads the keyboard.

The goal is a small model inside that kernel, writing x86-64 assembly. An in-kernel assembler assembles it, a ring-3 sandbox runs it, and a fault goes back to the model as a patch. Playable Doom is the last step, staged, and it is a Doom-like with original maps. [`docs/DESIGN.md`](docs/DESIGN.md) is the architecture and the roadmap. [`docs/TRAINING.md`](docs/TRAINING.md) is the fine-tune.

![doomkern prompt on the framebuffer](docs/boot.png)

## Inspiration

This project is inspired by Alexey Fateev ([@superalesha](https://x.com/superalesha)). His Zero-App OS is a 115 KB hand-written NASM Multiboot kernel that maps a quantized model into RAM, streams generated x86-64 into a micro-assembler, and runs the result in a ring-3 sandbox, including a repair pass on page faults and illegal opcodes.

Original post: <https://x.com/superalesha/status/2127470584405565897>

doomkern does not copy that kernel. The boot stub is NASM. The rest is freestanding C, because the thing being built is the sandbox and the repair loop, not a size contest.

## Build

Host packages: `gcc`, `nasm`, `make`, `grub-pc-bin`, `grub-efi-amd64-bin`, `grub-common`, `xorriso`, `mtools`, `qemu-system-x86`, `python3`. The UEFI test also wants `ovmf`.

```sh
make image    # build/doomkern.iso, hybrid BIOS and UEFI
make run      # QEMU, serial on the terminal
make test     # SeaBIOS, serial log, PS/2 keys, framebuffer screenshot
make test-uefi
```

`make run` uses a window when `DISPLAY` is set, and `-display none` otherwise. The serial console still works headless: the prompt is `doomkern>`. Copy `local.mk.example` to `local.mk` for a local QEMU override (`-enable-kvm`, memory, a gtk display). `local.mk` is gitignored.

The shell understands `help`, `status`, `clear`, `echo`, `reboot`, and `halt`. Input is PS/2 scancode set 1 and COM1 at 115200 8n1.

Phase 1 does not load a model. The ISO is a few megabytes of GRUB plus a kernel of a few tens of kilobytes.

## Model weights

Not in git. The base file the inference phase will pack is Qwen3-0.6B Q8_0, Apache-2.0:

```sh
scripts/fetch-model.sh
```

That writes `models/Qwen3-0.6B-Q8_0.gguf` (about 610 MiB). `models/` and `*.gguf` are gitignored. Copy `.env.example` to `.env` to point the script somewhere else. The running kernel does not read the file yet.

## Proxmox

A VM with no hard disk. The placeholders below are the public defaults (`9000`, `vmbr0`, `local`, `local-lvm`), not a specific machine. Copy `proxmox.local.conf.example` to `proxmox.local.conf` for local overrides. That file is gitignored. `scripts/print-proxmox.sh` prints the same commands with those overrides filled in. It does not SSH.

Build the ISO on a workstation (`make image`). Upload it to the node's ISO storage. For the default `local` storage the directory is `/var/lib/vz/template/iso/`. `<proxmox-host>` is a placeholder:

```sh
scp build/doomkern.iso root@<proxmox-host>:/var/lib/vz/template/iso/doomkern.iso
```

Create VM 9000 with no disk. `local-lvm` is only named here so a disk that appears by mistake has a pool to delete from. Phase 1 does not create a volume.

```sh
qm create 9000 \
  --name doomkern \
  --memory 512 \
  --cores 2 \
  --cpu host \
  --ostype other \
  --bios seabios \
  --machine pc \
  --vga std \
  --serial0 socket \
  --net0 virtio,bridge=vmbr0 \
  --scsihw virtio-scsi-pci \
  --ide2 local:iso/doomkern.iso,media=cdrom \
  --boot order=ide2

qm config 9000
# If a disk showed up anyway:
#   qm set 9000 --delete scsi0

qm start 9000
```

The noVNC console is the framebuffer. `qm terminal 9000` is the serial port. The kernel does not use the NIC.

The ISO is hybrid. The same image was booted under QEMU SeaBIOS and under OVMF. For an OVMF VM, `qm set 9000 --bios ovmf`. Phase 1 is happy with 512 MiB. Later, the 0.6B model wants about 2 GiB, and a larger Qwen3 wants 4–8 GiB. Still no root disk. How the weights get into RAM is in the design doc.

## Layout

| Path | What |
| --- | --- |
| `arch/x86_64/` | Multiboot entry, long mode, page tables, IDT, PS/2, UART |
| `kernel/` | Console and shell. No port I/O |
| `docs/DESIGN.md` | Architecture, ABI, sandbox, roadmap, Framework Laptop 13 |
| `docs/TRAINING.md` | Fine-tune plan for one 32 GB GPU |
| `training/` | `pyproject.toml` only |
| `scripts/boot_test.py` | The QEMU test `make test` runs |

## License

[MIT](LICENSE).

The 8×8 font in `kernel/font.c` is public domain (Daniel Hepper, based on the public-domain VGA glyphs by Marcel Sondaar / IBM). The console draws each row twice.
