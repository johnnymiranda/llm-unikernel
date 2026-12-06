# llm-unikernel

A diskless x86-64 kernel. Phase 1 boots in QEMU, enters long mode, draws a framebuffer console, and reads the keyboard.

The goal is a small model inside that kernel, writing x86-64 assembly. An in-kernel assembler assembles it, a ring-3 sandbox runs it, and a fault goes back to the model as a patch. Playable Doom is the last step, staged, and it is a Doom-like with original maps. [`docs/DESIGN.md`](docs/DESIGN.md) is the architecture and the roadmap. [`docs/TRAINING.md`](docs/TRAINING.md) is the fine-tune.

![llm-unikernel prompt on the framebuffer](docs/boot.png)

## Inspiration

This project is inspired by Alexey Fateev ([@superalesha](https://x.com/superalesha)). His Zero-App OS is a 115 KB hand-written NASM Multiboot kernel that maps a quantized model into RAM, streams generated x86-64 into a micro-assembler, and runs the result in a ring-3 sandbox, including a repair pass on page faults and illegal opcodes.

Original post: <https://x.com/superalesha/status/2127470584405565897>

llm-unikernel does not copy that kernel. The boot stub is NASM. The rest is freestanding C, because the thing being built is the sandbox and the repair loop, not a size contest.

## Build

Host packages: `gcc`, `nasm`, `make`, `grub-pc-bin`, `grub-efi-amd64-bin`, `grub-common`, `xorriso`, `mtools`, `qemu-system-x86`, `python3`. The UEFI tests also want `ovmf`, and `make efi-img` wants `gcc-mingw-w64-x86-64` and `sfdisk` (`fdisk`). The Proxmox-shaped tests want `qemu-img` (`qemu-utils`).

```sh
make image    # build/llm-unikernel.iso, hybrid BIOS and UEFI
make run      # QEMU, serial on the terminal
make test     # SeaBIOS, serial log, PS/2 keys, framebuffer screenshot
make test-uefi
make efi-img      # FAT32 disk image with the native EFI stub, no GRUB
make test-native  # boots it on OVMF
```

`make run` uses a window when `DISPLAY` is set, and `-display none` otherwise. The serial console still works headless: the prompt is `llm-unikernel>`. Copy `local.mk.example` to `local.mk` for a local QEMU override (`-enable-kvm`, memory, a gtk display). `local.mk` is gitignored.

The shell understands `help`, `status`, `mem`, `progs`, `run NAME`, `pong`, `ray`, `repair NAME`, `load`, `clear`, `echo`, `reboot`, and `halt`. `pong` is a hand-written guest in `guest/pong.s`, assembled by the kernel and run in ring 3: `w`/`s` move the left paddle, `q` quits, Esc stops any guest. `ray` links `guest/ray_column.s`, `guest/ray_door.s`, and `guest/ray_sprite.s`. The kernel owns the map and the sprite. `w`/`s` move, `a`/`d` turn, `e` opens the door ahead, `q` quits. The console is black, bone, and blood red. A running guest keeps its listing on the right. Input is PS/2 scancode set 1 and COM1 at 115200 8n1.

Phase 1 does not load a model. The ISO is a few megabytes of GRUB plus a kernel of a few tens of kilobytes.

## Talking to the model

```sh
scripts/fetch-model.sh   # models/Qwen3-0.6B-Q8_0.gguf, about 610 MiB
make iso-model           # packs it (needs python3-numpy) into build/llm-unikernel-model.iso
```

Boot that ISO with at least 2 GiB of RAM (4 GiB gives a 4096-token context) on a CPU with AVX2 and FMA. On Proxmox: machine `q35` (the module loads in about a second over AHCI, against a minute over i440fx IDE), CPU type `host`, the ISO on `ide2`. Then, at the prompt:

```
llm-unikernel> ask What is the capital of France?
The capital of France is Paris.
[prefill 24 tok, 71.87 tok/s, decode 7 tok, 23.35 tok/s, ctx 32/4096]
llm-unikernel> chat
you> ...
```

`model` shows the shape, context, and sampling; `temp 0` makes answers greedy and repeatable.

Qwen3-1.7B Q8_0 is the fallback when the 0.6B fine-tune does not clear the game bar. The official file is 1.83 GB. Pack it and boot an 8 GiB guest. The script checks the kernel's first greedy tokens against the host build of the same engine. The model line should report 28 layers, dim 2048, 16/8 heads, and tied embeddings. The guest needs AVX2 and FMA. The script uses KVM when it is available; a 1.7B decode under TCG will not finish in a useful time. CI does not download weights.

```sh
LLM_UNIKERNEL_MODEL_URL=https://huggingface.co/Qwen/Qwen3-1.7B-GGUF/resolve/main/Qwen3-1.7B-Q8_0.gguf \
LLM_UNIKERNEL_MODEL_PATH=models/Qwen3-1.7B-Q8_0.gguf \
  scripts/fetch-model.sh
make iso-model MODEL_GGUF=models/Qwen3-1.7B-Q8_0.gguf \
  MODEL_BIN=build/qwen3-1.7b.bin MODEL_ISO=build/llm-unikernel-1.7b.iso
python3 scripts/llm_test.py --bin build/qwen3-1.7b.bin \
  --iso build/llm-unikernel-1.7b.iso --mem 8G --steps 8 --ids 1,2,3 \
  --boot-timeout 600 --timeout 1800 \
  --expect "dim 2048," --expect "heads 16/8" --expect "tied embeddings"
```

`agent` gives the model tools, including ones it writes itself in assembly: ask it to define a tool and call it. `tools` lists them, and `toolcall JSON` runs a call by hand.

## Model weights

Not in git. The base file the inference phase will pack is Qwen3-0.6B Q8_0, Apache-2.0:

```sh
scripts/fetch-model.sh
```

That writes `models/Qwen3-0.6B-Q8_0.gguf` (about 610 MiB). `models/` and `*.gguf` are gitignored. Copy `.env.example` to `.env` to point the script somewhere else. `make iso-model` packs the file and the kernel reads it as the module named `model`. The 1.7B command above is the same path with a different URL.

## Proxmox

A VM with no hard disk. The placeholders below are the public defaults (`9000`, `vmbr0`, `local`, `local-lvm`), not a specific machine. Copy `proxmox.local.conf.example` to `proxmox.local.conf` for local overrides. That file is gitignored. `scripts/print-proxmox.sh` prints the same commands with those overrides filled in. It does not SSH.

Build the ISO on a workstation (`make image`). Upload it to the node's ISO storage. For the default `local` storage the directory is `/var/lib/vz/template/iso/`. `<proxmox-host>` is a placeholder:

```sh
scp build/llm-unikernel.iso root@<proxmox-host>:/var/lib/vz/template/iso/llm-unikernel.iso
```

Create VM 9000 with no disk. `local-lvm` is only named here so a disk that appears by mistake has a pool to delete from. Phase 1 does not create a volume.

```sh
qm create 9000 \
  --name llm-unikernel \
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
  --ide2 local:iso/llm-unikernel.iso,media=cdrom \
  --boot order=ide2

qm config 9000
# If a disk showed up anyway:
#   qm set 9000 --delete scsi0

qm start 9000
```

The noVNC console is the framebuffer. `qm terminal 9000` is the serial port. The kernel does not use the NIC.

The ISO is hybrid. Phase 1 is happy with 512 MiB. Later, the 0.6B model wants about 2 GiB, and a larger Qwen3 wants 4–8 GiB. Still no root disk. How the weights get into RAM is in the design doc.

### OVMF (UEFI)

Secure Boot must be off. The GRUB EFI binary and the kernel are unsigned, so with Secure Boot on OVMF refuses the CD and prints `Access Denied` and `No bootable option or device was found`. The Proxmox web UI turns it on by default: adding an EFI disk there ticks "Pre-Enroll keys". Create the EFI disk without enrolled keys instead:

```sh
qm set 9000 --bios ovmf --efidisk0 local-lvm:1,efitype=4m,pre-enrolled-keys=0
```

If the VM already has an EFI disk with enrolled keys, either delete and recreate it (`qm set 9000 --delete efidisk0`, then the line above), or press Esc at the Proxmox logo, then Device Manager, Secure Boot Configuration, clear "Attempt Secure Boot", F10, and reset.

### If it does not boot

- `Boot failed: not a bootable disk` or `No bootable device`: the CD is missing from the boot order. `qm set 9000 --boot order=ide2`.
- `Access Denied` under OVMF: Secure Boot, above.
- Still on an old image: refresh the ISO (below) and stop and start the VM. A reboot from inside the guest keeps the old medium.

### Refresh the ISO

```sh
make image
scp build/llm-unikernel.iso root@<proxmox-host>:/var/lib/vz/template/iso/llm-unikernel.iso
qm stop 9000
qm set 9000 --ide2 local:iso/llm-unikernel.iso,media=cdrom
qm start 9000
```

`make test` and `make test-uefi` boot the ISO three ways each: plain QEMU, and two Proxmox-shaped VMs (i440fx and q35, the `x86-64-v2-AES` CPU flags, CD-ROM on ide2, VGA std, a blank scsi0 ahead of the CD). They use KVM when `/dev/kvm` is writable and TCG otherwise. `BOOT_TEST_ACCEL=tcg make test` forces the emulator, which is what CI runs; TCG enforces the guest CPU model strictly, so it catches instructions a real CPU under KVM would quietly run. Each boot writes QEMU's exception trace to `build/trace-*.log`.

### KVM on the Proxmox node

`scripts/pve-kvm-test.sh` runs the same boot and module tests with KVM on real hardware, so load times sit next to the TCG numbers from CI. It copies the working tree (uncommitted changes included) into a container on the node that has `/dev/kvm`, runs `scripts/kvm-test.sh` there, and copies the logs and screenshots back to `build/pve-kvm/`. Set `PVE_HOST` and `PVE_TEST_CT` in `proxmox.local.conf`; the script header has the one-time container setup. `KVM_TEST_MODULES="64 640"` picks module sizes, and `KVM_TEST_MODULES=` skips them. `scripts/kvm-test.sh` runs on any Linux host with a writable `/dev/kvm`, and it fails instead of falling back to TCG.

## Layout

| Path | What |
| --- | --- |
| `arch/x86_64/` | Multiboot entry, long mode, page tables, IDT, PS/2, UART |
| `kernel/` | Console and shell. No port I/O |
| `docs/DESIGN.md` | Architecture, ABI, sandbox, roadmap, Framework Laptop 13 |
| `docs/TRAINING.md` | Fine-tune plan for one 32 GB GPU |
| `training/` | Fine-tune scripts. Weights stay in `training/out/` |
| `scripts/boot_test.py` | The QEMU test `make test` runs |
| `scripts/kvm-test.sh` | Boot and module tests with KVM required |
| `scripts/pve-kvm-test.sh` | Runs `kvm-test.sh` in a Proxmox container |

## License

[MIT](LICENSE).

The 8×8 font in `kernel/font.c` is public domain (Daniel Hepper, based on the public-domain VGA glyphs by Marcel Sondaar / IBM). The console draws each row twice.
