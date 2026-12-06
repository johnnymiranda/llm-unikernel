#include "bringup.h"
#include "bootinfo.h"
#include "console.h"

/* Cached so `diag` reprints the boot probe. Probing the 8042 again would
   disable the keyboard port under the shell. */

static struct bringup hw;
static int have;

static const char *firmware_name(const struct boot_info *b) {
    if (b->method == BOOT_UEFI) {
        return "uefi (native stub)";
    }
    if (b->firmware == FW_UEFI) {
        return "uefi (grub multiboot2)";
    }
    if (b->firmware == FW_BIOS) {
        return "bios (grub multiboot2)";
    }
    return "unknown";
}

static void paint(int bad) {
    console_set_color(bad ? COL_RED : COL_FG);
}

void diag_print(void) {
    const struct boot_info *b = g_boot;
    if (!b) {
        return;
    }
    if (!have) {
        hal_bringup(b, &hw);
        have = 1;
    }

    console_putc('\n');
    console_set_color(COL_AMBER);
    console_write("bring-up\n");
    console_set_color(COL_FG);
    kprintf("firmware   %s\n", firmware_name(b));
    if (b->fb.present) {
        kprintf("framebuffer %u x %u x %u  pitch %u  phys 0x%llx\n", b->fb.width, b->fb.height,
                (unsigned)b->fb.bpp, b->fb.pitch, (unsigned long long)b->fb.addr);
    } else {
        paint(1);
        console_write("framebuffer absent\n");
        paint(0);
    }

    if (!hw.acpi) {
        paint(1);
        console_write("acpi       not found\n");
        paint(0);
    } else {
        kprintf("acpi       rsdp 0x%llx rev %d oem %s  %s%s\n", (unsigned long long)hw.rsdp, hw.rev,
                hw.oem[0] ? hw.oem : "?", hw.xsdt ? "xsdt" : "rsdt",
                hw.xsdt_bad ? "  (xsdt bad)" : "");
    }

    if (hw.madt == 1) {
        kprintf("madt       lapic 0x%llx  cpus %d  ioapic %d", (unsigned long long)hw.lapic_addr,
                hw.cpus, hw.ioapics);
        if (hw.ioapics) {
            kprintf(" at 0x%llx", (unsigned long long)hw.ioapic_addr);
        }
        console_putc('\n');
    } else if (hw.madt == 2) {
        paint(1);
        console_write("madt       bad table\n");
        paint(0);
    } else {
        paint(1);
        console_write("madt       not found\n");
        paint(0);
    }

    if (hw.mcfg == BRINGUP_MCFG_OK || hw.mcfg == BRINGUP_MCFG_UNMAPPED ||
        hw.mcfg == BRINGUP_MCFG_EMPTY) {
        kprintf("mcfg       ecam 0x%llx  buses %d-%d", (unsigned long long)hw.ecam, hw.bus_start,
                hw.bus_end);
        if (hw.mcfg == BRINGUP_MCFG_UNMAPPED) {
            console_write("  unmapped");
        } else if (hw.mcfg == BRINGUP_MCFG_EMPTY) {
            console_write("  empty, port io");
        }
        console_putc('\n');
    } else if (hw.mcfg == BRINGUP_MCFG_BAD) {
        paint(1);
        console_write("mcfg       bad table\n");
        paint(0);
    } else if (hw.mcfg == BRINGUP_MCFG_NOSEG) {
        paint(1);
        console_write("mcfg       no segment 0\n");
        paint(0);
    } else {
        console_write("mcfg       not found\n");
    }

    if (hw.i8042) {
        console_set_color(COL_GOOD);
        kprintf("8042       present  config 0x%02x\n", (unsigned)hw.i8042_cfg);
        console_set_color(COL_FG);
    } else {
        paint(1);
        console_write("8042       no response\n");
        paint(0);
    }

    if (!hw.pci) {
        paint(1);
        console_write("xhci       pci config unavailable\n");
        paint(0);
    } else if (hw.xhci_seen == 0) {
        console_write("xhci       none\n");
    } else {
        int n = hw.xhci_seen;
        int shown = n < BRINGUP_XHCI_MAX ? n : BRINGUP_XHCI_MAX;
        kprintf("xhci       %d%s\n", n, n > BRINGUP_XHCI_MAX ? "  more not shown" : "");
        for (int i = 0; i < shown; i++) {
            const struct bringup_xhci *x = &hw.xhci[i];
            kprintf("xhci %u     %02x:%02x.%x  %04x:%04x\n", (unsigned)i, (unsigned)x->bus,
                    (unsigned)x->dev, (unsigned)x->func, (unsigned)x->vendor, (unsigned)x->device);
        }
    }
}
