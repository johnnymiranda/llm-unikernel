#ifndef LLM_UNIKERNEL_BRINGUP_H
#define LLM_UNIKERNEL_BRINGUP_H

#include <stdint.h>

/* What the boot probe found. Filled by arch, printed by the kernel. A missing
   table or device is a zero field, not a fault. */

#define BRINGUP_XHCI_MAX 4

enum {
    BRINGUP_MCFG_NONE = 0,
    BRINGUP_MCFG_OK = 1,
    BRINGUP_MCFG_BAD = 2,
    BRINGUP_MCFG_NOSEG = 3,
    BRINGUP_MCFG_UNMAPPED = 4,
    BRINGUP_MCFG_EMPTY = 5
};

struct bringup_xhci {
    uint8_t bus, dev, func;
    uint16_t vendor, device;
};

struct bringup {
    int acpi; /* 1 if an RSDP checked out */
    uint64_t rsdp;
    int rev;
    int xsdt; /* 1 if the root we walked was the XSDT */
    int xsdt_bad;
    char oem[7];

    int madt; /* 0 absent, 1 ok, 2 bad table */
    uint64_t lapic_addr;
    int cpus;
    int ioapics;
    uint64_t ioapic_addr;

    int mcfg; /* BRINGUP_MCFG_* */
    uint64_t ecam;
    int bus_start, bus_end;

    int i8042; /* 1 answered, 0 did not */
    uint8_t i8042_cfg;

    int pci; /* 1 if config space could be read */
    int xhci_seen;
    struct bringup_xhci xhci[BRINGUP_XHCI_MAX];
};

struct boot_info;
void hal_bringup(const struct boot_info *boot, struct bringup *out);

/* Framebuffer lines for the laptop. The first call probes; later calls
   reprint that result. Does not probe the 8042 again. */
void diag_print(void);

#endif
