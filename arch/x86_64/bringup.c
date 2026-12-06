#include "bringup.h"

#include "bootinfo.h"
#include "string.h"
#include "x86.h"

/* ACPI and PCI are memory and port reads with a bound on every length.
   A bad pointer, a failed checksum, or an empty bus becomes a flag the
   console prints. Nothing here halts. */

static int sum_ok(const uint8_t *p, uint32_t n) {
    uint8_t s = 0;
    for (uint32_t i = 0; i < n; i++) {
        s = (uint8_t)(s + p[i]);
    }
    return s == 0;
}

/* Identity map covers the low 4 GiB. Above that, ask for 2 MiB pages.
   A failure returns null; the caller skips the table. */
static const uint8_t *map_range(uint64_t phys, uint32_t len) {
    if (len == 0 || phys == 0 || phys > ~0ull - len) {
        return 0;
    }
    if (phys + len > 0x1000000000ull) {
        return 0;
    }
    if (phys + len > 0x100000000ull) {
        if (arch_map_physical(phys, len) != 0) {
            return 0;
        }
    }
    return (const uint8_t *)(uintptr_t)phys;
}

static const uint8_t *load_table(uint64_t phys, const char sig[4], uint32_t *out_len) {
    const uint8_t *hdr = map_range(phys, 36);
    uint32_t length;
    const uint8_t *full;
    if (!hdr || memcmp(hdr, sig, 4) != 0) {
        return 0;
    }
    memcpy(&length, hdr + 4, 4);
    if (length < 36 || length > 1024u * 1024u) {
        return 0;
    }
    full = map_range(phys, length);
    if (!full || !sum_ok(full, length)) {
        return 0;
    }
    *out_len = length;
    return full;
}

static void copy_oem(char *dst, const uint8_t *src) {
    int n = 0;
    for (int i = 0; i < 6; i++) {
        unsigned char c = src[i];
        if (c >= 32 && c < 127) {
            dst[n++] = (char)c;
        }
    }
    while (n > 0 && dst[n - 1] == ' ') {
        n--;
    }
    dst[n] = 0;
    if (n == 0) {
        dst[0] = '?';
        dst[1] = 0;
    }
}

static const uint8_t *find_rsdp_range(uint64_t start, uint64_t len) {
    if (len < 20 || start > ~0ull - len || start + len > 0x100000ull) {
        return 0;
    }
    for (uint64_t a = start; a + 20 <= start + len; a += 16) {
        const uint8_t *p = (const uint8_t *)(uintptr_t)a;
        if (memcmp(p, "RSD PTR ", 8) == 0 && sum_ok(p, 20)) {
            return p;
        }
    }
    return 0;
}

/* EBDA, then the BIOS ROM window. Both are inside the identity map. */
static const uint8_t *scan_rsdp(void) {
    uint16_t seg = 0;
    memcpy(&seg, (const void *)(uintptr_t)0x40E, 2);
    uint32_t ebda = (uint32_t)seg << 4;
    if (ebda >= 0x80000u && ebda < 0xA0000u) {
        const uint8_t *p = find_rsdp_range(ebda, 1024);
        if (p) {
            return p;
        }
    }
    return find_rsdp_range(0xE0000ull, 0x20000ull);
}

static void parse_madt(const uint8_t *table, uint32_t length, struct bringup *o) {
    uint32_t lapic = 0;
    int entries = 0;
    int enabled = 0;
    const uint8_t *p;
    const uint8_t *end;
    if (length < 44) {
        o->madt = 2;
        return;
    }
    memcpy(&lapic, table + 36, 4);
    o->lapic_addr = lapic;
    o->cpus = 0;
    o->ioapics = 0;
    p = table + 44;
    end = table + length;
    while (p + 2 <= end) {
        uint8_t type = p[0];
        uint8_t len = p[1];
        if (len < 2 || p + len > end) {
            break;
        }
        if (type == 0 && len >= 8) {
            uint32_t flags;
            memcpy(&flags, p + 4, 4);
            entries++;
            if (flags & 3u) {
                enabled++;
            }
        } else if (type == 1 && len >= 12) {
            uint32_t addr;
            memcpy(&addr, p + 4, 4);
            if (o->ioapics == 0) {
                o->ioapic_addr = addr;
            }
            o->ioapics++;
        } else if (type == 5 && len >= 12) {
            uint64_t addr;
            memcpy(&addr, p + 4, 8);
            o->lapic_addr = addr;
        } else if (type == 9 && len >= 16) {
            uint32_t flags;
            memcpy(&flags, p + 8, 4);
            entries++;
            if (flags & 3u) {
                enabled++;
            }
        }
        p += len;
    }
    o->cpus = enabled ? enabled : entries;
    o->madt = 1;
}

static void parse_mcfg(const uint8_t *table, uint32_t length, struct bringup *o) {
    int saw = 0;
    if (length < 44) {
        o->mcfg = BRINGUP_MCFG_BAD;
        return;
    }
    for (uint32_t off = 44; off + 16 <= length && saw < 8; off += 16) {
        uint64_t base;
        uint16_t seg;
        uint8_t start, endb;
        const uint8_t *e = table + off;
        memcpy(&base, e, 8);
        memcpy(&seg, e + 8, 2);
        start = e[10];
        endb = e[11];
        saw++;
        if (seg != 0 || base == 0 || endb < start) {
            continue;
        }
        o->mcfg = BRINGUP_MCFG_OK;
        o->ecam = base;
        o->bus_start = start;
        o->bus_end = endb;
        return;
    }
    o->mcfg = saw ? BRINGUP_MCFG_NOSEG : BRINGUP_MCFG_BAD;
}

static void walk_root(const uint8_t *table, uint32_t length, int xsdt, struct bringup *o) {
    uint32_t stride = xsdt ? 8u : 4u;
    uint32_t n;
    if (length < 36) {
        return;
    }
    n = (length - 36) / stride;
    if (n > 512) {
        n = 512;
    }
    for (uint32_t i = 0; i < n; i++) {
        uint64_t addr = 0;
        const uint8_t *hdr;
        uint32_t tlen = 0;
        const uint8_t *full;
        memcpy(&addr, table + 36 + (uint64_t)i * stride, stride);
        if (addr == 0) {
            continue;
        }
        hdr = map_range(addr, 36);
        if (!hdr) {
            continue;
        }
        if (memcmp(hdr, "APIC", 4) == 0 && !o->madt) {
            full = load_table(addr, "APIC", &tlen);
            if (!full) {
                o->madt = 2;
            } else {
                parse_madt(full, tlen, o);
            }
        } else if (memcmp(hdr, "MCFG", 4) == 0 && !o->mcfg) {
            full = load_table(addr, "MCFG", &tlen);
            if (!full) {
                o->mcfg = BRINGUP_MCFG_BAD;
            } else {
                parse_mcfg(full, tlen, o);
            }
        }
    }
}

/* span is the bytes we are allowed to read. 0 means the firmware table,
   whose own length field (capped) is the limit. A v1 checksum is enough to
   keep the RSDT; a failed extended checksum drops the XSDT only. */
static void take_rsdp(const uint8_t *p, uint32_t span, struct bringup *o) {
    uint32_t rsdt = 0;
    uint64_t xsdt = 0;
    int have_xsdt = 0;
    uint32_t readable = span == 0 ? 36 : span;
    if (readable < 20) {
        return;
    }
    o->rsdp = (uint64_t)(uintptr_t)p;
    o->rev = p[15];
    copy_oem(o->oem, p + 9);
    memcpy(&rsdt, p + 16, 4);
    if (p[15] >= 2 && readable >= 36) {
        uint32_t length = 0;
        memcpy(&length, p + 20, 4);
        if (length >= 36 && length <= 4096 && (span == 0 || length <= span)) {
            const uint8_t *ext = p;
            if (span == 0) {
                ext = map_range(o->rsdp, length);
            }
            if (ext && sum_ok(ext, length)) {
                memcpy(&xsdt, ext + 24, 8);
                have_xsdt = xsdt != 0;
            } else if (length >= 36) {
                o->xsdt_bad = 1;
            }
        }
    }
    if (have_xsdt) {
        uint32_t len = 0;
        const uint8_t *root = load_table(xsdt, "XSDT", &len);
        if (root) {
            o->xsdt = 1;
            o->acpi = 1;
            walk_root(root, len, 1, o);
            return;
        }
        o->xsdt_bad = 1;
    }
    if (rsdt) {
        uint32_t len = 0;
        const uint8_t *root = load_table(rsdt, "RSDT", &len);
        if (root) {
            o->acpi = 1;
            walk_root(root, len, 0, o);
        }
    }
}

static void find_acpi(const struct boot_info *boot, struct bringup *o) {
    if (boot->acpi_rsdp) {
        uint32_t span = boot->acpi_rsdp_span;
        uint32_t need = 36;
        const uint8_t *p;
        if (span >= 20 && span < 4096) {
            need = span < 36 ? 36 : span;
        }
        p = map_range(boot->acpi_rsdp, need);
        if (p && memcmp(p, "RSD PTR ", 8) == 0 && sum_ok(p, 20)) {
            take_rsdp(p, span, o);
            if (o->acpi) {
                return;
            }
        }
    }
    {
        const uint8_t *p = scan_rsdp();
        if (p) {
            take_rsdp(p, 0, o);
        }
    }
}

/* ---- PCI: xHCI is class 0x0C / subclass 0x03 / programming interface 0x30 ---- */

static int use_ecam;
static uint64_t ecam_base;
static int ecam_start;
static int ecam_end;

static int mech1_works(void) {
    outl(0xCF8, 0x80000000u);
    return (inl(0xCF8) & 0x80000000u) != 0;
}

static uint32_t cfg_read(uint8_t bus, uint8_t dev, uint8_t func, uint8_t off) {
    if (use_ecam) {
        uint64_t addr;
        if ((int)bus < ecam_start || (int)bus > ecam_end) {
            return 0xffffffffu;
        }
        addr = ecam_base + ((uint64_t)(bus - (uint8_t)ecam_start) << 20) +
               ((uint64_t)dev << 15) + ((uint64_t)func << 12) + (off & 0xfc);
        return *(volatile uint32_t *)(uintptr_t)addr;
    }
    outl(0xCF8, 0x80000000u | ((uint32_t)bus << 16) | ((uint32_t)dev << 11) |
                    ((uint32_t)func << 8) | (off & 0xfc));
    return inl(0xCFC);
}

static int bus_has_any(uint8_t bus) {
    for (uint8_t dev = 0; dev < 32; dev++) {
        if ((cfg_read(bus, dev, 0, 0) & 0xffffu) != 0xffffu) {
            return 1;
        }
    }
    return 0;
}

static void note_xhci(struct bringup *o, uint8_t bus, uint8_t dev, uint8_t func, uint32_t id) {
    o->xhci_seen++;
    if (o->xhci_seen > BRINGUP_XHCI_MAX) {
        return;
    }
    struct bringup_xhci *x = &o->xhci[o->xhci_seen - 1];
    x->bus = bus;
    x->dev = dev;
    x->func = func;
    x->vendor = (uint16_t)id;
    x->device = (uint16_t)(id >> 16);
}

static uint32_t visited_bus[8];

static void scan_bus(uint8_t bus, int depth, struct bringup *o) {
    if (depth > 8) {
        return;
    }
    if (visited_bus[bus >> 5] & (1u << (bus & 31))) {
        return;
    }
    visited_bus[bus >> 5] |= 1u << (bus & 31);
    for (uint8_t dev = 0; dev < 32; dev++) {
        uint32_t id0 = cfg_read(bus, dev, 0, 0);
        uint8_t nfunc;
        if ((id0 & 0xffffu) == 0xffffu) {
            continue;
        }
        nfunc = (cfg_read(bus, dev, 0, 0x0c) & 0x00800000u) ? 8 : 1;
        for (uint8_t func = 0; func < nfunc; func++) {
            uint32_t id = cfg_read(bus, dev, func, 0);
            uint32_t classrev;
            uint8_t header;
            if ((id & 0xffffu) == 0xffffu) {
                continue;
            }
            classrev = cfg_read(bus, dev, func, 0x08);
            if ((classrev >> 8) == 0x0c0330u) {
                note_xhci(o, bus, dev, func, id);
            }
            header = (uint8_t)(cfg_read(bus, dev, func, 0x0c) >> 16);
            if ((header & 0x7f) == 0x01) {
                uint32_t buses = cfg_read(bus, dev, func, 0x18);
                uint8_t secondary = (uint8_t)(buses >> 8);
                if (secondary != 0 && secondary != bus) {
                    scan_bus(secondary, depth + 1, o);
                }
            }
        }
    }
}

static int map_ecam(struct bringup *o) {
    uint64_t buses;
    uint64_t bytes;
    if (o->bus_end < o->bus_start || o->ecam == 0) {
        return 0;
    }
    buses = (uint64_t)(o->bus_end - o->bus_start) + 1;
    if (buses > 256 || o->ecam > ~0ull - (buses << 20)) {
        return 0;
    }
    bytes = buses << 20;
    if (o->ecam + bytes > 0x1000000000ull) {
        return 0;
    }
    /* Below 4 GiB the identity map already covers it. Above, map the window. */
    if (o->ecam + bytes > 0x100000000ull && arch_map_physical(o->ecam, bytes) != 0) {
        return 0;
    }
    return 1;
}

static void find_pci(struct bringup *o) {
    int ecam_ready = 0;
    use_ecam = 0;
    ecam_base = 0;
    ecam_start = 0;
    ecam_end = 0;
    for (int i = 0; i < 8; i++) {
        visited_bus[i] = 0;
    }
    if (o->mcfg == BRINGUP_MCFG_OK) {
        if (!map_ecam(o)) {
            o->mcfg = BRINGUP_MCFG_UNMAPPED;
        } else {
            use_ecam = 1;
            ecam_base = o->ecam;
            ecam_start = o->bus_start;
            ecam_end = o->bus_end;
            if (bus_has_any((uint8_t)o->bus_start)) {
                ecam_ready = 1;
            } else {
                use_ecam = 0;
                o->mcfg = BRINGUP_MCFG_EMPTY;
            }
        }
    }
    if (!ecam_ready) {
        if (!mech1_works() || !bus_has_any(0)) {
            o->pci = 0;
            return;
        }
        use_ecam = 0;
    }
    o->pci = 1;
    scan_bus(ecam_ready ? (uint8_t)o->bus_start : 0, 0, o);
}

void hal_bringup(const struct boot_info *boot, struct bringup *o) {
    memset(o, 0, sizeof *o);
    if (boot) {
        find_acpi(boot, o);
    }
    find_pci(o);
    o->i8042 = ps2_present();
    if (o->i8042) {
        o->i8042_cfg = ps2_config();
    }
}
