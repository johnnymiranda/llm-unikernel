/* The firmware reads a boot module a few dozen KiB at a time. A disk whose
   first 512 bytes are the load header below is read here instead, 4 MiB per
   command, straight into the RAM the engine uses. Nothing copies it after
   that. A module named "model" that is already loaded wins, so the small
   test image is unchanged.

   Header, little-endian, at LBA 0:
     u64 magic  "LLMLOAD1"
     u64 bytes  payload length
     u64 lba    first payload sector
   tools/pack_disk.py writes it. */

#include "hal.h"

#include "bootinfo.h"
#include "console.h"
#include "mem.h"
#include "string.h"
#include "x86.h"

#define LOAD_MAGIC 0x31444c4d4c4c4d4cull /* "LLMLOAD1" */
#define SECTOR 512ull
#define CHUNK (4ull << 20) /* one PRD entry: AHCI's 22-bit byte count */

static uint32_t pci_read(uint8_t bus, uint8_t dev, uint8_t fn, uint8_t off) {
    outl(0xCF8, 0x80000000u | ((uint32_t)bus << 16) | ((uint32_t)dev << 11) | ((uint32_t)fn << 8) |
                    (off & 0xfcu));
    return inl(0xCFC);
}

static void pci_write(uint8_t bus, uint8_t dev, uint8_t fn, uint8_t off, uint32_t val) {
    outl(0xCF8, 0x80000000u | ((uint32_t)bus << 16) | ((uint32_t)dev << 11) | ((uint32_t)fn << 8) |
                    (off & 0xfcu));
    outl(0xCFC, val);
}

struct ahci_mem {
    uint8_t cl[1024];
    uint8_t fis[256];
    uint8_t ct[256];
    uint8_t sector[SECTOR];
};
static struct ahci_mem io __attribute__((aligned(1024)));

static void flush_range(void *p, uint64_t n) {
    uintptr_t a = (uintptr_t)p & ~63ull;
    uintptr_t end = (uintptr_t)p + n;
    for (; a < end; a += 64) {
        __asm__ volatile("clflush (%0)" ::"r"(a) : "memory");
    }
    __asm__ volatile("mfence" ::: "memory");
}

static int wait_clear(volatile uint32_t *reg, uint32_t mask) {
    for (uint32_t i = 0; i < 100000000u; i++) {
        if ((*reg & mask) == 0) {
            return 0;
        }
        __asm__ volatile("pause");
    }
    return -1;
}

/* One ATA read into a physical buffer. W bit clear: the device writes RAM. */
static int ata_read(volatile uint8_t *port, uint64_t lba, uint32_t sectors, void *dst) {
    volatile uint32_t *ci = (volatile uint32_t *)(port + 0x38);
    volatile uint32_t *is = (volatile uint32_t *)(port + 0x10);
    volatile uint32_t *serr = (volatile uint32_t *)(port + 0x30);
    volatile uint32_t *tfd = (volatile uint32_t *)(port + 0x20);

    memset(io.cl, 0, sizeof io.cl);
    memset(io.ct, 0, sizeof io.ct);
    uint32_t *hdr = (uint32_t *)io.cl;
    hdr[0] = 5u | (1u << 16); /* CFL, one PRD, read */
    hdr[2] = (uint32_t)(uintptr_t)io.ct;
    uint8_t *fis = io.ct;
    fis[0] = 0x27;
    fis[1] = 0x80;
    fis[2] = 0x25; /* READ DMA EXT */
    fis[4] = (uint8_t)lba;
    fis[5] = (uint8_t)(lba >> 8);
    fis[6] = (uint8_t)(lba >> 16);
    fis[7] = 0x40;
    fis[8] = (uint8_t)(lba >> 24);
    fis[9] = (uint8_t)(lba >> 32);
    fis[10] = (uint8_t)(lba >> 40);
    fis[12] = (uint8_t)sectors;
    fis[13] = (uint8_t)(sectors >> 8);
    uint32_t *prd = (uint32_t *)(io.ct + 0x80);
    uint64_t phys = (uint64_t)(uintptr_t)dst;
    uint32_t bytes = sectors * (uint32_t)SECTOR;
    prd[0] = (uint32_t)phys;
    prd[1] = (uint32_t)(phys >> 32);
    prd[3] = (bytes - 1) & 0x3fffffu;

    flush_range(&io, sizeof io);
    *serr = 0xffffffffu;
    *is = 0xffffffffu;
    *ci = 1;
    if (wait_clear(ci, 1) != 0 || (*tfd & 0x81u) != 0) {
        return -1;
    }
    __asm__ volatile("" ::: "memory");
    return 0;
}

static int port_idle(volatile uint8_t *port) {
    volatile uint32_t *cmd = (volatile uint32_t *)(port + 0x18);
    uint32_t c = *cmd & ~1u;
    *cmd = c;
    if (wait_clear(cmd, 1u << 15) != 0) {
        return -1;
    }
    c = *cmd & ~(1u << 4);
    *cmd = c;
    if (wait_clear(cmd, 1u << 14) != 0) {
        return -1;
    }
    volatile uint32_t *clb = (volatile uint32_t *)port;
    volatile uint32_t *fb = (volatile uint32_t *)(port + 0x08);
    clb[0] = (uint32_t)(uintptr_t)io.cl;
    clb[1] = 0;
    fb[0] = (uint32_t)(uintptr_t)io.fis;
    fb[1] = 0;
    *cmd = c | (1u << 4);
    *cmd = *cmd | 1u;
    return 0;
}

static int load_port(volatile uint8_t *abar, int port, struct boot_info *info) {
    volatile uint8_t *p = abar + 0x100 + port * 0x80;
    uint32_t ssts = *(volatile uint32_t *)(p + 0x28);
    if ((ssts & 0xfu) != 3) {
        return 0;
    }
    uint32_t sig = *(volatile uint32_t *)(p + 0x24);
    if (sig != 0x00000101u) {
        return 0; /* not an ATA disk; the CD stays with the firmware */
    }
    if (port_idle(p) != 0 || ata_read(p, 0, 1, io.sector) != 0) {
        return 0;
    }
    uint64_t magic, bytes, lba;
    memcpy(&magic, io.sector, 8);
    memcpy(&bytes, io.sector + 8, 8);
    memcpy(&lba, io.sector + 16, 8);
    if (magic != LOAD_MAGIC || bytes == 0 || bytes > (2ull << 30) || lba == 0) {
        return 0;
    }
    /* The last command may round up to a sector. Keep that byte inside the allocation. */
    uint64_t span = (bytes + SECTOR - 1) & ~(SECTOR - 1);
    uint64_t pages = (span + PAGE_SIZE - 1) / PAGE_SIZE;
    /* 2 MiB so the image starts on an identity-map page. */
    if (mem_largest_free() < pages * PAGE_SIZE + 0x200000ull) {
        console_write("modeldisk  not enough contiguous RAM\n");
        return -1;
    }
    uint8_t *dst = page_alloc_aligned(pages, 0x200000);
    if (!dst) {
        console_write("modeldisk  not enough contiguous RAM\n");
        return -1;
    }
    /* Pages freed by the memory selftest can still be dirty in the cache.
       One write-back before the device fills them, or a dirty line lands
       on top of the weights. */
    __asm__ volatile("wbinvd" ::: "memory");
    uint64_t done = 0;
    while (done < bytes) {
        uint64_t n = bytes - done;
        if (n > CHUNK) {
            n = CHUNK;
        }
        uint32_t sectors = (uint32_t)((n + SECTOR - 1) / SECTOR);
        if (ata_read(p, lba + done / SECTOR, sectors, dst + done) != 0) {
            page_free(dst, pages);
            console_write("modeldisk  read failed\n");
            return -1;
        }
        done += (uint64_t)sectors * SECTOR;
    }
    /* A device store does not allocate a cache line. One ordinary store per
       line puts the weights on the same write-back path a firmware copy uses. */
    volatile uint64_t *touch = (volatile uint64_t *)dst;
    for (uint64_t i = 0; i < bytes / 8; i += 8) {
        touch[i] = touch[i];
    }
    if (info->module_count >= BOOT_MAX_MODULES) {
        page_free(dst, pages);
        return -1;
    }
    struct boot_module *m = &info->modules[info->module_count++];
    m->start = (uint64_t)(uintptr_t)dst;
    m->end = m->start + bytes;
    memcpy(m->name, "model", 6);
    /* Stop the command engine. Left running, it keeps a claim on the bus
       for the rest of the boot. */
    volatile uint32_t *cmd = (volatile uint32_t *)(p + 0x18);
    *cmd &= ~1u;
    wait_clear(cmd, 1u << 15);
    *cmd &= ~(1u << 4);
    kprintf("modeldisk  %llu KiB\n", (unsigned long long)((bytes + 1023) >> 10));
    return 1;
}

int hal_load_model(struct boot_info *info) {
    for (int i = 0; i < info->module_count; i++) {
        if (strcmp(info->modules[i].name, "model") == 0) {
            return 0;
        }
    }
    uint64_t abar = 0;
    for (uint8_t dev = 0; dev < 32 && !abar; dev++) {
        for (uint8_t fn = 0; fn < 8 && !abar; fn++) {
            uint32_t id = pci_read(0, dev, fn, 0);
            if (id == 0xffffffffu) {
                continue;
            }
            uint32_t class = pci_read(0, dev, fn, 0x08);
            if ((class >> 8) != 0x010601u) {
                continue;
            }
            uint32_t bar = pci_read(0, dev, fn, 0x24);
            if (bar & 1u) {
                continue;
            }
            abar = bar & ~0xfull;
            if ((bar & 0x6u) == 0x4u) {
                abar |= (uint64_t)pci_read(0, dev, fn, 0x28) << 32;
            }
            uint32_t cmd = pci_read(0, dev, fn, 0x04);
            pci_write(0, dev, fn, 0x04, cmd | 0x6u | (1u << 10)); /* mem, master, no INTx */
        }
    }
    if (!abar || arch_map_uncached(abar, 0x2000) != 0) {
        return 0;
    }
    volatile uint32_t *r = (volatile uint32_t *)(uintptr_t)abar;
    r[1] |= 0x80000000u; /* GHC.AE */
    uint32_t pi = r[3];
    int rc = 0;
    for (int port = 0; port < 32 && rc == 0; port++) {
        if (pi & (1u << port)) {
            rc = load_port((volatile uint8_t *)r, port, info);
        }
    }
    return rc < 0 ? -1 : rc;
}
