/* Native UEFI entry. A PE32+ application (BOOTX64.EFI) that loads the same
   llm-unikernel.elf GRUB loads, fills struct boot_info from GOP and the EFI
   memory map, exits boot services, and jumps to the kernel's 64-bit entry.
   No GRUB, no Multiboot.

   Built with mingw-w64: Microsoft x64 calls to the firmware. The jump into
   the kernel is the one System V call. The stub reads files from the volume
   it was loaded from:

     \boot\llm-unikernel.elf   required
     \boot\test.mod            optional, module "llm-unikernel-test"
     \boot\model.bin           optional, module "model"

   Everything the kernel keeps is below 4 GiB, inside its identity map. */

#include "efi.h"

#include "bootinfo.h"

#define KERNEL_ENTRY_MAGIC 0x003436554b4d4c4cull /* "LLMUK64\0" */
#define FOUR_GIB 0x100000000ull
#define PAGE 4096ull

static EFI_SYSTEM_TABLE *ST;
static EFI_BOOT_SERVICES *BS;

static const EFI_GUID loaded_image_guid = {
    0x5B1B31A1, 0x9562, 0x11d2, {0x8E, 0x3F, 0x00, 0xA0, 0xC9, 0x69, 0x72, 0x3B}};
static const EFI_GUID simple_fs_guid = {
    0x964E5B22, 0x6459, 0x11d2, {0x8E, 0x39, 0x00, 0xA0, 0xC9, 0x69, 0x72, 0x3B}};
static const EFI_GUID gop_guid = {
    0x9042A9DE, 0x23DC, 0x4A38, {0x96, 0xFB, 0x7A, 0xDE, 0xD0, 0x80, 0x51, 0x6A}};
/* ACPI 2.0 RSDP, then ACPI 1.0. The configuration table pointer is physical
   until SetVirtualAddressMap, which this stub never calls. */
static const EFI_GUID acpi20_guid = {
    0x8868e871, 0xe4f1, 0x11d3, {0xbc, 0x22, 0x00, 0x80, 0xc7, 0x3c, 0x88, 0x81}};
static const EFI_GUID acpi10_guid = {
    0xeb9d2d30, 0x2d88, 0x11d3, {0x9a, 0x16, 0x00, 0x90, 0x27, 0x3f, 0xc1, 0x4d}};

/* gcc may emit calls to these even with -fno-builtin. */
void *memset(void *dst, int c, unsigned long long n) {
    uint8_t *d = dst;
    while (n--) {
        *d++ = (uint8_t)c;
    }
    return dst;
}

void *memcpy(void *dst, const void *src, unsigned long long n) {
    uint8_t *d = dst;
    const uint8_t *s = src;
    while (n--) {
        *d++ = *s++;
    }
    return dst;
}

static void print(const char *s) {
    CHAR16 buf[160];
    int i = 0;
    while (*s && i < 158) {
        if (*s == '\n') {
            buf[i++] = '\r';
        }
        buf[i++] = (CHAR16)*s++;
    }
    buf[i] = 0;
    ST->ConOut->OutputString(ST->ConOut, buf);
}

static void print_hex(uint64_t v) {
    char buf[19] = "0x";
    for (int i = 0; i < 16; i++) {
        buf[2 + i] = "0123456789abcdef"[(v >> ((15 - i) * 4)) & 0xF];
    }
    buf[18] = 0;
    print(buf);
}

static EFI_STATUS fail(const char *what, EFI_STATUS st) {
    print("llm-unikernel efi: ");
    print(what);
    print(" status ");
    print_hex(st);
    print("\n");
    return st;
}

static int guid_eq(const EFI_GUID *a, const EFI_GUID *b) {
    const uint8_t *x = (const uint8_t *)a;
    const uint8_t *y = (const uint8_t *)b;
    for (int i = 0; i < 16; i++) {
        if (x[i] != y[i]) {
            return 0;
        }
    }
    return 1;
}

/* Physical address of the RSDP, or 0. Read before ExitBootServices. */
static uint64_t find_rsdp(void) {
    uint64_t v1 = 0;
    UINTN n = ST->NumberOfTableEntries;
    if (!ST->ConfigurationTable || n > 512) {
        return 0;
    }
    for (UINTN i = 0; i < n; i++) {
        void *table = ST->ConfigurationTable[i].VendorTable;
        if (!table) {
            continue;
        }
        if (guid_eq(&ST->ConfigurationTable[i].VendorGuid, &acpi20_guid)) {
            return (uint64_t)(uintptr_t)table;
        }
        if (guid_eq(&ST->ConfigurationTable[i].VendorGuid, &acpi10_guid)) {
            v1 = (uint64_t)(uintptr_t)table;
        }
    }
    return v1;
}

static void copy_name(char *dst, const char *src, int cap) {
    int i = 0;
    while (src[i] && i + 1 < cap) {
        dst[i] = src[i];
        i++;
    }
    dst[i] = 0;
}

/* Read a whole file into pages below 4 GiB. Returns 0 and leaves *out 0 if
   the file does not exist. */
static EFI_STATUS read_file(EFI_FILE_PROTOCOL *root, const CHAR16 *path, uint64_t *out,
                            uint64_t *size) {
    EFI_FILE_PROTOCOL *f;
    *out = 0;
    *size = 0;
    if (root->Open(root, &f, path, EFI_FILE_MODE_READ, 0) != EFI_SUCCESS) {
        return EFI_SUCCESS;
    }
    uint64_t len = 0;
    EFI_STATUS st = f->SetPosition(f, ~0ull);
    if (st == EFI_SUCCESS) {
        st = f->GetPosition(f, &len);
    }
    if (st == EFI_SUCCESS) {
        st = f->SetPosition(f, 0);
    }
    if (st != EFI_SUCCESS || len == 0) {
        f->Close(f);
        return st != EFI_SUCCESS ? st : EFI_INVALID_PARAMETER;
    }
    uint64_t addr = FOUR_GIB - 1;
    st = BS->AllocatePages(AllocateMaxAddress, EfiLoaderData, (len + PAGE - 1) / PAGE, &addr);
    if (st != EFI_SUCCESS) {
        f->Close(f);
        return st;
    }
    /* Read in chunks; some firmware caps a single read. */
    uint64_t done = 0;
    while (done < len) {
        UINTN chunk = len - done > (64ull << 20) ? (64ull << 20) : (UINTN)(len - done);
        st = f->Read(f, &chunk, (void *)(uintptr_t)(addr + done));
        if (st != EFI_SUCCESS || chunk == 0) {
            f->Close(f);
            return st != EFI_SUCCESS ? st : EFI_INVALID_PARAMETER;
        }
        done += chunk;
    }
    f->Close(f);
    *out = addr;
    *size = len;
    return EFI_SUCCESS;
}

typedef struct {
    uint8_t ident[16];
    uint16_t type, machine;
    uint32_t version;
    uint64_t entry, phoff, shoff;
    uint32_t flags;
    uint16_t ehsize, phentsize, phnum, shentsize, shnum, shstrndx;
} Elf64_Ehdr;

typedef struct {
    uint32_t type, flags;
    uint64_t offset, vaddr, paddr, filesz, memsz, align;
} Elf64_Phdr;

/* Copy PT_LOAD segments to their physical addresses, which the stub first
   claims from the firmware. Returns the 64-bit entry from the marker the
   kernel keeps in its .multiboot section, or 0. */
static uint64_t load_kernel(const uint8_t *elf, uint64_t elf_size, struct boot_info *info) {
    const Elf64_Ehdr *eh = (const Elf64_Ehdr *)elf;
    if (elf_size < sizeof *eh || eh->ident[0] != 0x7f || eh->ident[1] != 'E' ||
        eh->ident[4] != 2 || eh->machine != 62) {
        print("llm-unikernel efi: kernel is not an x86-64 ELF\n");
        return 0;
    }
    uint64_t lo = ~0ull, hi = 0;
    for (int i = 0; i < eh->phnum; i++) {
        const Elf64_Phdr *ph = (const Elf64_Phdr *)(elf + eh->phoff + (uint64_t)i * eh->phentsize);
        if (ph->type != 1) {
            continue;
        }
        if (ph->paddr < lo) {
            lo = ph->paddr;
        }
        if (ph->paddr + ph->memsz > hi) {
            hi = ph->paddr + ph->memsz;
        }
    }
    if (lo == ~0ull || hi > 16ull << 20) {
        print("llm-unikernel efi: unexpected kernel segments\n");
        return 0;
    }
    lo &= ~(PAGE - 1);
    hi = (hi + PAGE - 1) & ~(PAGE - 1);
    uint64_t addr = lo;
    EFI_STATUS st = BS->AllocatePages(AllocateAddress, EfiLoaderData, (hi - lo) / PAGE, &addr);
    if (st != EFI_SUCCESS) {
        fail("kernel range is not free", st);
        return 0;
    }
    uint64_t entry = 0;
    for (int i = 0; i < eh->phnum; i++) {
        const Elf64_Phdr *ph = (const Elf64_Phdr *)(elf + eh->phoff + (uint64_t)i * eh->phentsize);
        if (ph->type != 1) {
            continue;
        }
        uint8_t *dst = (uint8_t *)(uintptr_t)ph->paddr;
        memcpy(dst, elf + ph->offset, ph->filesz);
        memset(dst + ph->filesz, 0, ph->memsz - ph->filesz);
        for (uint64_t off = 0; off + 16 <= ph->filesz && off < 0x8000 && !entry; off += 8) {
            const uint64_t *q = (const uint64_t *)(dst + off);
            if (q[0] == KERNEL_ENTRY_MAGIC) {
                entry = q[1];
            }
        }
    }
    (void)info;
    if (!entry) {
        print("llm-unikernel efi: no 64-bit entry marker in the kernel\n");
    }
    return entry;
}

static void mask_shift(uint32_t mask, uint8_t *pos, uint8_t *size) {
    *pos = 0;
    *size = 0;
    if (!mask) {
        return;
    }
    while (!(mask & 1)) {
        mask >>= 1;
        (*pos)++;
    }
    while (mask & 1) {
        mask >>= 1;
        (*size)++;
    }
}

static void setup_gop(struct boot_info *info) {
    EFI_GRAPHICS_OUTPUT_PROTOCOL *gop;
    if (BS->LocateProtocol(&gop_guid, 0, (void **)&gop) != EFI_SUCCESS) {
        print("llm-unikernel efi: no GOP\n");
        return;
    }
    /* Prefer 1024x768 like the GRUB path, so tests and screenshots match. */
    for (uint32_t m = 0; m < gop->Mode->MaxMode; m++) {
        EFI_GRAPHICS_OUTPUT_MODE_INFORMATION *mi;
        UINTN sz;
        if (gop->QueryMode(gop, m, &sz, &mi) != EFI_SUCCESS) {
            continue;
        }
        if (mi->HorizontalResolution == 1024 && mi->VerticalResolution == 768 &&
            mi->PixelFormat <= PixelBitMask) {
            if (m != gop->Mode->Mode) {
                gop->SetMode(gop, m);
            }
            break;
        }
    }
    EFI_GRAPHICS_OUTPUT_MODE_INFORMATION *mi = gop->Mode->Info;
    if (mi->PixelFormat == PixelBltOnly) {
        print("llm-unikernel efi: GOP has no linear framebuffer\n");
        return;
    }
    struct fb_info *fb = &info->fb;
    fb->addr = gop->Mode->FrameBufferBase;
    fb->width = mi->HorizontalResolution;
    fb->height = mi->VerticalResolution;
    fb->pitch = mi->PixelsPerScanLine * 4;
    fb->bpp = 32;
    if (mi->PixelFormat == PixelBlueGreenRedReserved8BitPerColor) {
        fb->red_pos = 16, fb->green_pos = 8, fb->blue_pos = 0;
        fb->red_size = fb->green_size = fb->blue_size = 8;
    } else if (mi->PixelFormat == PixelRedGreenBlueReserved8BitPerColor) {
        fb->red_pos = 0, fb->green_pos = 8, fb->blue_pos = 16;
        fb->red_size = fb->green_size = fb->blue_size = 8;
    } else {
        mask_shift(mi->RedMask, &fb->red_pos, &fb->red_size);
        mask_shift(mi->GreenMask, &fb->green_pos, &fb->green_size);
        mask_shift(mi->BlueMask, &fb->blue_pos, &fb->blue_size);
    }
    fb->present = 1;
}

/* A few bone pixels in the corner, written through the GOP linear buffer
   before ExitBootServices. If the kernel never paints, this bar is what
   remains on a machine with no serial port. console_init clears it. */
static void mark_gop(const struct boot_info *info) {
    uint32_t color;
    uint8_t *fb;
    if (!info->fb.present || info->fb.bpp != 32 || info->fb.pitch < 4) {
        return;
    }
    color = ((uint32_t)0xC4u << info->fb.red_pos) | ((uint32_t)0xB4u << info->fb.green_pos) |
            ((uint32_t)0x9Au << info->fb.blue_pos);
    fb = (uint8_t *)(uintptr_t)info->fb.addr;
    for (uint32_t y = 0; y < 4 && y < info->fb.height; y++) {
        uint32_t *row = (uint32_t *)(fb + (uint64_t)y * info->fb.pitch);
        uint32_t n = info->fb.width < 64 ? info->fb.width : 64;
        for (uint32_t x = 0; x < n; x++) {
            row[x] = color;
        }
    }
}

static uint32_t region_type(uint32_t efi_type) {
    switch (efi_type) {
    case EfiLoaderCode:
    case EfiLoaderData:
    case EfiBootServicesCode:
    case EfiBootServicesData:
    case EfiConventionalMemory:
        return 1;
    case EfiACPIReclaimMemory:
        return 3;
    case EfiACPIMemoryNVS:
        return 4;
    case EfiUnusableMemory:
        return 5;
    default:
        return 2;
    }
}

/* After ExitBootServices: no firmware calls, only memory writes. Adjacent
   descriptors of the same converted type are merged so a firmware map with
   hundreds of entries fits boot_info. */
static void convert_map(struct boot_info *info, const uint8_t *map, UINTN size, UINTN dsize) {
    info->mem_count = 0;
    info->usable_bytes = 0;
    for (UINTN off = 0; off + dsize <= size; off += dsize) {
        const EFI_MEMORY_DESCRIPTOR *d = (const EFI_MEMORY_DESCRIPTOR *)(map + off);
        uint64_t base = d->PhysicalStart;
        uint64_t len = d->NumberOfPages * PAGE;
        uint32_t type = region_type(d->Type);
        if (type == 1) {
            info->usable_bytes += len;
        }
        if (info->mem_count > 0) {
            struct mem_region *last = &info->mem[info->mem_count - 1];
            if (last->type == type && last->base + last->length == base) {
                last->length += len;
                continue;
            }
        }
        if (info->mem_count >= BOOT_MAX_REGIONS) {
            continue;
        }
        struct mem_region *r = &info->mem[info->mem_count++];
        r->base = base;
        r->length = len;
        r->type = type;
    }
}

typedef void (*__attribute__((sysv_abi, noreturn)) kernel_entry_fn)(struct boot_info *);

EFI_STATUS efi_main(EFI_HANDLE image, EFI_SYSTEM_TABLE *st) {
    ST = st;
    BS = st->BootServices;
    BS->SetWatchdogTimer(0, 0, 0, 0);
    print("llm-unikernel efi: stub\n");

    uint64_t info_addr = FOUR_GIB - 1;
    EFI_STATUS s = BS->AllocatePages(AllocateMaxAddress, EfiLoaderData,
                                     (sizeof(struct boot_info) + PAGE - 1) / PAGE, &info_addr);
    if (s != EFI_SUCCESS) {
        return fail("boot_info allocation", s);
    }
    struct boot_info *info = (struct boot_info *)(uintptr_t)info_addr;
    memset(info, 0, sizeof *info);
    info->method = BOOT_UEFI;
    info->firmware = FW_UEFI;
    info->acpi_rsdp = find_rsdp();

    EFI_LOADED_IMAGE_PROTOCOL *li;
    EFI_SIMPLE_FILE_SYSTEM_PROTOCOL *fs;
    EFI_FILE_PROTOCOL *root;
    if ((s = BS->HandleProtocol(image, &loaded_image_guid, (void **)&li)) != EFI_SUCCESS) {
        return fail("loaded image protocol", s);
    }
    if ((s = BS->HandleProtocol(li->DeviceHandle, &simple_fs_guid, (void **)&fs)) != EFI_SUCCESS) {
        return fail("boot volume has no file system", s);
    }
    if ((s = fs->OpenVolume(fs, &root)) != EFI_SUCCESS) {
        return fail("open volume", s);
    }

    uint64_t elf, elf_size;
    s = read_file(root, L"\\boot\\llm-unikernel.elf", &elf, &elf_size);
    if (s != EFI_SUCCESS || !elf) {
        return fail("read \\boot\\llm-unikernel.elf", s);
    }
    uint64_t entry = load_kernel((const uint8_t *)(uintptr_t)elf, elf_size, info);
    if (!entry) {
        return EFI_INVALID_PARAMETER;
    }

    static const struct {
        const CHAR16 *path;
        const char *name;
    } mods[] = {
        {L"\\boot\\test.mod", "llm-unikernel-test"},
        {L"\\boot\\model.bin", "model"},
    };
    for (unsigned i = 0; i < sizeof mods / sizeof mods[0]; i++) {
        uint64_t at, size;
        s = read_file(root, mods[i].path, &at, &size);
        if (s != EFI_SUCCESS) {
            return fail("module read", s);
        }
        if (at && info->module_count < BOOT_MAX_MODULES) {
            struct boot_module *m = &info->modules[info->module_count++];
            m->start = at;
            m->end = at + size;
            copy_name(m->name, mods[i].name, sizeof m->name);
            print("llm-unikernel efi: module ");
            print(mods[i].name);
            print("\n");
        }
    }

    setup_gop(info);
    if (info->fb.present) {
        mark_gop(info);
        print("llm-unikernel efi: gop\n");
    }

    /* The map buffer is allocated before the final GetMemoryMap, and with
       slack, because allocating it changes the map. */
    UINTN map_size = 0, key, dsize;
    uint32_t dver;
    BS->GetMemoryMap(&map_size, 0, &key, &dsize, &dver);
    map_size += 16 * dsize;
    uint8_t *map;
    if ((s = BS->AllocatePool(EfiLoaderData, map_size, (void **)&map)) != EFI_SUCCESS) {
        return fail("memory map allocation", s);
    }
    print("llm-unikernel efi: exit boot services\n");
    for (int tries = 0;; tries++) {
        UINTN size = map_size;
        s = BS->GetMemoryMap(&size, (EFI_MEMORY_DESCRIPTOR *)map, &key, &dsize, &dver);
        if (s != EFI_SUCCESS) {
            return fail("GetMemoryMap", s);
        }
        s = BS->ExitBootServices(image, key);
        if (s == EFI_SUCCESS) {
            convert_map(info, map, size, dsize);
            break;
        }
        if (tries > 4) {
            return fail("ExitBootServices", s);
        }
    }

    __asm__ volatile("cli");
    ((kernel_entry_fn)(uintptr_t)entry)(info);
}
