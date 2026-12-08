#!/usr/bin/env python3
"""Wrap a packed model as a disk the kernel reads with large commands.

The first 512 bytes are the load header (magic, payload length, first
payload sector). The payload starts at LBA 1. See arch/x86_64/modeldisk.c.
"""

import struct
import sys

MAGIC = 0x31444C4D4C4C4D4C  # "LLMLOAD1"


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: pack_disk.py MODEL.bin MODEL.img")
    payload = open(sys.argv[1], "rb").read()
    header = struct.pack("<QQQ", MAGIC, len(payload), 1)
    header += b"\0" * (512 - len(header))
    tail = b"\0" * ((-len(payload)) % 512)
    open(sys.argv[2], "wb").write(header + payload + tail)
    print(f"wrote    {sys.argv[2]}  {len(payload)} bytes at LBA 1")


if __name__ == "__main__":
    main()
