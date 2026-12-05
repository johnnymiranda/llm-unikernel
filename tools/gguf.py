"""A small GGUF reader: metadata, tensor table, and numpy views of the data.
Enough for the packer; no dependency on the gguf package."""

import struct

import numpy as np

GGML_F32, GGML_F16, GGML_Q8_0, GGML_BF16 = 0, 1, 8, 30
TYPE_NAMES = {0: "F32", 1: "F16", 8: "Q8_0", 30: "BF16"}

# GGUF metadata value types
_U8, _I8, _U16, _I16, _U32, _I32, _F32, _BOOL, _STR, _ARR, _U64, _I64, _F64 = range(13)
_SCALAR = {_U8: "<B", _I8: "<b", _U16: "<H", _I16: "<h", _U32: "<I", _I32: "<i",
           _F32: "<f", _BOOL: "<?", _U64: "<Q", _I64: "<q", _F64: "<d"}


class GGUF:
    def __init__(self, path):
        self.path = path
        self.mm = np.memmap(path, dtype=np.uint8, mode="r")
        self.pos = 0
        if bytes(self.mm[:4]) != b"GGUF":
            raise ValueError(f"{path} is not GGUF")
        self.pos = 4
        self.version = self._u32()
        n_tensors = self._u64()
        n_kv = self._u64()
        self.meta = {}
        for _ in range(n_kv):
            key = self._str()
            self.meta[key] = self._value(self._u32())
        self.tensors = {}
        for _ in range(n_tensors):
            name = self._str()
            nd = self._u32()
            dims = [self._u64() for _ in range(nd)]
            ttype = self._u32()
            off = self._u64()
            self.tensors[name] = (dims, ttype, off)
        align = self.meta.get("general.alignment", 32)
        self.data_start = (self.pos + align - 1) // align * align

    def _read(self, fmt):
        n = struct.calcsize(fmt)
        v = struct.unpack(fmt, bytes(self.mm[self.pos:self.pos + n]))[0]
        self.pos += n
        return v

    def _u32(self):
        return self._read("<I")

    def _u64(self):
        return self._read("<Q")

    def _str(self):
        n = self._u64()
        s = bytes(self.mm[self.pos:self.pos + n]).decode("utf-8", errors="surrogateescape")
        self.pos += n
        return s

    def _value(self, t):
        if t == _STR:
            return self._str()
        if t == _ARR:
            et = self._u32()
            n = self._u64()
            if et in _SCALAR:
                fmt = _SCALAR[et]
                size = struct.calcsize(fmt)
                arr = np.frombuffer(bytes(self.mm[self.pos:self.pos + n * size]), dtype=fmt[1:] if fmt[1] != "?" else "?")
                self.pos += n * size
                return arr
            return [self._value(et) for _ in range(n)]
        return self._read(_SCALAR[t])

    def raw(self, name):
        """(dims, type, bytes view) for a tensor. dims[0] is the row length."""
        dims, ttype, off = self.tensors[name]
        n = 1
        for d in dims:
            n *= d
        if ttype == GGML_F32:
            size = n * 4
        elif ttype in (GGML_F16, GGML_BF16):
            size = n * 2
        elif ttype == GGML_Q8_0:
            size = n // 32 * 34
        else:
            raise ValueError(f"{name}: unsupported type {ttype}")
        start = self.data_start + off
        return dims, ttype, self.mm[start:start + size]

    def f32(self, name):
        dims, ttype, b = self.raw(name)
        if ttype == GGML_F32:
            return np.frombuffer(b, dtype="<f4").reshape(list(reversed(dims)))
        if ttype == GGML_F16:
            return np.frombuffer(b, dtype="<f2").astype(np.float32).reshape(list(reversed(dims)))
        if ttype == GGML_BF16:
            u = np.frombuffer(b, dtype="<u2").astype(np.uint32) << 16
            return u.view(np.float32).reshape(list(reversed(dims)))
        if ttype == GGML_Q8_0:
            q, d = q8_0_split(b, dims)
            return (q.astype(np.float32).reshape(-1, 32) * d.reshape(-1, 1)).reshape(list(reversed(dims)))
        raise ValueError(ttype)


def q8_0_split(b, dims):
    """GGML Q8_0 blocks (fp16 scale + 32 int8) -> (int8 quants, f32 scales),
    both in row-major order."""
    blocks = np.frombuffer(b, dtype=np.dtype([("d", "<f2"), ("q", "i1", 32)]))
    return blocks["q"].reshape(-1), blocks["d"].astype(np.float32)
