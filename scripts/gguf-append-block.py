#!/usr/bin/env python3
"""Append one transformer block from a donor GGUF to a copy of a trunk GGUF (TASKS #164: the NextN / MTP block).

The trunk's bytes are copied as they are: its metadata (plus one new key), its tensor table and its whole data
region, with the same tensor order and offsets. The donor's tensors of the chosen block are appended after the
trunk's data, each at an aligned offset, and listed at the end of the tensor table. Only tensor bytes move, so any
quant type works and nothing is requantized. Pure python, no numpy.

  scripts/gguf-append-block.py --trunk T.gguf --donor D.gguf --block 45 --out OUT.gguf [--set-key glm5-next.nextn_predict_layers=u32:1] [--dry-run]

The donor may be one shard of a split model: only the shard that holds the block's tensors is read.
"""
import argparse
import os
import shutil
import struct
import sys

SCALAR = {0: '<B', 1: '<b', 2: '<H', 3: '<h', 4: '<I', 5: '<i', 6: '<f', 7: '<?', 10: '<Q', 11: '<q', 12: '<d'}
T_STRING, T_ARRAY, T_UINT32 = 8, 9, 4
# ggml type -> (block size in elements, block bytes)
BLK = {0: (1, 4), 1: (1, 2), 2: (32, 18), 3: (32, 20), 6: (32, 22), 7: (32, 24), 8: (32, 34), 9: (32, 36),
       10: (256, 84), 11: (256, 110), 12: (256, 144), 13: (256, 176), 14: (256, 210), 15: (256, 292),
       16: (256, 66), 17: (256, 74), 18: (256, 98), 19: (256, 50), 20: (32, 18), 21: (256, 110), 22: (256, 82),
       23: (256, 136), 24: (1, 1), 25: (1, 2), 26: (1, 4), 27: (1, 8), 28: (1, 8), 29: (256, 56), 30: (1, 2),
       34: (256, 54), 35: (256, 66), 39: (32, 17)}


class Reader:
    def __init__(self, path):
        self.f = open(path, 'rb')
        self.path = path
        if self.f.read(4) != b'GGUF':
            raise SystemExit(f"{path}: not a GGUF file")
        (self.version,) = self.rd('<I')
        if self.version != 3:
            raise SystemExit(f"{path}: GGUF version {self.version}, only 3 is handled")
        (self.n_tensors,) = self.rd('<Q')
        (self.n_kv,) = self.rd('<Q')
        self.kv = {}        # key -> (type, value)
        self.kv_raw = {}    # key -> raw bytes of the whole pair
        for _ in range(self.n_kv):
            start = self.f.tell()
            key = self.rstr()
            (t,) = self.rd('<I')
            val = self.rval(t)
            end = self.f.tell()
            self.f.seek(start)
            self.kv_raw[key] = self.f.read(end - start)
            self.kv[key] = (t, val)
        self.tensors = []   # (name, dims, type, offset, raw info bytes)
        for _ in range(self.n_tensors):
            start = self.f.tell()
            name = self.rstr()
            (nd,) = self.rd('<I')
            dims = [self.rd('<Q')[0] for _ in range(nd)]
            (ty,) = self.rd('<I')
            (off,) = self.rd('<Q')
            end = self.f.tell()
            self.f.seek(start)
            raw = self.f.read(end - start)
            self.tensors.append((name, dims, ty, off, raw))
        self.alignment = self.kv.get('general.alignment', (T_UINT32, 32))[1]
        self.data_start = align(self.f.tell(), self.alignment)
        self.file_size = os.fstat(self.f.fileno()).st_size

    def rd(self, fmt):
        b = self.f.read(struct.calcsize(fmt))
        return struct.unpack(fmt, b)

    def rstr(self):
        (n,) = self.rd('<Q')
        return self.f.read(n).decode('utf-8', 'replace')

    def rval(self, t):
        if t == T_STRING:
            return self.rstr()
        if t == T_ARRAY:
            (et,) = self.rd('<I')
            (n,) = self.rd('<Q')
            return [self.rval(et) for _ in range(n)]
        return self.rd(SCALAR[t])[0]


def align(x, a):
    return (x + a - 1) // a * a


def nbytes(dims, ty):
    bs, bb = BLK[ty]
    n = 1
    for d in dims:
        n *= d
    if n % bs:
        raise SystemExit(f"tensor size {n} not a multiple of the block size {bs} for type {ty}")
    return n // bs * bb


def enc_str(s):
    b = s.encode('utf-8')
    return struct.pack('<Q', len(b)) + b


def enc_kv(key, spec):
    kind, val = spec.split(':', 1)
    if kind == 'u32':
        return enc_str(key) + struct.pack('<I', T_UINT32) + struct.pack('<I', int(val))
    if kind == 'str':
        return enc_str(key) + struct.pack('<I', T_STRING) + enc_str(val)
    raise SystemExit(f"unknown key kind {kind}")


def copy_range(src, dst, start, size, buf=64 << 20):
    src.seek(start)
    left = size
    while left:
        chunk = src.read(min(buf, left))
        if not chunk:
            raise SystemExit("short read while copying tensor data")
        dst.write(chunk)
        left -= len(chunk)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--trunk', required=True)
    ap.add_argument('--donor', required=True)
    ap.add_argument('--block', type=int, required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--set-key', action='append', default=[], help='key=kind:value, kind u32|str; replaces or adds')
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args()

    trunk = Reader(a.trunk)
    donor = Reader(a.donor)
    prefix = f"blk.{a.block}."
    donor_block = [t for t in donor.tensors if t[0].startswith(prefix)]
    if not donor_block:
        raise SystemExit(f"{a.donor}: no tensors of block {a.block}")
    if any(t[0].startswith(prefix) for t in trunk.tensors):
        raise SystemExit(f"{a.trunk}: already holds block {a.block}")
    for name, dims, ty, off, _ in trunk.tensors:
        if ty not in BLK:
            raise SystemExit(f"trunk tensor {name} has type {ty} without a size table entry")
    trunk_data_size = trunk.file_size - trunk.data_start

    # header: metadata (trunk's pairs, keys replaced or added), tensor table (trunk's infos + the block's)
    kv_items = dict(trunk.kv_raw)
    for spec in a.set_key:
        key, val = spec.split('=', 1)
        kv_items[key] = enc_kv(key, val)
    table = [raw for (_, _, _, _, raw) in trunk.tensors]
    new_infos = []
    off = align(trunk_data_size, trunk.alignment)
    for name, dims, ty, doff, _ in donor_block:
        size = nbytes(dims, ty)
        info = enc_str(name) + struct.pack('<I', len(dims)) + b''.join(struct.pack('<Q', d) for d in dims) \
            + struct.pack('<I', ty) + struct.pack('<Q', off)
        table.append(info)
        new_infos.append((name, dims, ty, doff, size, off))
        off = align(off + size, trunk.alignment)
    header = b'GGUF' + struct.pack('<I', 3) + struct.pack('<Q', len(table)) + struct.pack('<Q', len(kv_items))
    header += b''.join(kv_items.values()) + b''.join(table)
    data_start = align(len(header), trunk.alignment)

    total = data_start + off
    print(f"trunk : {a.trunk}: {trunk.n_tensors} tensors, data {trunk_data_size/1e9:.3f} GB")
    print(f"donor : {a.donor}: block {a.block} = {len(donor_block)} tensors, {sum(s for *_, s, _ in new_infos)/1e9:.3f} GB")
    for name, dims, ty, _, size, o in new_infos:
        print(f"    {name:48s} {str(dims):24s} type {ty:3d} {size/1e6:9.1f} MB at {o}")
    print(f"out   : {a.out}: {len(table)} tensors, {len(kv_items)} keys, {total/1e9:.3f} GB")
    if a.dry_run:
        return 0

    with open(a.out, 'wb') as out:
        out.write(header)
        out.write(b'\0' * (data_start - len(header)))
        copy_range(trunk.f, out, trunk.data_start, trunk_data_size)
        pos = trunk_data_size
        for name, dims, ty, doff, size, o in new_infos:
            out.write(b'\0' * (o - pos))
            copy_range(donor.f, out, donor.data_start + doff, size)
            pos = o + size
        out.write(b'\0' * (off - pos))
    got = os.path.getsize(a.out)
    print(f"wrote {a.out} ({got/1e9:.3f} GB){' OK' if got == total else ' SIZE MISMATCH'}")
    return 0 if got == total else 1


if __name__ == '__main__':
    sys.exit(main())
