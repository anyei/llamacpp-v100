#!/usr/bin/env python3
"""Build an MTP-only head GGUF for a model whose main file has no NextN block (TASKS #164, GLM-5.3-Flash).

The head file is what the fork's draft-mtp drafter loads with --model-draft (as the Flash-Next head of #143): the
trunk's metadata (all keys, nextn_predict_layers set to 1), the NextN block's tensors taken from a donor GGUF that has
them (blk.<block>.*), and the trunk's own token embedding, output head and output norm, which the draft graph reads
when the block carries no copies of them. Tensor bytes are copied as they are; nothing is requantized. Pure python.

  scripts/gguf-mtp-head.py --trunk T.gguf --donor D.gguf --block 45 --out HEAD.gguf [--dry-run]

The donor may be one shard of a split model: only the shard holding the block is read.
"""
import argparse
import os
import struct
import sys

SCALAR = {0: '<B', 1: '<b', 2: '<H', 3: '<h', 4: '<I', 5: '<i', 6: '<f', 7: '<?', 10: '<Q', 11: '<q', 12: '<d'}
T_STRING, T_ARRAY, T_UINT32 = 8, 9, 4
BLK = {0: (1, 4), 1: (1, 2), 2: (32, 18), 3: (32, 20), 6: (32, 22), 7: (32, 24), 8: (32, 34), 9: (32, 36),
       10: (256, 84), 11: (256, 110), 12: (256, 144), 13: (256, 176), 14: (256, 210), 15: (256, 292),
       16: (256, 66), 17: (256, 74), 18: (256, 98), 19: (256, 50), 20: (32, 18), 21: (256, 110), 22: (256, 82),
       23: (256, 136), 24: (1, 1), 25: (1, 2), 26: (1, 4), 27: (1, 8), 28: (1, 8), 29: (256, 56), 30: (1, 2),
       34: (256, 54), 35: (256, 66), 39: (32, 17)}
TRUNK_GLOBALS = ('token_embd.weight', 'output.weight', 'output_norm.weight')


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
        self.kv = {}
        self.kv_raw = {}
        self.kv_elem_type = {}
        for _ in range(self.n_kv):
            start = self.f.tell()
            key = self.rstr()
            (t,) = self.rd('<I')
            if t == T_ARRAY:
                pos = self.f.tell(); (et,) = self.rd('<I'); self.f.seek(pos); self.kv_elem_type[key] = et
            val = self.rval(t)
            end = self.f.tell()
            self.f.seek(start)
            self.kv_raw[key] = self.f.read(end - start)
            self.kv[key] = (t, val)
        self.tensors = {}
        for _ in range(self.n_tensors):
            name = self.rstr()
            (nd,) = self.rd('<I')
            dims = [self.rd('<Q')[0] for _ in range(nd)]
            (ty,) = self.rd('<I')
            (off,) = self.rd('<Q')
            self.tensors[name] = (dims, ty, off)
        self.alignment = self.kv.get('general.alignment', (T_UINT32, 32))[1]
        self.data_start = align(self.f.tell(), self.alignment)

    def rd(self, fmt):
        return struct.unpack(fmt, self.f.read(struct.calcsize(fmt)))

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
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args()

    trunk = Reader(a.trunk)
    donor = Reader(a.donor)
    arch = trunk.kv['general.architecture'][1]
    # a non-first shard of a split donor carries only the split.* keys
    darch = donor.kv.get('general.architecture')
    if darch is not None and darch[1] != arch:
        raise SystemExit(f"architecture mismatch: trunk {arch}, donor {darch[1]}")
    prefix = f"blk.{a.block}."
    block = sorted(n for n in donor.tensors if n.startswith(prefix))
    if not block:
        raise SystemExit(f"{a.donor}: no tensors of block {a.block}")
    if f"{prefix}nextn.eh_proj.weight" not in donor.tensors:
        raise SystemExit(f"{a.donor}: block {a.block} is not a NextN block (no nextn.eh_proj)")
    for g in TRUNK_GLOBALS:
        if g not in trunk.tensors:
            raise SystemExit(f"{a.trunk}: missing {g}")

    # metadata: every trunk key except split.*, with the NextN count set. The fork counts the NextN block inside
    # block_count and sizes every per-layer array to that count (deepseek4.cpp: "block_count INCLUDES the nextn block"),
    # so block_count grows by one and the per-layer arrays gain one entry for the NextN block (a full-attention layer).
    kv_items = {k: v for k, v in trunk.kv_raw.items() if not k.startswith('split.')}
    key = f"{arch}.nextn_predict_layers"
    kv_items[key] = enc_str(key) + struct.pack('<I', T_UINT32) + struct.pack('<I', 1)
    n_layer = trunk.kv[f"{arch}.block_count"][1]
    kv_items[f"{arch}.block_count"] = enc_str(f"{arch}.block_count") + struct.pack('<I', T_UINT32) + struct.pack('<I', n_layer + 1)
    ARR_FMT = {4: ('<I', T_UINT32), 5: ('<i', 5), 6: ('<f', 6), 7: ('<?', 7), 10: ('<Q', 10), 11: ('<q', 11)}
    for k, (t, val) in trunk.kv.items():
        if t != T_ARRAY or not k.startswith(arch + '.') or len(val) != n_layer:
            continue
        if k.endswith('.indexer.types'):
            continue   # read with the trunk depth
        et = trunk.kv_elem_type[k]
        if et not in ARR_FMT:
            continue
        fmt, _ = ARR_FMT[et]
        ext = val + [1 if k.endswith('.head_count_kv') else val[-1]]
        kv_items[k] = enc_str(k) + struct.pack('<I', T_ARRAY) + struct.pack('<I', et) + struct.pack('<Q', len(ext)) \
            + b''.join(struct.pack(fmt, v) for v in ext)
        print(f"    per-layer key {k}: {len(val)} -> {len(ext)} entries (last = {ext[-1]})")
    name_key = 'general.name'
    kv_items[name_key] = enc_str(name_key) + struct.pack('<I', T_STRING) + enc_str(f"{trunk.kv.get('general.name', (0, arch))[1]} NextN (MTP) head")

    # tensor table: the trunk's globals first, then the block, each at an aligned offset
    plan = []   # (name, dims, ty, reader, src_off, size, out_off)
    off = 0
    for src, names in ((trunk, TRUNK_GLOBALS), (donor, block)):
        for n in names:
            dims, ty, soff = src.tensors[n]
            size = nbytes(dims, ty)
            plan.append((n, dims, ty, src, soff, size, off))
            off = align(off + size, trunk.alignment)
    table = b''
    for n, dims, ty, _, _, _, o in plan:
        table += enc_str(n) + struct.pack('<I', len(dims)) + b''.join(struct.pack('<Q', d) for d in dims) \
            + struct.pack('<I', ty) + struct.pack('<Q', o)
    header = b'GGUF' + struct.pack('<I', 3) + struct.pack('<Q', len(plan)) + struct.pack('<Q', len(kv_items))
    header += b''.join(kv_items.values()) + table
    data_start = align(len(header), trunk.alignment)
    total = data_start + off

    print(f"trunk : {a.trunk}: {trunk.n_tensors} tensors, globals {', '.join(TRUNK_GLOBALS)}")
    print(f"donor : {a.donor}: block {a.block} = {len(block)} tensors")
    for n, dims, ty, src, _, size, o in plan:
        print(f"    {n:48s} {str(dims):24s} type {ty:3d} {size/1e6:9.1f} MB from {'trunk' if src is trunk else 'donor'}")
    print(f"out   : {a.out}: {len(plan)} tensors, {len(kv_items)} keys, {total/1e9:.3f} GB")
    if a.dry_run:
        return 0
    with open(a.out, 'wb') as out:
        out.write(header)
        out.write(b'\0' * (data_start - len(header)))
        pos = 0
        for n, dims, ty, src, soff, size, o in plan:
            out.write(b'\0' * (o - pos))
            copy_range(src.f, out, src.data_start + soff, size)
            pos = o + size
        out.write(b'\0' * (off - pos))
    got = os.path.getsize(a.out)
    print(f"wrote {a.out} ({got/1e9:.3f} GB){' OK' if got == total else ' SIZE MISMATCH'}")
    return 0 if got == total else 1


if __name__ == '__main__':
    sys.exit(main())
