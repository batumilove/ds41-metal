"""Losslessly store an immutable Engram shard in independently readable blocks.

The receiver may also feed blocks directly from a verified checkpoint stream.
No conversion is applied to weights, scale bytes or the safetensors header.
"""
import argparse
from array import array
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
from pathlib import Path
import struct
import sys
import zlib


HEADER = struct.Struct("<8sQQQ32s")
MAGIC = b"DS41Z01\0"
BLOCK = 16384
GROUP = BLOCK * 256


def check(ok, why):
    if not ok:
        raise ValueError(why)


def encode_group(data):
    out = bytearray()
    ends = []
    for pos in range(0, len(data), BLOCK):
        src = data[pos:pos + BLOCK]
        enc = zlib.compress(src, 1)
        check(zlib.decompress(enc) == src, "zlib round trip")
        out.extend(enc)
        ends.append(len(out))
    return out, ends


def blocks(file, size, sha):
    """Read and validate an entire file including checksums of the offset table and logical bytes."""
    check(sys.byteorder == "little", "little-endian host required")
    magic, logical, stride, crc, digest = HEADER.unpack(file.read(HEADER.size))
    check(magic == MAGIC and stride == BLOCK and logical == size and
          digest == bytes.fromhex(sha) and 0 < size <= (128 << 30), "bad block header")
    count = (size + BLOCK - 1) // BLOCK
    table = array("Q")
    table.fromfile(file, count + 1)
    check(zlib.crc32(table) == crc and table[0] == file.tell() and
          table[-1] == os.fstat(file.fileno()).st_size, "bad block index")
    h = hashlib.sha256()
    for i in range(count):
        length = table[i+1] - table[i]
        check(0 < length <= BLOCK + 128, "invalid block bounds")
        data = zlib.decompress(file.read(length))
        check(len(data) == min(size-i*BLOCK, BLOCK), "wrong block length")
        h.update(data)
        yield data
    check(h.hexdigest() == sha, "logical checksum failed")


def pack(read, out, size, sha, workers=6, progress=None):
    """Consume exactly size bytes. Only publish the header after successful verification."""
    check(sys.byteorder == "little" and 1 <= workers <= 12 and
          0 < size <= (128 << 30) and len(bytes.fromhex(sha)) == 32, "invalid parameters")
    check(os.fstat(out.fileno()).st_size == 0 and out.tell() == 0, "requires empty output")
    count = (size + BLOCK - 1) // BLOCK
    start = HEADER.size + (count + 1) * 8
    out.seek(start)
    table = array("Q", [start])
    h = hashlib.sha256()
    received = 0
    written = 0
    pending = []

    def flush_group(job):
        nonlocal written
        length, future = job
        data, ends = future.result()
        begin = out.tell()
        check(out.write(data) == len(data), "short block write")
        table.extend(begin + n for n in ends)
        written += length
        if progress:
            progress(written, out.tell())

    with ThreadPoolExecutor(max_workers=workers) as pool:
        while received < size:
            n = min(GROUP, size - received)
            data = read(n)
            check(len(data) == n, "short block input")
            h.update(data)
            received += n
            pending.append((n, pool.submit(encode_group, data)))
            if len(pending) >= 2*workers:
                flush_group(pending.pop(0))
        for job in pending:
            flush_group(job)
    check(h.hexdigest() == sha, "input checksum failed")
    check(len(table) == count + 1 and table[-1] == out.tell(), "incomplete table")
    out.seek(HEADER.size)
    table.tofile(out)
    out.seek(0)
    out.write(HEADER.pack(MAGIC, size, BLOCK, zlib.crc32(table), bytes.fromhex(sha)))
    out.flush()
    os.fsync(out.fileno())
    return table[-1]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=("pack", "verify", "unpack"))
    ap.add_argument("source", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--bytes", type=int, required=True)
    ap.add_argument("--sha256", required=True)
    args = ap.parse_args()
    if (args.action == "verify") != (args.out is None):
        ap.error("provide --out only when packing or unpacking")
    if args.out is not None:
        check(not os.path.lexists(args.out), "output already exists")
        tmp = args.out.with_name(args.out.name + ".part")
    with args.source.open("rb") as src:
        if args.action == "pack":
            check(args.source.stat().st_size == args.bytes, "input size mismatch")
            with tmp.open("xb") as out:
                pack(src.read, out, args.bytes, args.sha256)
            with tmp.open("rb") as sealed:
                for _ in blocks(sealed, args.bytes, args.sha256):
                    pass
        elif args.action == "unpack":
            with tmp.open("xb") as out:
                for data in blocks(src, args.bytes, args.sha256):
                    out.write(data)
        else:
            for _ in blocks(src, args.bytes, args.sha256):
                pass
    if args.out is not None:
        os.link(tmp, args.out)
        tmp.unlink()
    print("VERIFIED", args.bytes, args.sha256)


if __name__ == "__main__":
    main()
