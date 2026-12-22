"""Cross-check the portable encoder, native reader and damaged-input rejection."""
from pathlib import Path
import hashlib
import json
import os
import random
import struct
import subprocess
import sys
import tempfile
import unittest
import zlib

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root/"scripts"))
import engram_blocks as eb


class Blocks(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.folder = Path(directory.name)
        self.raw = self.folder/"raw"
        self.output = self.folder/"test.ds41z"
        data = bytes(16384) + os.urandom(4*eb.BLOCK+331) + bytes(range(256))*150
        self.raw.write_bytes(data)
        self.sha = hashlib.sha256(data).hexdigest()
        self.size = len(data)
        with self.raw.open("rb") as f, self.output.open("xb") as out:
            eb.pack(f.read, out, self.size, self.sha, 2)

    def native(self, expected):
        exe = root/"build/engram-blocks-test"
        if not exe.exists():
            self.skipTest("use make test-engram-blocks for the native checks")
        result = subprocess.run([exe, self.output, self.raw], check=False)
        self.assertEqual(result.returncode, expected)

    def test_round_trip(self):
        with self.output.open("rb") as f:
            self.assertEqual(b"".join(eb.blocks(f, self.size, self.sha)), self.raw.read_bytes())
        self.native(0)

    def test_input_guards(self):
        with self.assertRaises(ValueError), (self.folder/"short").open("xb") as out:
            eb.pack(lambda n: bytes(n-1), out, self.size, self.sha)
        with self.assertRaises(ValueError), (self.folder/"wrong").open("xb") as out:
            eb.pack(bytes, out, self.size, self.sha)

    def test_corruption(self):
        image = self.output.read_bytes()
        for pos in (0, 16, 24, 64, -1):
            damaged = bytearray(image)
            damaged[pos] ^= 1
            self.output.write_bytes(damaged)
            with self.assertRaises((ValueError, zlib.error)), self.output.open("rb") as f:
                list(eb.blocks(f,self.size,self.sha))
            self.native(3 if pos>=0 else 4)
        self.output.write_bytes(image[:-1])
        self.native(3)

    def test_model_paths(self):
        exe = root/"build/engram-paths-test"
        if not exe.exists():
            self.skipTest("use make test-engram-blocks for the native checks")
        raw = self.folder/"raw-model"
        packed = self.folder/"blocked-model"
        raw.mkdir()
        packed.mkdir()
        rng = random.Random(13)
        index = {}
        rows = 24*257
        for layer in (1,14):
            name = f"engram-{layer}.safetensors"
            content = rng.randbytes(296 + rows*256) + bytes(rng.randrange(116,125) for _ in range(rows*8))
            (raw/name).write_bytes(content)
            sha = hashlib.sha256(content).hexdigest()
            with (raw/name).open("rb") as f, (packed/(name+".ds41z")).open("xb") as out:
                eb.pack(f.read,out,len(content),sha,2)
            view = {}
            pos = 296
            for what,dt,cols in [("weight","F8_E4M3",256),("scale","F8_E8M0",8)]:
                key = f"layers.{layer}.engram.embed.{what}"
                index[key] = name
                view[key] = dict(shape=[rows,cols],dtype=dt,data_offsets=[pos,pos+rows*cols])
                pos+=rows*cols
            data = json.dumps(view).encode()
            for folder in (raw,packed):
                (folder/(name+".view")).write_bytes(struct.pack("<Q",len(data))+data)
        for folder in (raw,packed):
            (folder/"model.safetensors.index.json").write_text(json.dumps(dict(weight_map=index)))
        (raw/"engram_tables.bin").write_bytes(
            b"ENG1" + struct.pack("<8I",256,256,2,2,4,8,1,14) +
            struct.pack("<256I",*range(256)) + struct.pack("<48q",*([257]*48)) +
            struct.pack("<48q",*([i*257 for i in range(24)]*2)) +
            struct.pack("<8q",3,7,11,13,17,19,23,29))
        subprocess.run([exe,raw,packed],check=True)
        view["layers.14.engram.embed.scale"]["shape"][1] = 2
        data = json.dumps(view).encode()
        (packed/(name+".view")).write_bytes(struct.pack("<Q",len(data))+data)
        self.assertEqual(subprocess.run([exe,raw,packed],check=False).returncode,4)


if __name__ == "__main__":
    unittest.main()
