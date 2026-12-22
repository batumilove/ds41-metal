"""Build an isolated two-stream query verifier in a new directory."""
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from join import joined

HERE = Path(__file__).resolve().parent
TREE = HERE.parent/'tree'
sys.path.insert(0, str(TREE))
from build import FORK, generate


def sources(dest, kind):
    if kind not in ('tree', 'measure'):
        raise ValueError('Specify tree or measure')
    dest.mkdir(mode=0o700, parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory(dir=dest) as temp:
        base = Path(temp)
        generate(base)
        h, s = joined((base/'engine.hpp').read_text(), (base/'engine.mm').read_text())
        (dest/'engine.hpp').write_text(h)
        (dest/'engine.mm').write_text(s)
        shutil.copyfile(base/'shortlist.inc', dest/'shortlist.inc')
    for name in ('state.inc', 'fixture.hpp'):
        shutil.copyfile(TREE/name, dest/name)
    shutil.copyfile(HERE/'query_plan.hpp', dest/'query_plan.hpp')
    shutil.copyfile(TREE/'verify.mm' if kind=='tree' else HERE/'measure.mm', dest/'verify.mm')


def main(dest, kind):
    os.umask(0o077)
    sources(dest, kind)
    subprocess.run(['/usr/bin/xcrun','clang++','-std=c++20','-mcpu=apple-m3',
        '-O3','-flto','-fno-exceptions','-fno-rtti','-fno-math-errno','-fno-trapping-math',
        '-fomit-frame-pointer','-Wall','-Wextra','-Wno-unused-parameter','-Wno-deprecated-declarations',
        '-I.','-I',FORK/'src','-fobjc-arc','engine.mm','verify.mm',
        FORK/'src/tokenizer_split.mm','-framework','Accelerate','-framework','Metal',
        '-framework','Foundation','-framework','CoreGraphics','-framework','ImageIO',
        '-lpthread','-lz','-o','verify'], cwd=dest, check=True)
    for f in sorted(dest.iterdir()):
        print('joined', kind, f.name, hashlib.sha256(f.read_bytes()).hexdigest())


if __name__ == '__main__':
    if not __debug__ or len(sys.argv)!=3:
        raise SystemExit('Usage: prepare.py tree|measure NEW_DIRECTORY')
    main(Path(sys.argv[2]).absolute(), sys.argv[1])
