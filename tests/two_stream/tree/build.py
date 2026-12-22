"""Generate a separate tree verifier without updating the other builds."""
from hashlib import sha256
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from extend import engine

HERE=Path(__file__).resolve().parent
FORK=HERE.parents[2]


def generate(dest):
    # Reuse the common two-stream generator in a private build directory.
    # The checkout's other verifiers can be pinned by a previous trial.
    with tempfile.TemporaryDirectory(dir=dest) as temp:
        root=Path(temp)
        (root/'src').symlink_to(FORK/'src',target_is_directory=True)
        script=root/'tests/two_stream/generate.py'
        script.parent.mkdir(parents=True)
        shutil.copyfile(HERE.parent/'generate.py',script)
        subprocess.run([sys.executable,'-B',script,'--drafts'],check=True)
        base=root/'build/duplex'
        h,s=engine((base/'engine.hpp').read_text(),(base/'engine.mm').read_text())
        for name,data in (('engine.hpp',h),('engine.mm',s),('shortlist.inc',(base/'shortlist.inc').read_text())):
            with (dest/name).open('x') as out:
                out.write(data)
            print(name,sha256(data.encode()).hexdigest(),flush=True)


def main(dest):
    os.umask(0o077)
    if not __debug__:
        raise RuntimeError('Assertions required')
    dest.mkdir(mode=0o700,parents=True,exist_ok=False)
    generate(dest)
    binary=dest/'verify'
    subprocess.run(['/usr/bin/xcrun','clang++','-std=c++20','-mcpu=apple-m3',
        '-O3','-flto','-fno-exceptions','-fno-rtti','-fno-math-errno','-fno-trapping-math',
        '-fomit-frame-pointer','-Wall','-Wextra','-Wno-unused-parameter','-Wno-deprecated-declarations',
        '-I',dest,'-I',FORK/'src','-fobjc-arc',dest/'engine.mm',HERE/'verify.mm',
        FORK/'src/tokenizer_split.mm','-framework','Accelerate','-framework','Metal',
        '-framework','Foundation','-framework','CoreGraphics','-framework','ImageIO',
        '-lpthread','-lz','-o',binary],check=True)
    print('verify',sha256(binary.read_bytes()).hexdigest())


if __name__=='__main__':
    if len(sys.argv)!=2:
        raise SystemExit('Usage: build.py NEW_DIRECTORY')
    main(Path(sys.argv[1]).absolute())
