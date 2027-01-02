"""Check a native writer and the console against the same temporary page."""
from pathlib import Path
import subprocess
import sys
import tempfile

root = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(root))
from console.telemetry import TelemetryPage


def check():
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / 'writer'
        path = Path(tmp) / 'page'
        subprocess.run(['c++', '-std=c++20', '-Wall', '-Wextra', '-Werror', '-Iinclude',
                        Path(__file__).with_name('writer.cpp'), 'build/libplatform.a', '-ldl', '-o', exe],
                       check=True, cwd=root)
        with subprocess.Popen([exe, path], stdin=subprocess.PIPE, stdout=subprocess.PIPE) as child:
            try:
                assert child.stdout.readline() == b'ready\n'
                assert not any(fd.readlink() == path for fd in Path(f'/proc/{child.pid}/fd').iterdir())
                viewer = TelemetryPage(1, str(path))
                try:
                    data = viewer.read()
                    assert data['seq'] == 2 and data['vram_per_layer'][:2] == [1, 2]
                    assert data['_cells'] == bytes([128, 0, 192, 128]) and data['_prior'] == b'\x09'
                    viewer.touch_viewer(987654)
                finally:
                    viewer.close()
                child.communicate(b'x', timeout=5)
                assert child.returncode == 0
            finally:
                if child.poll() is None:
                    child.kill()
        print('Native descriptor released. Sequence, tiers, prior bits, layer counts and viewer timestamp match.')


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('Run without Python optimization.')
    check()
