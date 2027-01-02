"""Compile the native session fixture against a built checkout, from that checkout's root."""
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tempfile


def run():
    if sys.argv[1:] not in ([], ['--base']):
        raise SystemExit('Usage: replay.py [--base]')
    base = bool(sys.argv[1:])
    root = Path.cwd()
    build = root / 'build'
    source = Path(__file__).with_name('session.cpp').read_text()
    if base:
        # The old session could report only an error message. Adapt the injected result, not the serving code.
        for old, new in [('Status::RamLimit', 'Status::Error'), ('"fixture pressure", target', '"fixture pressure"')]:
            assert source.count(old) == 1
            source = source.replace(old, new)
    lines = subprocess.check_output(['ninja', '-t', 'commands', 'prompt_match_test'], cwd=build, text=True)
    link, = [shlex.split(line) for line in lines.splitlines() if ' -o prompt_match_test ' in line]
    libraries = link[link.index('-o') + 2:]
    if libraries[-2:] == ['&&', ':']:
        del libraries[-2:]
    compile_cmd, = [shlex.split(line) for line in lines.splitlines() if line.endswith('/prompt_match_test.cpp')]
    flags = compile_cmd[:compile_cmd.index('-MD')]
    with tempfile.TemporaryDirectory() as tmp:
        test = Path(tmp) / 'session.cpp'
        test.write_text(source)
        binary = test.with_suffix('')
        subprocess.run([*flags, '-Werror', test, '-o', binary, '-Wl,--start-group', *libraries, '-Wl,--end-group'],
                       cwd=build, check=True)
        result = subprocess.run([binary], text=True, capture_output=True, timeout=30)
    print(result.stdout, end='')
    print(result.stderr, end='')
    assert re.findall(r'^CASE (\d+)$', result.stdout, re.M) == list('012345678')
    failures = re.findall(r'^FAIL: (.*)$', result.stderr, re.M)
    if base:
        assert result.returncode == 1 and failures == [
            'packed prompt refusal', 'single reader refusal', 'decode group refusal',
            'inline prompt refusal', 'inline decode refusal']
    else:
        assert result.returncode == 0 and not failures and result.stdout.endswith('TOTAL 0\n')
        cases = re.split(r'^CASE \d+\n', result.stdout, flags=re.M)[1:]
        for i, slot in [(0, 1), (3, 0), (4, 1)]:
            assert re.findall(r'^BDONE (\d+) 0 ram ', cases[i], re.M) == [str(slot)]
            assert 'ERR ' not in cases[i]
        for i in (6, 7):
            assert re.findall(r'^(ERR .+|DONE \d+)', cases[i], re.M) == ['ERR fixture pressure', 'DONE 1']
        for i in (1, 2, 5, 8):
            assert cases[i].splitlines().count('ERR fixture pressure') == 1 and 'DONE ' not in cases[i]


if __name__ == '__main__':
    run()
