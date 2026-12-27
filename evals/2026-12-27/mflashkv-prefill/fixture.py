"""Generate the fixed input and print one engine command. Does not load the model or access the SSD."""
import argparse
import hashlib
import shlex
from pathlib import Path


def prompt(fixtures, count):
    before, body, after = [line.split(',') for line in (fixtures / 'prefill.ids').read_text().splitlines()]
    size = count - len(before) - len(after)
    assert size > 0 and body
    copies, tail = divmod(size, len(body))
    ids = before + body * copies + body[:tail] + after
    assert len(ids) == count and all(0 <= int(x) < 248320 for x in ids)
    return ','.join(ids) + '\n'


def command(engine, pack, profile, tokens, chunk, ssd):
    args = [str(engine), '--model', str(pack), '--tokens-file', str(tokens), '--kv', 'int8',
            '--kv-resident', '20480', '--max-context', '106496', '--max-new', '32', '--greedy',
            '--spec', '2', '--prefill', str(chunk), '--resident-experts', '--expert-cache', '5500',
            '--resident-budget-gib', '35', '--adapt-swaps', '0', '--expert-profile', str(profile), '--gpu', '0']
    if ssd:
        args.append('--mflashkv')
    return args


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('engine', type=Path)
    parser.add_argument('pack', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('chunk', type=int, choices=(4096, 8192))
    parser.add_argument('--ssd', action='store_true')
    a = parser.parse_args()
    data = Path(__file__).resolve().parents[3] / 'data'
    tokens = prompt(data / 'bench', 102400)
    with a.output.open('x') as f:
        f.write(tokens)
    print(hashlib.sha256(tokens.encode()).hexdigest())
    print(shlex.join(command(a.engine, a.pack, data / 'profiles/qwen4exp-48x512.prof', a.output, a.chunk, a.ssd)))
