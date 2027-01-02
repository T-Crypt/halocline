"""Create shorter dialogue and prose requests with the pack's tokenizer. Keep the structured fixture."""
from pathlib import Path
import json
import sys

sys.path.insert(0, str(Path.cwd()))
sys.path.insert(0, str(Path.cwd() / 'tools'))
from serve.engine.modelfile import ModelFile, tokenizer_files
from tokenizer import Tokenizer


def make(pack):
    parts = tokenizer_files(ModelFile(str(pack)))
    vocab = json.loads(parts['vocab.json'])
    tok = Tokenizer(sorted(vocab, key=vocab.get), parts['merges.txt'].decode().split('\n'),
                    json.loads(parts['token_type.json']), pre=json.loads(parts['tokenizer.json'])['pre'])
    result = {'struct': Path('data/bench/struct.ids').read_bytes()}
    prompts = {'conv': 'A friend is starting to cook. Give three practical tips for making soup in about 80 words.',
               'prose': 'Explain why the sky turns red near sunset to a curious reader. Use about 120 words.'}
    for key, question in prompts.items():
        text = '<|im_start|>user\n' + question + '<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
        ids = tok.encode(text, parse_special=True)
        assert tok.decode(ids) == text
        result[key] = (','.join(map(str, ids)) + '\n').encode()
    return result


dense, sparse, dest = map(Path, sys.argv[1:])
fixtures = make(dense)
assert fixtures == make(sparse)
dest.mkdir()
for name, payload in fixtures.items():
    (dest / (name + '.ids')).write_bytes(payload)
