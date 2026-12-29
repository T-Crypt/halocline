import importlib.util
import sys
from pathlib import Path

spec = importlib.util.spec_from_file_location('coverage189', Path(sys.argv[1]))
driver = importlib.util.module_from_spec(spec)
spec.loader.exec_module(driver)
pack = dict(output_type='Q6_K', layers=48, experts=512, head_form='proxy')
info = dict(spec='8', slot0_solo='1', batch_slots='2', expert_slots='500')
log = '''halo generate: PLE on, table 1024 rows of data
halo generate: native head: Q6_K, 512 bytes
halo generate: --batch: 2 slot sessions on CUDA0
halo generate: --batch: slot 0 on CUDA0 is the solo session
halo generate: expert cache 500 slots, 1.20 GiB of VRAM; policy is
halo generate: pre-filled 500 of 500 slots from the profile
halo mtp: draft geometry: n_embd 2560
halo decode timing: 7 windows, avg T 3.00, per layer-window: CPU experts 4 (8 entries), VRAM hits 2, PCIe 1
halo serve: decode expert cache hit rate: 12% (12 hits / 100 lookups)
halo decode timing: 9 windows, avg T 2.00, per layer-window: CPU experts 5 (8 entries), VRAM hits 3, PCIe 1
halo serve: decode expert cache hit rate: 13% (13 hits / 100 lookups)
halo batch: slot 0 takes 19 tokens
halo batch: slot 1 takes 38 tokens
halo batch: 11 windows, avg 3.50 rows, per layer-window: CPU experts 4, VRAM hits 2, PCIe 1
halo batch spec: 1.82 tokens/window/slot (1.55 slots/window, 3.50 rows/window), drafts 14 accepted of 22
'''
proxy = 'halo verify: head proxy=1 logits=separate ple=1\n'
alias = 'halo verify: head proxy=0 logits=staging ple=1\n'


def check(marker, form='proxy', width='8', text=log):
    errors, _ = driver.check_log(marker + text, dict(info, spec=width), dict(pack, head_form=form), ['prose', 'conv'], 8)
    print(form, marker.splitlines(), errors, flush=True)
    return errors


assert not check(proxy)
assert check(''), 'accepted missing allocation evidence'
assert check(proxy * 2)
assert check(alias)
assert check(proxy.replace('ple=1', 'ple=0'))
assert check(proxy, width='1')
assert check(proxy, text=log.replace('avg T 3.00', 'avg T 1.00'))
