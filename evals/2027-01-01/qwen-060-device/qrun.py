"""Use one fixed sparse cache budget in all Qwen fixtures. Resolve paths from the PR root."""
from pathlib import Path
import runpy
import sys


def prepare(name):
    root = Path('evals/2026-12-29')
    script = {'case': root / 'qwen-scheduling/cases.py', 'solo': root / 'packed-review/solo.py',
              'serial': Path(__file__).with_name('serial.py'), 'packed': root / 'packed-review/packed.py'}[name]
    main = runpy.run_path(str(script))['main']
    original = main.__globals__['arguments']

    def arguments(*args):
        flags = original(*args)
        if '--expert-cache' in flags:
            i = flags.index('--expert-cache') + 1
            assert flags[i] == '6000'
            flags[i] = '5600'
        return flags

    main.__globals__['arguments'] = arguments
    return main, arguments


if __name__ == '__main__':
    assert __debug__
    function = sys.argv.pop(1)
    main, _ = prepare(function)
    sys.exit(main(*sys.argv[1:]) if function == 'serial' else main())
