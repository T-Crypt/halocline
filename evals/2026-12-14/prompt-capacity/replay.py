"""Run the same wire assertions against an unmodified base and the candidate, in separate interpreters."""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import subprocess
import sys
import unittest


ROOT = Path(__file__).resolve().parents[3]
BASE = '4fdc1a95a4178218e38a416318157bb71f43d1f8'
CASES = {
    'test_parallel': ('ParallelService', [
        'test_pmatch_and_admission_receive_the_same_flexible_allowance',
        'test_a_flexible_prompt_settles_its_cap_with_the_engine_in_a_solo_slot_run',
        'test_batch_keeps_the_full_request_separate_from_a_short_pass',
    ]),
    'test_text_prompt': ('TextPrompt', [
        'test_split_prompt_reports_pass_and_request_separately',
        'test_short_pass_does_not_hide_strict_overflow_from_priming',
    ]),
}


def check(tree):
    sys.path.insert(0, str(tree))
    import serve.engine.process as engine
    assert Path(engine.__file__).resolve() == tree / 'serve/engine/process.py'
    for name, (group, methods) in CASES.items():
        spec = spec_from_file_location('serve.tests.' + name, ROOT / 'serve/tests' / (name + '.py'))
        module = module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        for method in methods:
            result = getattr(module, group)(method).run()
            if result.errors or result.skipped or result.testsRun != 1:
                raise RuntimeError(result.errors or result.skipped or method)
            print(method, 'FAIL' if result.failures else 'OK')
            for _, trace in result.failures:
                print(next(line for line in trace.splitlines() if line.startswith('AssertionError:')))
            assert bool(result.failures) == (tree != ROOT), method


if __name__ == '__main__':
    if len(sys.argv) != 2 or not __debug__:
        raise SystemExit('usage: python -B replay.py BASE_CHECKOUT')
    tree = Path(sys.argv[1]).resolve()
    if tree != ROOT:
        assert subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=tree, text=True).strip() == BASE
        assert not subprocess.check_output(['git', 'status', '--porcelain'], cwd=tree)
    print('candidate' if tree == ROOT else BASE, flush=True)
    check(tree)
    if tree != ROOT:
        sys.stdout.flush()
        subprocess.run([sys.executable, '-B', __file__, str(ROOT)], check=True)
