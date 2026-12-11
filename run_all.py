"""Local tests only. No model credentials, Docker launch, deployment or cloud calls.

  python run_all.py            unit tests, attack tests, end-to-end scenarios (about 1 minute)
  python run_all.py --release  the same, then tests/mutations.py: every protection is broken on a throwaway copy and
                               a test must fail each time (about 5 minutes). A package leaves only after this passes;
                               the outputs are written to evidence/.
"""
import os
import subprocess
import sys
from pathlib import Path

root = Path(__file__).resolve().parent
env = {k: v for k, v in os.environ.items() if 'PROXY' not in k.upper()}
release = '--release' in sys.argv
steps = [('unit.txt', [sys.executable, '-B', '-m', 'pytest', '-q', '-p', 'no:cacheprovider', 'tests/test_checks.py',
                       'tests/test_readers.py', 'tests/test_security.py', 'tests/test_attacks.py']),
         ('e2e.txt', [sys.executable, '-u', '-B', 'tests/e2e.py'])]
if release:
    steps.append(('mutations.txt', [sys.executable, '-B', 'tests/mutations.py']))
for name, args in steps:
    result = subprocess.run(args, cwd=root, env=env, capture_output=True, text=True)
    text = result.stdout + result.stderr
    print(text.strip().splitlines()[-1] if text.strip() else '(no output)', flush=True)
    if release:
        (root / 'evidence').mkdir(exist_ok=True)
        (root / 'evidence' / name).write_text(text)
    if result.returncode:
        print(text[-3000:])
        sys.exit(result.returncode)
print(('RELEASE CHECKS PASSED' if release else 'LOCAL_TESTS_PASSED') + '; real model and official Docker kit: NOT RUN, NOT YET ACCEPTED')
