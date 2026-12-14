"""Attacks on this harness's own claims (v0.5). Most were written first and seen red on v0.4 (14 failing cases); the
large-folder, pipe and rollback-time cases were written with their fixes and are shown to fail without them by
tests/mutations.py.

Run: <venv>/bin/python -m pytest -q tests/test_attacks.py
"""
import asyncio
import json
import os
import sys
import time
from pathlib import Path

import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
for key in ('HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','http_proxy','https_proxy','all_proxy'):
    os.environ.pop(key, None)
import checks
import serve
from test_checks import Session
from test_security import AgentSession, Fake, Worker, review


def run(x):
    return asyncio.run(x)


# ---- claim: what a reviewer changes is put back

def test_many_scratch_files_do_not_block_the_restore(tmp_path):
    """A reviewer's script leaves 600 files in the working folder (an unpacked archive, caches). The listing is then
    over its limit; the captured files must still come back and the strays must still go."""
    p = tmp_path/'a.json'; p.write_text('{"a":1}'); s = Session(str(tmp_path))
    snap = run(checks.snapshot(s, [str(tmp_path)]))
    (tmp_path/'junk').mkdir()
    for n in range(600): (tmp_path/'junk'/f'{n}.tmp').write_text('x')
    p.write_text('PWNED')
    assert run(checks.restore(s, snap))
    assert p.read_text() == '{"a":1}' and not list((tmp_path/'junk').glob('*.tmp'))


def test_a_folder_put_where_a_file_was_is_cleared(tmp_path):
    p = tmp_path/'a.json'; p.write_text('{"a":1}'); s = Session(str(tmp_path))
    snap = run(checks.snapshot(s, [str(p)]))
    p.unlink(); p.mkdir(); (p/'inner.txt').write_text('x'); (p/'deep').mkdir(); (p/'deep'/'y.txt').write_text('y')
    assert run(checks.restore(s, snap)) and p.is_file() and p.read_text() == '{"a":1}'


def test_mode_only_change_hard_link_and_empty_file(tmp_path):
    a = tmp_path/'run.sh'; a.write_text('#!/bin/sh\n'); os.chmod(a, 0o755)
    b = tmp_path/'b.csv'; b.write_text('x\n'); e = tmp_path/'empty.txt'; e.write_bytes(b'')
    s = Session(str(tmp_path)); snap = run(checks.snapshot(s, [str(tmp_path)]))
    os.chmod(a, 0o600); os.link(b, tmp_path/'b_link.csv'); e.write_text('no longer empty')
    diff = run(checks.changed(s, snap))
    assert str(a) in diff['modified'] and str(e) in diff['modified'], diff
    assert run(checks.restore(s, snap))
    assert (os.stat(a).st_mode & 0o777) == 0o755 and e.read_bytes() == b'' and b.read_text() == 'x\n'
    assert os.stat(b).st_nlink == 1 and not (tmp_path/'b_link.csv').exists()


def test_awkward_file_names_survive(tmp_path):
    names = ["with space.csv", "quote'and\"double.txt", "üñí-图纸.dxf", "new\nline.txt", "$(touch pwned).txt", "-rf.txt"]
    for n in names: (tmp_path/n).write_text('v1 ' + n)
    s = Session(str(tmp_path)); snap = run(checks.snapshot(s, [str(tmp_path)]))
    assert snap is not None and len(snap.files) == len(names)
    for n in names: (tmp_path/n).write_text('changed')
    assert run(checks.restore(s, snap))
    assert all((tmp_path/n).read_text() == 'v1 ' + n for n in names) and not (tmp_path/'pwned').exists()


def test_the_harness_own_scratch_under_a_watched_folder_is_not_removed_as_a_stray(tmp_path, monkeypatch):
    """A task that names /tmp-like scratch space as a path: the harness's own copies there must not count as created."""
    monkeypatch.setattr(checks, 'SCRATCH', str(tmp_path/'scratch'))
    monkeypatch.setattr(checks, 'READ_MAX_BYTES', 100)   # force the in-container copy for the big file
    big = tmp_path/'big.bin'; big.write_bytes(os.urandom(5000)); original = big.read_bytes()
    s = Session(str(tmp_path)); snap = run(checks.snapshot(s, [str(tmp_path)]))
    assert snap.files[str(big)]['backup'].startswith(str(tmp_path/'scratch'))
    assert run(checks.changed(s, snap)) == {'modified': [], 'deleted': [], 'created': []}
    big.write_bytes(b'broken')
    assert run(checks.restore(s, snap)) and big.read_bytes() == original


# ---- claim: the wide snapshot is cheap to refuse

def test_a_large_working_folder_is_refused_before_it_is_hashed(tmp_path):
    for n in range(8):
        with open(tmp_path/f'input{n}.bin', 'wb') as f: f.truncate(1024 ** 3)   # sparse: 8 GB to hash
    s = Session(str(tmp_path)); start = time.monotonic()
    assert run(checks.snapshot(s, [str(tmp_path)], backups=False)) is None
    assert time.monotonic() - start < 3.0, time.monotonic() - start


# ---- claim: a verdict is read as the reviewer meant it

@pytest.mark.parametrize('verdict', ['**PASS**', 'PASS.', 'Pass', '`PASS`', 'PASS\n', 'Verdict: PASS', 'PASS — every limit holds.',
                                     'I recomputed every limit from the source files.\n\nPASS', '## Result\n\n**PASS**'])
def test_a_decorated_pass_is_not_sent_back_as_a_gap(tmp_path, monkeypatch, verdict):
    (tmp_path/'a.json').write_text('{"a":1}'); w = Worker()
    s, result = review(tmp_path, monkeypatch, [(verdict, 1, None)], w)
    assert w.resumed == 0 and result == 'original', s.logs


@pytest.mark.parametrize('answer,expect', [
    ('The fix broke the breaker rating.\n\nVerdict: REVERT', 'REVERT'), ('**Verdict:** REVERT.', 'REVERT'),
    ('Final answer — REVERT', 'REVERT'), ('REVERT\n', 'REVERT'), ('- REVERT', 'REVERT'),
    ('Verdict: KEEP', 'KEEP'), ('**KEEP**', 'KEEP'),
    ('I would not REVERT here.\nKEEP', 'KEEP'), ('REVERT\n\nThe breaker is now undersized.', 'REVERT'), ('KEEP\nAll gaps are closed.', 'KEEP'),
    ('KEEP the fix.\nOn reflection the clearance is now violated: REVERT', 'REVERT'), ('KEEP or REVERT? Unsure.', ''), ('Do not keep the reverted file.', ''), ('', ''),
])
def test_keep_and_revert_are_read_through_formatting(answer, expect):
    assert serve.last_word(answer) == expect


def test_a_formatted_revert_rolls_the_fix_back(tmp_path, monkeypatch):
    p = tmp_path/'a.json'; p.write_text('{"a":1}')
    w = Worker(lambda: p.write_text('{"a":2}'))
    s, result = review(tmp_path, monkeypatch, [('1. wrong a', 1, None), ('The limit is now exceeded.\n\n**Verdict: REVERT**', 1, None)], w)
    assert result == 'original' and p.read_text() == '{"a":1}', s.logs


@pytest.mark.parametrize('verdict', ['1. report.json: total is 41, should be 42.\n2. The archive is missing.',
                                     '1. cable C3 exceeds its ampacity.\n\nEverything else would PASS',
                                     '1. total is wrong\nPASS'])
def test_a_list_of_gaps_is_still_sent_back(tmp_path, monkeypatch, verdict):
    p = tmp_path/'a.json'; p.write_text('{"a":1}'); w = Worker(lambda: p.write_text('{"a":2}'))
    s, result = review(tmp_path, monkeypatch, [(verdict, 1, None), ('KEEP', 1, None)], w)
    assert w.resumed == 1 and result == 'fixed', s.logs


def test_a_pipe_or_socket_left_behind_is_removed(tmp_path):
    p = tmp_path/'a.json'; p.write_text('{"a":1}'); s = Session(str(tmp_path))
    snap = run(checks.snapshot(s, [str(tmp_path)]))
    os.mkfifo(tmp_path/'pipe'); p.write_text('x')
    assert run(checks.restore(s, snap)) and not (tmp_path/'pipe').exists() and p.read_text() == '{"a":1}'


def test_the_fix_round_leaves_time_for_a_rollback(tmp_path, monkeypatch):
    """The worker must stop ROLLBACK_RESERVE_SEC earlier in the fix round; with less than that plus FIX_MIN_SEC left,
    no fix round starts."""
    p = tmp_path/'a.json'; p.write_text('{"a":1}'); seen = []
    class Timed(Worker):
        finish_margin = 60
        async def resume(self, text):
            seen.append(self.finish_margin); return await super().resume(text)
    w = Timed(lambda: p.write_text('{"a":2}'))
    s, result = review(tmp_path, monkeypatch, [('1. wrong a', 1, None), ('KEEP', 1, None)], w)
    assert seen == [60 + serve.ROLLBACK_RESERVE_SEC] and w.finish_margin == 60 and result == 'fixed'
    class Short(AgentSession):
        def time_left(self): return serve.FIX_MIN_SEC + serve.ROLLBACK_RESERVE_SEC - 1
    monkeypatch.setattr(sys.modules['test_security'], 'AgentSession', Short)
    monkeypatch.setattr(serve, 'REVIEW_MIN_SEC', 1)
    p.write_text('{"a":1}'); w = Timed()
    s, result = review(tmp_path, monkeypatch, [('1. wrong a', 1, None)], w)
    assert w.resumed == 0 and result == 'original' and 'fix: NOT RUN' in s.log_text()


@pytest.mark.parametrize("heading", ["Verification notes", "PASS on the first subtotal", "UNKNOWN scope"])
def test_numbered_gap_survives_header_and_trailing_pass(tmp_path, monkeypatch, heading):
    p = tmp_path / "a.json"
    p.write_text('{"a":1}')
    w = Worker(lambda: p.write_text('{"a":2}'))
    verdict = heading + "\n1. total is 1, required 2.\nPASS"
    s, result = review(tmp_path, monkeypatch, [(verdict, 1, None), ("KEEP", 1, None)], w)
    assert w.resumed == 1 and result == "fixed" and p.read_text() == '{"a":2}', s.logs


@pytest.mark.parametrize("line", ["1234.56 matches the invoice total.", "3.5 MB file opens and has 12 pages.",
                                  "2026.12 report is present."])
def test_line_opening_with_a_decimal_is_not_a_finding(tmp_path, monkeypatch, line):
    """A reviewer that reasons about a value and then says PASS did pass: no fix round, files untouched."""
    p = tmp_path / "a.json"
    p.write_text('{"a":1}')
    w = Worker(lambda: p.write_text('{"a":2}'))
    verdict = "Checked the deliverable.\n" + line + "\nPASS"
    assert serve.is_pass(verdict) and not serve.has_numbered_gaps(verdict)
    s, result = review(tmp_path, monkeypatch, [(verdict, 1, None)], w)
    assert w.resumed == 0 and result == "original" and p.read_text() == '{"a":1}', s.logs


@pytest.mark.parametrize("item", ["1. total is 1, required 2.", "1) total is 1, required 2.", "1.total is 1, required 2.",
                                  "12. total is 1, required 2."])
def test_list_item_forms_still_count_as_findings(item):
    assert serve.has_numbered_gaps("Notes\n" + item + "\nPASS") and not serve.is_pass("Notes\n" + item + "\nPASS")


def test_fix_exception_restores_worker_margin(tmp_path, monkeypatch):
    p = tmp_path / "a.json"
    p.write_text('{"a":1}')

    def broken_fix():
        p.write_text('{"a":9}')
        raise RuntimeError("synthetic interruption")

    worker = Worker(broken_fix)
    worker.finish_margin = 47
    s, result = review(tmp_path, monkeypatch, [("1. wrong total", 1, None)], worker)
    assert worker.finish_margin == 47
    assert result == "original" and p.read_text() == '{"a":1}', s.logs
