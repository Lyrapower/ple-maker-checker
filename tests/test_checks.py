"""Unit tests for checks.py. Run: python3 -B tests/test_checks.py (standard library only)."""
import asyncio
import json
import os
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import checks  # noqa: E402


class Session:
    """Runs exec requests with bash on this machine, as the task container would."""

    def __init__(self, workdir):
        self.workdir = workdir

    OUTPUT_CAP = 100_000  # docs/protocol.md: limits.max_output_bytes; the evaluator keeps the head and the tail
    READ_CAP = 10_000_000  # one read_file

    async def exec(self, command, timeout_sec=120):
        r = subprocess.run(["bash", "-c", command], cwd=self.workdir, capture_output=True, timeout=timeout_sec)
        out = r.stdout + r.stderr
        cut = len(out) > self.OUTPUT_CAP
        if cut:
            out = out[: self.OUTPUT_CAP // 2] + out[-self.OUTPUT_CAP // 2:]
        return {"exit_code": r.returncode, "output": out.decode("utf-8", "replace"), "truncated": cut, "timed_out": False}

    async def read_file(self, path):
        data = Path(path).read_bytes()
        if len(data) > self.READ_CAP:
            raise RuntimeError("over the 10 MB a read returns")
        return data

    async def write_file(self, path, data, append=False):
        data = data.encode() if isinstance(data, str) else bytes(data)
        with open(path, "ab" if append else "wb") as f:
            f.write(data)
        return os.path.getsize(path)


def test_paths_are_found_and_noise_is_not():
    text = """Size the cables per NEC 310.16 and/or the 2023 code (see https://example.org/a/b.pdf).
Write the schedule to /app/files/proj__seed0/output/cable_schedule.xlsx and the basis to `output/design_basis.md`.
Put drawings in /app/out/drawings/ . Use 480 V, 3/4 in conduit, kN/m loads, version 2.1/3. Inputs are in input/loads.csv.
Tools live in /usr/bin/python3. Summary goes in report.json."""
    got = checks.deliverable_paths(text, "/app")
    assert got == ["/app/files/proj__seed0/output/cable_schedule.xlsx", "/app/output/design_basis.md", "/app/out/drawings/",
                   "/app/input/loads.csv", "/app/report.json"], got


def test_paths_cap_and_no_parent_escape():
    text = " ".join(f"/app/out/f{i}.csv" for i in range(100)) + " ../../etc/passwd /app/../etc/shadow"
    got = checks.deliverable_paths(text, "/app")
    assert len(got) == checks.MAX_PATHS and all(p.startswith("/app/out/") for p in got)


def make(tmp):
    (tmp / "ok.json").write_text('{"a": 1}')
    (tmp / "bad.json").write_text('{"a": ')
    (tmp / "empty.csv").write_text("")
    (tmp / "ok.py").write_text("x = 1\n")
    (tmp / "bad.py").write_text("def (:\n")
    with zipfile.ZipFile(tmp / "ok.zip", "w") as z:
        z.writestr("a.txt", "hello")
    (tmp / "bad.zip").write_bytes(b"not a zip")
    with zipfile.ZipFile(tmp / "fake.xlsx", "w") as z:
        z.writestr("a.txt", "hello")
    (tmp / "ok.pdf").write_bytes(b"%PDF-1.7\n...")
    (tmp / "bad.pdf").write_bytes(b"hello")
    (tmp / "ok.ifc").write_text("ISO-10303-21;\nHEADER;\nENDSEC;\nEND-ISO-10303-21;\n")
    (tmp / "cut.ifc").write_text("ISO-10303-21;\nHEADER;\n")
    (tmp / "dir").mkdir(); (tmp / "dir" / "a.txt").write_text("x")
    (tmp / "emptydir").mkdir()


def test_preflight_tells_good_files_from_bad():
    tmp = Path(tempfile.mkdtemp(prefix="mc_checks_"))
    make(tmp)
    names = ["ok.json", "bad.json", "empty.csv", "ok.py", "bad.py", "ok.zip", "bad.zip", "fake.xlsx", "ok.pdf", "bad.pdf",
             "ok.ifc", "cut.ifc", "dir/", "emptydir/", "missing.txt"]
    state = asyncio.run(checks.preflight(Session(str(tmp)), [f"{tmp}/{n}" for n in names]))
    verdict = {n: state[f"{tmp}/{n}"]["ok"] for n in names}
    assert verdict == {"ok.json": True, "bad.json": False, "empty.csv": False, "ok.py": True, "bad.py": False, "ok.zip": True,
                       "bad.zip": False, "fake.xlsx": False, "ok.pdf": True, "bad.pdf": False, "ok.ifc": True, "cut.ifc": False,
                       "dir/": True, "emptydir/": False, "missing.txt": False}, verdict
    text = checks.report(state)
    assert f"{tmp}/missing.txt: missing" in text and "PROBLEM: not an Office file" in text and "directory, 1 file(s)" in text


def test_regression_snapshot_and_restore():
    tmp = Path(tempfile.mkdtemp(prefix="mc_checks_"))
    (tmp / "a.json").write_text('{"v": 1}'); (tmp / "d").mkdir(); (tmp / "d" / "x.txt").write_text("keep")
    os.chmod(tmp / "d" / "x.txt", 0o640)
    s, paths = Session(str(tmp)), [f"{tmp}/a.json", f"{tmp}/d/", f"{tmp}/later.txt"]
    before = asyncio.run(checks.preflight(s, paths))
    snap = asyncio.run(checks.snapshot(s, paths))
    assert sorted(snap.files) == [f"{tmp}/a.json", f"{tmp}/d/x.txt"] and snap.held() == 12, snap
    assert asyncio.run(checks.changed(s, snap)) == {"modified": [], "deleted": [], "created": []}
    (tmp / "a.json").write_text("{broken"); (tmp / "d" / "x.txt").unlink(); (tmp / "later.txt").write_text("new")
    after = asyncio.run(checks.preflight(s, paths))
    assert checks.regressions(before, after) == [f"{tmp}/a.json", f"{tmp}/d/"], checks.regressions(before, after)
    (tmp / "d" / "extra.txt").write_text("stray")
    diff = asyncio.run(checks.changed(s, snap))
    assert diff == {"modified": [f"{tmp}/a.json"], "deleted": [f"{tmp}/d/x.txt"],
                    "created": [f"{tmp}/d/extra.txt", f"{tmp}/later.txt"]}, diff
    assert asyncio.run(checks.restore(s, snap))
    assert json.loads((tmp / "a.json").read_text()) == {"v": 1} and (tmp / "d" / "x.txt").read_text() == "keep"
    assert (os.stat(tmp / "d" / "x.txt").st_mode & 0o777) == 0o640
    assert not (tmp / "later.txt").exists() and not (tmp / "d" / "extra.txt").exists()  # created since: removed
    # a file that was missing before and exists now is not a regression; a missing second look is one
    assert checks.regressions(before, {}) == [f"{tmp}/a.json", f"{tmp}/d/"] and checks.regressions({}, after) == []
    assert not asyncio.run(checks.restore(s, None))


def test_snapshot_sizes_under_the_protocol_limits():
    """60 KB, 300 KB and 2 MB travel through read_file/write_file; 11 MB is copied inside the container."""
    for size in (60_000, 300_000, 2_000_000, 11_000_000):
        tmp = Path(tempfile.mkdtemp(prefix="mc_checks_"))
        f = tmp / "out" / "model.ifc"; f.parent.mkdir(); original = os.urandom(size); f.write_bytes(original)
        s = Session(str(tmp))
        snap = asyncio.run(checks.snapshot(s, [str(f)]))
        assert snap is not None, size
        entry = snap.files[str(f)]
        assert (entry["data"] is None) == (size > Session.READ_CAP) and (entry["backup"] is None) == (size <= Session.READ_CAP)
        f.write_bytes(b"broken")
        assert asyncio.run(checks.restore(s, snap)), size
        assert f.read_bytes() == original, size
        f.unlink(); f.parent.rmdir()  # the whole folder gone
        assert asyncio.run(checks.restore(s, snap)) and f.read_bytes() == original, size
        if entry["backup"]:  # an altered in-container copy must not come back as the original
            Path(entry["backup"]).write_bytes(b"tampered"); f.write_bytes(b"broken again")
            assert not asyncio.run(checks.restore(s, snap)) and f.read_bytes() != b"tampered"
            import shutil; shutil.rmtree(Path(entry["backup"]).parent)
        # without in-container copies allowed, a file over one read is a refusal, not a partial snapshot
        f.write_bytes(original)
        wide = asyncio.run(checks.snapshot(s, [str(f)], backups=False))
        assert (wide is None) == (size > Session.READ_CAP)


def test_snapshot_refuses_what_it_cannot_capture_whole():
    tmp = Path(tempfile.mkdtemp(prefix="mc_checks_"))
    (tmp / "many").mkdir()
    for n in range(251):
        (tmp / "many" / f"{n}.txt").write_text("x")
    s = Session(str(tmp))
    assert asyncio.run(checks.snapshot(s, [f"{tmp}/many/"])) is None
    assert asyncio.run(checks.snapshot(s, [])) is None
    class Dead:
        async def exec(self, *a, **k):
            return {"exit_code": 127, "output": "", "truncated": False, "timed_out": False}
    assert asyncio.run(checks.snapshot(Dead(), ["/x"])) is None


def test_missing_deliverable_is_a_valid_empty_snapshot():
    tmp = Path(tempfile.mkdtemp(prefix="mc_checks_"))
    s = Session(str(tmp))
    snap = asyncio.run(checks.snapshot(s, [f"{tmp}/out/report.json"]))
    assert snap is not None and snap.files == {}
    (tmp / "out").mkdir(); (tmp / "out" / "report.json").write_text("{}")
    assert asyncio.run(checks.changed(s, snap))["created"] == [f"{tmp}/out/report.json"]
    assert asyncio.run(checks.restore(s, snap)) and not (tmp / "out" / "report.json").exists()


def test_links_are_never_followed_after_the_first_look():
    tmp = Path(tempfile.mkdtemp(prefix="mc_checks_"))
    (tmp / "real").mkdir(); (tmp / "real" / "a.json").write_text('{"v": 1}')
    (tmp / "link").symlink_to(tmp / "real", target_is_directory=True)   # a linked parent that was there from the start
    (tmp / "victim").write_text("protected")
    s = Session(str(tmp))
    snap = asyncio.run(checks.snapshot(s, [f"{tmp}/link/a.json"]))
    real = f"{os.path.realpath(tmp)}/real/a.json"
    assert snap is not None and list(snap.files) == [real], snap
    # the file is swapped for a link to something else: the restore removes the link and never writes through it
    (tmp / "real" / "a.json").unlink(); (tmp / "real" / "a.json").symlink_to(tmp / "victim")
    assert asyncio.run(checks.restore(s, snap))
    assert not (tmp / "real" / "a.json").is_symlink() and json.loads((tmp / "real" / "a.json").read_text()) == {"v": 1}
    assert (tmp / "victim").read_text() == "protected"
    # a parent swapped for a link after the first look: refused
    (tmp / "elsewhere").mkdir(); (tmp / "real" / "a.json").unlink(); (tmp / "real").rmdir()
    (tmp / "real").symlink_to(tmp / "elsewhere", target_is_directory=True)
    assert not asyncio.run(checks.restore(s, snap)) and not list((tmp / "elsewhere").iterdir())
    # a link that is itself the deliverable is left out of the snapshot and reported
    (tmp / "l.json").symlink_to(tmp / "victim")
    snap = asyncio.run(checks.snapshot(s, [f"{tmp}/l.json"]))
    assert snap.files == {} and list(snap.unsafe.values()) == ["symlink"]


def test_probe_failure_is_no_data_not_a_finding():
    class Broken:
        async def exec(self, command, timeout_sec=120):
            return {"exit_code": 127, "output": "bash: python3: command not found", "truncated": False, "timed_out": False}
    assert asyncio.run(checks.preflight(Broken(), ["/app/x.json"])) == {}
    assert checks.report({}) == ""


if __name__ == "__main__":
    failed = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn(); print("ok  ", name)
            except Exception as exc:  # noqa: BLE001
                failed += 1; print("FAIL", name, "-", type(exc).__name__, str(exc)[:500])
    print(f"{'FAILED' if failed else 'passed'}: {failed} failure(s)")
    sys.exit(1 if failed else 0)
