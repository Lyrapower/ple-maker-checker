"""Mutation check: each change below must make at least one test fail. Works on throwaway copies of this folder.

Run: <venv>/bin/python tests/mutations.py   (about 3 minutes)
"""
import shutil, subprocess, sys, tempfile
from pathlib import Path
SRC = Path(__file__).resolve().parents[1]; PY = sys.executable
MUTATIONS = [
 ("reviewer's changes are not put back", "serve.py",
  "        intact = await checks.restore(session, snap)\n        await session.log(\n            \"reviewer changed", "        intact = True\n        await session.log(\n            \"reviewer changed"),
 ("rollback does not restore", "serve.py", "    restored = await checks.restore(session, snap)\n    await session.log(\n        f\"fix: REVERTED", "    restored = True\n    await session.log(\n        f\"fix: REVERTED"),
 ("a status label is appended to the answer", "serve.py", "  await session.log(f\"review: {verdict[:300]}\")\n  if not intact:", "  await session.log(f\"review: {verdict[:300]}\")\n  summary = summary + \"\\n[Review: NOT YET ACCEPTED]\"\n  if not intact:"),
 ("odd usage raises", "serve.py", "    cached = min(cached, prompt)\n", "    if cached > prompt: raise ValueError('invalid provider usage')\n"),
 ("calls of a stopped turn run", "serve.py", "if reply.calls and reply.finish not in {\"stop\", \"tool_calls\", \"length\", \"function_call\"}:", "if False:"),
 ("created files survive a restore", "checks.py", "    while diff[\"created\"]:  # 200 names a round; a reviewer's script may have left thousands\n", "    while False:\n"),
 ("in-container copy is not checked before use", "checks.py", "        if kept[\"files\"].get(entry[\"backup\"], {}).get(\"sha256\") != entry[\"sha256\"]:\n          return False\n", ""),
 ("REVERT is ignored", "serve.py", "  if last_word(answer) == \"REVERT\" and verifier.successful_reads:", "  if False:"),
 ("any open gap reverts the fix (v0.3 rule)", "serve.py", "  if last_word(answer) == \"REVERT\" and verifier.successful_reads:", "  if last_word(answer) != \"KEEP\" or not verifier.successful_reads:"),
 ("reviewer keeps a shell without a snapshot", "serve.py", "tools=REVIEW_TOOLS if snap is not None else READ_ONLY_TOOLS,", "tools=REVIEW_TOOLS,"),
 ("fix runs without a snapshot", "serve.py", "  if snap is None:\n    await session.log(\"fix: BLOCKED (no complete snapshot to return to); gaps remain\")\n    return summary\n", ""),
 ("tool allowlist is not enforced", "serve.py", "    if name not in allowed:\n      return \"error: TOOL_NOT_AUTHORIZED\"\n", ""),
 ("links are followed on restore", "safe_files.py", "            nxt = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)", "            nxt = os.open(part, os.O_RDONLY | os.O_DIRECTORY, dir_fd=fd)"),
 ("a too-large folder is hashed before it is refused", "checks.py", "      request[\"limit_bytes\"] = SNAPSHOT_MAX_BYTES  # refuse a folder too large to hold before hashing any of it\n", "      pass\n"),
 ("strays are removed one page only", "checks.py", "    while diff[\"created\"]:  # 200 names a round; a reviewer's script may have left thousands\n      rounds += 1", "    while diff[\"created\"] and rounds == 0:\n      rounds += 1"),
 ("only the bare word PASS is a pass", "serve.py", "  if is_pass(verdict):", "  if verdict == \"PASS\":"),
 ("only the last line may carry KEEP or REVERT", "serve.py", "  for scope in (lines[-1:], lines):", "  for scope in (lines[-1:],):"),
 ("the harness's own copies count as strays", "checks.py", "\"known\": known, \"skip\": [SCRATCH]}", "\"known\": known, \"skip\": []}"),
 ("a folder in a file's place blocks the restore", "safe_files.py", "            elif stat.S_ISDIR(st.st_mode):\n                # A folder standing", "            elif False:\n                # A folder standing"),
 ("pipes are not removed", "safe_files.py", "            if not stat.S_ISDIR(st.st_mode):\n                os.unlink(name, dir_fd=p)\n                removed.append(path)", "            if stat.S_ISREG(st.st_mode) or stat.S_ISLNK(st.st_mode):\n                os.unlink(name, dir_fd=p)\n                removed.append(path)"),
 ("the fix round keeps no time for a rollback", "serve.py", "  worker.finish_margin = margin + ROLLBACK_RESERVE_SEC  # the fix round stops this much earlier", "  worker.finish_margin = margin"),
 ("tool arguments are logged", "serve.py", "\", \".join(f\"{k}: {len(str(v))} chars\" for k, v in sorted(args.items()))[:200]", "json.dumps(args)[:400]"),
]
killed = 0
for name, file, old, new in MUTATIONS:
    d = Path(tempfile.mkdtemp(prefix="mc_mut_")); shutil.copytree(SRC, d / "h", ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache", ".venv", "evidence"))
    f = d / "h" / file; text = f.read_text()
    assert text.count(old) == 1, (name, text.count(old))
    f.write_text(text.replace(old, new))
    unit = subprocess.run([PY, "-B", "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", "tests/test_checks.py", "tests/test_security.py", "tests/test_attacks.py"], cwd=d / "h", capture_output=True, text=True)
    failed = [l for l in unit.stdout.splitlines() if l.startswith("FAILED")]
    where = "unit: " + failed[0][7:90] if failed else ""
    if not failed:
        e2e = subprocess.run([PY, "-u", "-B", "tests/e2e.py"], cwd=d / "h", capture_output=True, text=True)
        bad = [l for l in e2e.stdout.splitlines() if l.startswith("FAIL")]
        where = "e2e: " + bad[0][5:90] if bad else ""
    killed += bool(where)
    print(("caught  " if where else "MISSED  ") + name + (" -> " + where if where else ""), flush=True)
    shutil.rmtree(d)
print(f"{killed} of {len(MUTATIONS)} mutations caught")
sys.exit(0 if killed == len(MUTATIONS) else 1)
