"""Checks on a task's files that cost no model tokens.

The harness does not know a task's deliverables, so it takes every path the task text names, looks at each one inside
the task container, and reports what it finds: missing, empty, or not a readable file of its type. The report goes to
the reviewer as a hint. It never decides anything alone, because a named path may be an input or an example.

The same look, taken before and after the fix round, shows whether a file that was fine has been broken; a missing
second look counts as broken.

A snapshot of the deliverables is kept by the harness, outside the task container: bytes come and go through the
protocol's read_file and write_file (10 MB a call), files too large for that are copied inside the container and
checked against a hash kept here. `changed` compares the container with the snapshot; `restore` puts every captured
file back, removes files created since, and checks the result hash by hash.

Nothing here reads graders, reference files or `artifacts/`: it reads the task text and the files in the task
container, as the model's own tools do.
"""

from __future__ import annotations

import base64
import json
import posixpath
import dataclasses
import hashlib
import re
import secrets
import shlex
from typing import Any
from pathlib import Path

MAX_PATHS = 40
SNAPSHOT_MAX_BYTES = 64 * 1024 * 1024  # held by the harness for one task
READ_MAX_BYTES = 10_000_000  # one read_file (docs/protocol.md); larger files are copied inside the container
BACKUP_MAX_BYTES = 2 * 1024 ** 3
SCRATCH = "/tmp/.mc_harness"  # the harness's own copies in the task container; never counted as the task's files

# A path-like token: absolute with at least two segments, or relative with a slash or a known extension.
_EXT = (
    "json|csv|txt|md|py|zip|xlsx|xlsm|docx|pptx|pdf|ifc|dxf|dwg|yaml|yml|xml|html|svg|png|jpg|step|stp|stl|obj|"
    "geojson|kml|tsv|log|ipynb|sql|toml|ini|tex"
)
_ABS = re.compile(r"(?<![\w./~-])(/(?:[\w.+@-]+/)+[\w.+@-]*)")
_REL = re.compile(r"(?<![\w./~-])((?:[\w.+@-]+/)+[\w.+@-]*|[\w+@-][\w.+@-]*\.(?:%s))(?![\w/-])" % _EXT)
_SKIP_ROOTS = ("/usr/", "/bin/", "/etc/", "/proc/", "/sys/", "/dev/", "/lib/", "/opt/", "/var/", "/root/")


def deliverable_paths(instruction: str, workdir: str) -> list[str]:
  """Absolute paths the task text names, in order of first mention, without duplicates or system paths."""
  text = re.sub(r"[a-zA-Z][a-zA-Z0-9+.-]*://\S+", " ", instruction)  # URLs are not paths
  found: list[str] = []
  for match in re.finditer(r"%s|%s" % (_ABS.pattern, _REL.pattern), text):
    token = (match.group(1) or match.group(2) or "").rstrip(".,;:)")
    if not token or token in (".", "..") or ".." in token.split("/"):
      continue
    if re.fullmatch(r"[\d./-]+", token):  # dates, fractions, version numbers
      continue
    if not token.startswith("/"):
      if "/" not in token and not re.search(r"\.(?:%s)$" % _EXT, token):
        continue
      if re.fullmatch(r"[A-Za-z]+/[A-Za-z]+", token) and not token.endswith("/"):
        continue  # "and/or", "kN/m", "input/output"
      token = posixpath.join(workdir, token)
    path = posixpath.normpath(token) + ("/" if token.endswith("/") else "")
    if path.startswith(_SKIP_ROOTS) or path.rstrip("/") in ("", workdir.rstrip("/")):
      continue
    if path not in found and path.rstrip("/") not in [p.rstrip("/") for p in found]:
      found.append(path)
    if len(found) >= MAX_PATHS:
      break
  return found


# Runs inside the task container. Prints one JSON object: path -> {exists, kind, size, files, ok, note}.
_PROBE = r'''
import json, os, sys, zipfile, base64, stat
import resource
resource.setrlimit(resource.RLIMIT_CPU, (10, 10))
resource.setrlimit(resource.RLIMIT_AS, (512 * 1024**2, 512 * 1024**2))
paths = json.loads(base64.b64decode(sys.argv[1]).decode())
out = {}
def look(p):
    r = {"exists": os.path.lexists(p), "kind": "", "size": 0, "files": 0, "ok": True, "note": ""}
    if not r["exists"]:
        r.update(ok=False, note="missing"); return r
    # A link standing where the deliverable belongs is not inspected. Linked parent folders are normal in images.
    if os.path.islink(p):
        r.update(ok=False, note="symlink not inspected"); return r
    st = os.lstat(p)
    if not stat.S_ISREG(st.st_mode) and not stat.S_ISDIR(st.st_mode):
        r.update(ok=False, note="special file not inspected"); return r
    if os.path.isdir(p):
        r["kind"] = "dir"
        for root, dirs, names in os.walk(p):
            for n in names:
                if os.path.islink(os.path.join(root, n)): r["note"] = "contains a symlink"; continue
                r["files"] += 1
                try: r["size"] += os.path.getsize(os.path.join(root, n))
                except OSError: pass
            if r["files"] > 20000:
                r["note"] = "more than 20000 files; not all counted"; break
        if r["files"] == 0: r.update(ok=False, note="empty directory")
        return r
    r["kind"] = "file"; r["size"] = os.path.getsize(p)
    if r["size"] > 256 * 1024**2:
        r["note"] = "large file; content not checked"; return r
    if r["size"] == 0:
        r.update(ok=False, note="empty file"); return r
    ext = os.path.splitext(p)[1].lower()
    try:
        if ext in (".zip", ".xlsx", ".xlsm", ".docx", ".pptx"):
            with zipfile.ZipFile(p) as z:
                info = z.infolist()
                if len(info) > 20000 or sum(i.file_size for i in info) > 1024**3:
                    raise ValueError("archive expansion budget exceeded")
                if any(i.file_size > 1024 * max(i.compress_size, 1) for i in info):
                    raise ValueError("archive compression ratio exceeded")
                bad = z.testzip()
                names = z.namelist()
            if bad: r.update(ok=False, note="corrupt member " + bad)
            elif not names: r.update(ok=False, note="empty archive")
            elif ext != ".zip" and "[Content_Types].xml" not in names:
                r.update(ok=False, note="not an Office file")
            r["files"] = len(names)
        elif ext in (".json", ".geojson"):
            json.load(open(p, encoding="utf-8-sig"))
        elif ext == ".py":
            compile(open(p, encoding="utf-8").read(), p, "exec")
        elif ext == ".pdf":
            head = open(p, "rb").read(5)
            if head != b"%PDF-": r.update(ok=False, note="no PDF header")
        elif ext == ".ifc":
            data = open(p, "rb").read()
            if not data.lstrip().startswith(b"ISO-10303-21"): r.update(ok=False, note="no ISO-10303-21 header")
            elif b"END-ISO-10303-21" not in data[-4096:]: r.update(ok=False, note="no END-ISO-10303-21 trailer")
        elif ext in (".csv", ".tsv", ".txt", ".md"):
            if not open(p, "rb").read(4096).strip(): r.update(ok=False, note="only whitespace")
    except Exception as e:
        r.update(ok=False, note=type(e).__name__ + ": " + str(e)[:120])
    return r
for p in paths:
    out[p] = look(p.rstrip("/") or "/")
print("MC_PROBE " + json.dumps(out))
'''


async def preflight(session: Any, paths: list[str]) -> dict[str, dict[str, Any]]:
  """What each path looks like in the task container now; {} when the probe could not run."""
  if not paths:
    return {}
  arg = base64.b64encode(json.dumps(paths).encode()).decode()
  command = "python3 - %s <<'MC_PROBE_EOF'\n%s\nMC_PROBE_EOF" % (shlex.quote(arg), _PROBE)
  try:
    result = await session.exec(command, timeout_sec=120)
  except Exception:  # pylint: disable=broad-exception-caught
    return {}
  if result.get("exit_code") != 0 or result.get("truncated") or result.get("timed_out"):
    return {}
  for line in str(result.get("output", "")).splitlines():
    if line.startswith("MC_PROBE "):
      try:
        state = json.loads(line[len("MC_PROBE "):])
        if not isinstance(state, dict) or set(state) != set(paths):
          return {}
        if any(not isinstance(v, dict) or type(v.get("ok")) is not bool or
               type(v.get("exists")) is not bool for v in state.values()):
          return {}
        return state
      except ValueError:
        return {}
  return {}


def report(state: dict[str, dict[str, Any]]) -> str:
  """One line per path for the reviewer."""
  lines = []
  for path, r in state.items():
    if not r.get("exists"):
      lines.append(f"- {path}: missing")
    elif r.get("kind") == "dir":
      lines.append(f"- {path}: directory, {r.get('files', 0)} file(s), {r.get('size', 0)} bytes" + _note(r))
    else:
      lines.append(f"- {path}: file, {r.get('size', 0)} bytes" + _note(r))
  return "\n".join(lines)


def _note(r: dict[str, Any]) -> str:
  return "" if r.get("ok") else f" - PROBLEM: {r.get('note')}"


def regressions(before: dict[str, dict[str, Any]], after: dict[str, dict[str, Any]]) -> list[str]:
  """Paths that were fine before and are not fine now. Missing after-state is a regression of every previously good path."""
  if not before:
    return []
  return [p for p, r in before.items() if r.get("ok") and not after.get(p, {}).get("ok")]


def _cancelled(exc: BaseException) -> bool:
  """The session's own cancellation must pass through every catch-all here."""
  return type(exc).__name__ in ("Cancelled", "CancelledError")


async def _safe(session: Any, request: dict, timeout_sec: int = 60) -> dict:
  """Runs one fixed operation of safe_files.py in the task container. Raises unless it completed in full."""
  payload = base64.b64encode(json.dumps(request).encode()).decode()
  if len(payload) > 100_000:  # one argv string holds 128 KiB on Linux
    raise ValueError("safe file request too large")
  helper = Path(__file__).with_name("safe_files.py").read_text()
  command = "python3 -I - %s <<'MC_SAFE_EOF'\n%s\nMC_SAFE_EOF" % (shlex.quote(payload), helper)
  result = await session.exec(command, timeout_sec=timeout_sec)
  if result.get("exit_code") != 0 or result.get("truncated") or result.get("timed_out"):
    raise ValueError("safe file operation failed or incomplete")
  lines = [x[8:] for x in str(result.get("output", "")).splitlines() if x.startswith("MC_SAFE ")]
  if len(lines) != 1:
    raise ValueError("safe file response missing")
  value = json.loads(lines[0])
  if not isinstance(value, dict):
    raise ValueError("invalid safe file response")
  return value


@dataclasses.dataclass
class Snapshot:
  """What the watched paths held at one moment. Lives in the harness; the task container cannot alter it."""

  roots: list[str]  # canonical watched paths, existing or not
  files: dict[str, dict[str, Any]]  # path -> {size, mode, sha256, data (bytes or None), backup (path or None)}
  unsafe: dict[str, str]  # symlinks and special files seen under the roots; never read, never restored

  def held(self) -> int:
    return sum(len(f["data"]) for f in self.files.values() if f["data"] is not None)


def _batches(items: list, size: int = 100):
  for i in range(0, len(items), size):
    yield items[i:i + size]


async def snapshot(session: Any, paths: list[str], backups: bool = True) -> Snapshot | None:
  """Captures every regular file at or under the paths. None when a complete capture is not possible.

  A path that does not exist yet is watched too: a file created there later counts as created. No files at all is a
  valid snapshot (the deliverables are missing), so a later restore removes what was created.
  """
  if not paths:
    return None
  try:
    request = {"op": "manifest", "paths": [p.rstrip("/") or "/" for p in paths], "resolve": True, "skip": [SCRATCH]}
    if not backups:
      request["limit_bytes"] = SNAPSHOT_MAX_BYTES  # refuse a folder too large to hold before hashing any of it
    listing = await _safe(session, request, timeout_sec=600)
    if listing.get("over"):
      return None
    files: dict[str, dict[str, Any]] = {}
    held, big = 0, []
    for path, item in listing["files"].items():
      entry = {"size": item["size"], "mode": item["mode"], "sha256": item["sha256"], "data": None, "backup": None}
      if item["size"] <= READ_MAX_BYTES and held + item["size"] <= SNAPSHOT_MAX_BYTES:
        data = await session.read_file(path)
        if hashlib.sha256(data).hexdigest() != item["sha256"]:
          return None  # the file is changing under us
        entry["data"], held = data, held + len(data)
      elif not backups:
        return None
      else:
        big.append(path)
      files[path] = entry
    if big:
      if sum(files[p]["size"] for p in big) > BACKUP_MAX_BYTES:
        return None
      folder = f"{SCRATCH}/backup_{secrets.token_hex(8)}"
      for n, path in enumerate(big):
        files[path]["backup"] = f"{folder}/{n}"
      for batch in _batches(big, 20):
        copied = await _safe(session, {"op": "copy", "pairs": [[p, files[p]["backup"]] for p in batch]}, timeout_sec=600)
        if any(copied["sha256"].get(files[p]["backup"]) != files[p]["sha256"] for p in batch):
          return None
    return Snapshot(roots=list(listing["roots"]), files=files, unsafe=dict(listing.get("unsafe") or {}))
  except Exception as exc:  # pylint: disable=broad-exception-caught
    if _cancelled(exc):
      raise
    return None


async def changed(session: Any, snap: Snapshot) -> dict[str, list[str]] | None:
  """What differs from the snapshot now: modified, deleted and created paths. None when that cannot be told.

  The captured files are looked up by name, so any number of new files beside them cannot hide a change. `created`
  holds at most 200 names at a time; `restore` asks again until none are left.
  """
  try:
    now: dict[str, Any] = {}
    for batch in _batches(list(snap.files), 100):
      listing = await _safe(session, {"op": "manifest", "paths": batch}, timeout_sec=600)
      now.update(listing["files"])
    known = list(snap.files) + list(snap.unsafe)
    extra = await _safe(session, {"op": "strays", "roots": snap.roots, "known": known, "skip": [SCRATCH]})
  except Exception as exc:  # pylint: disable=broad-exception-caught
    if _cancelled(exc):
      raise
    return None
  same = lambda a, b: (a["sha256"], a["mode"], a["size"]) == (b["sha256"], b["mode"], b["size"])
  return {
      "modified": [p for p, f in snap.files.items() if p in now and not same(f, now[p])],
      "deleted": [p for p in snap.files if p not in now],
      "created": list(extra["strays"]),
  }


async def restore(session: Any, snap: Snapshot | None) -> bool:
  """Returns the watched paths to the snapshot. True only when a fresh look then matches it hash by hash."""
  if snap is None:
    return False
  try:
    diff = await changed(session, snap)
    if diff is None:
      return False
    if not any(diff.values()):
      return True
    rounds = 0
    while diff["created"]:  # 200 names a round; a reviewer's script may have left thousands
      rounds += 1
      if rounds > 200:
        return False
      for batch in _batches(diff["created"]):
        removed = await _safe(session, {"op": "remove", "paths": batch})
        if not removed.get("removed"):
          return False  # nothing could be removed: do not loop on it
      diff = await changed(session, snap)
      if diff is None:
        return False
    todo = diff["modified"] + diff["deleted"]
    for batch in _batches(todo):
      await _safe(session, {"op": "prepare", "paths": batch})
    for path in todo:
      entry = snap.files[path]
      if entry["data"] is not None:
        await session.write_file(path, entry["data"])
      else:
        # The in-container copy is checked against the hash kept here before it may replace anything.
        kept = await _safe(session, {"op": "manifest", "paths": [entry["backup"]]}, timeout_sec=600)
        if kept["files"].get(entry["backup"], {}).get("sha256") != entry["sha256"]:
          return False
        copied = await _safe(session, {"op": "copy", "pairs": [[entry["backup"], path]]}, timeout_sec=600)
        if copied["sha256"].get(path) != entry["sha256"]:
          return False
    for batch in _batches(todo):
      await _safe(session, {"op": "chmod", "modes": {p: snap.files[p]["mode"] for p in batch}})
    after = await changed(session, snap)
    return after is not None and not any(after.values())
  except Exception as exc:  # pylint: disable=broad-exception-caught
    if _cancelled(exc):
      raise
    return False


async def export_before(session: Any, snap: Snapshot, paths: list[str], limit: int = 8 * 1024 * 1024) -> dict[str, str]:
  """Writes the snapshot's version of some files under /tmp so a reviewer can compare. Returns {path: copy path}."""
  out: dict[str, str] = {}
  folder, used = f"{SCRATCH}/before_{secrets.token_hex(8)}", 0
  try:
    for n, path in enumerate(paths):
      entry = snap.files.get(path)
      if not entry or entry["data"] is None or used + len(entry["data"]) > limit:
        continue
      target = f"{folder}/{n}_{path.rsplit('/', 1)[-1]}"
      await _safe(session, {"op": "prepare", "paths": [target]})
      await session.write_file(target, entry["data"])
      out[path], used = target, used + len(entry["data"])
  except Exception as exc:  # pylint: disable=broad-exception-caught
    if _cancelled(exc):
      raise
  return out
