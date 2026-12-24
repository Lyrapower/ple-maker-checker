# Maker Checker

**An AI reviewer finds a bug. What if its fix makes things worse?**

A local harness for the PLE benchmark that snapshots the worker's deliverables, checks a repair against the original and can restore the saved files when the repair is rejected.

[![Snapshot, compare and restore on REVERT](docs/walkthrough.gif)](evidence/mutations.txt)

[Inspect the rollback tests](tests/test_security.py) · [See all 22 recorded mutations](evidence/mutations.txt)

| Scenario | What the harness tests |
| --- | --- |
| Reviewer edits a deliverable during a review | Restore the saved files. |
| Repair produces syntactically valid data with a wrong number | The second reviewer can reject the repair; restore the previous files. |
| Repair creates a missing deliverable | Keep the result when the review accepts it. |

**[Run the local tests](#run-the-tests)** · No model key or Docker required for the scripted local regression suite. The real-model score impact, official current kit run and isolation limits remain [not verified](#not-run).

The existing [December 13 local regression results](#local-regression-checks-python-31318-linux-x86-64-2026-12-13) report 111 unit checks and 18 scripted WebSocket scenarios. See the [recorded acceptance report](evidence/acceptance.json): **NOT_YET_ACCEPTED** for the full benchmark. This is evidence from the local harness, not a claim of benchmark score improvement.

## How it works

One model plays two parts:

1. **Worker**: the kit's agent loop (bash, file tools, the task's MCP tools) with readers for PDF, DXF and IFC files.
2. **Reviewer**: a new context with the task text, the worker's summary and a file check. It recomputes the hard
   limits and key numbers with code and answers `PASS` or a numbered list of gaps.
3. **One fix round**: the gaps go back to the worker, with its full tools.
4. **Second reviewer**: a new context that compares the fixed files with the files before the fix and answers `KEEP`
   or `REVERT`.

The harness keeps a snapshot of the deliverables outside the task container. That snapshot is what makes the rest
safe to allow: what a reviewer changes is put back, and a fix that made things worse is undone, files created by it
included.

An independent review of v0.2 found that its "read-only reviewer" and "rollback" were not enforced, and delivered
fixes (v0.3). v0.4 kept those fixes and adapted them to the conditions below. v0.5 is the result of attacking v0.4's
own claims: eight weaknesses found and closed (`tests/test_attacks.py`).

## Where this runs (read this before judging any choice here)

These are facts of the competition kit (google-research/ple at 5cf736f).

| Fact | Source | What follows from it |
|---|---|---|
| Each task runs in its own container with no network; the evaluator discards it afterwards. The worker has a full shell there by design. | `kit/README.md` | The container is the sandbox. What needs protecting inside it is the deliverables, not the container. |
| The harness runs in a different container and reaches the task only through `exec`, `read_file`, `write_file`, `http`. | `docs/protocol.md` | Libraries installed with the harness cannot be imported by commands in the task container. |
| One `exec` returns at most 100 KB of output; one read or write carries 10 MB; one argv string holds 128 KiB on Linux. | `docs/protocol.md` | File bytes cannot travel in command output or arguments. |
| The task message gives the instruction and the working folder. It does not list the deliverables. | `docs/protocol.md` | Deliverable paths are read from the task text; the whole working folder is watched when it is small. |
| Graded: every file created or changed under the task's deliverable paths, and `final_message`, which rubric graders read. | `docs/artifacts.md`, `docs/protocol.md` | A stray file left in an output folder is graded. Status words in the final message are read by the grader. |
| Score per item `0.4 p + 0.6 G O'`; `G` is 0 when any hard constraint fails. | `docs/rules.md` | A wrong hard limit caps the item at 0.4. Recomputing hard limits with code is the point of the review. |
| A crash, a protocol violation or the time limit is the task's outcome; files already written are still graded. | `docs/rules.md` | Nothing here may end a task on an internal error, and a rollback must not be cut off halfway. |
| The harness must not read graders, reference files or its own `artifacts/`, nor branch on a task's identity. | `docs/rules.md` | It reads the task text, the working folder and the paths the task names. Nothing else. |

**Status: local tests only. Real model, official Docker kit, MCP tasks: NOT RUN. NOT YET ACCEPTED.**

## What is enforced, and by what

| Rule | Enforced by |
|---|---|
| A reviewer cannot change the task's files | It has no write tool, and calls to tools it was not given are refused at dispatch. It may run code only while a snapshot is held; afterwards the watched paths are compared with the snapshot hash by hash and put back. Without a snapshot it gets no shell. |
| A fix round can be undone | The snapshot is taken before the first review and lives in the harness process. Bytes travel by the protocol's `read_file`/`write_file`; a file over 10 MB is copied inside the container and checked against a hash kept in the harness before it may replace anything. |
| No snapshot, no fix | If the deliverables cannot be captured whole (over 250 files, a file changing while read), gaps are not sent back. |
| Any number of stray files is cleaned up | The captured files are looked up by name; new files are listed and removed 200 at a time until none are left, pipes and sockets included. The harness's own copies under `/tmp/.mc_harness` are never counted. |
| A verdict is read through formatting | `**PASS**`, `Verdict: PASS` or a last line `PASS` after reasoning is a pass; `KEEP` and `REVERT` count in capitals, on the last line or, failing that, when the answer names only one. A numbered list of gaps is always sent back. |
| A rollback has time to finish | The fix round stops `ROLLBACK_RESERVE_SEC` (120 s) earlier than the worker normally would; with less than that plus `FIX_MIN_SEC` left, no fix round starts. |
| A fix is undone on evidence of harm | The fix round raised an error; or a file that passed the file check no longer does, or the check could not run; or the second reviewer read the files and answered `REVERT`. An incomplete second look does not undo a fix. |
| The answer the grader reads carries no status words | Every status (`review: PASS…`, `fix: REVERTED…`, `fix: BLOCKED…`) goes to the session log. `final_message` is the worker's summary. |
| Tool calls from a reply the endpoint stopped are not run | The model is told and may send them again; three such replies in a row end the run with what there is. |
| Odd usage numbers never end a task | They are clamped. |
| Parsers cannot hang or exhaust the harness | Each parse runs in a child process with a 60 s wall limit, 45 s CPU and 2 GiB address space; page ranges and image sizes are bounded. |
| Links are not followed | Paths are made canonical once, at the snapshot; every later access refuses a symlink in any component and refuses hard-linked files. |

The watched paths are the whole working folder when it is small enough to hold (250 files, 64 MB), otherwise the
paths the task names.

## Settings (`env` in `submission.yaml`)

| Name | Default | Meaning |
|---|---|---|
| `REVIEW` | `1` | `0` runs the worker alone (the ablation baseline) |
| `VERIFY_FIX` | `1` | `0` skips the second reviewer; the fix stays unless the file check shows a regression |
| `MAX_TASK_TOKENS` | `8000000` | weighted tokens per task (cached input counts a tenth); a soft limit, the wrap-up call can pass it |
| `REVIEW_SHARE` | `0.15` | share of the budget for the first review; the second gets half of that |
| `VISION` | `auto` | whether pages are shown as images (`auto`: model names starting with gemini or claude) |
| `HARNESS_BIND` | `0.0.0.0` in `submission.yaml` | the address the WebSocket server listens on; loopback when unset |

## Run the tests

Linux x86-64. No model key, no Docker.

```bash
uv venv .venv && uv pip install --python .venv/bin/python -r requirements-dev.txt
.venv/bin/python run_all.py            # about 1 minute
.venv/bin/python run_all.py --release  # adds the mutation check, about 5 minutes; writes evidence/
```

- `tests/test_checks.py`, `tests/test_readers.py`, `tests/test_security.py`: unit tests. The fake session applies the
  protocol's limits (100 KB of exec output, 10 MB a read).
- `tests/e2e.py`: starts the real `serve.py`, a stand-in evaluator over the WebSocket protocol (with the 100 KB exec
  output limit) and a scripted OpenAI-compatible model.
- `tests/test_attacks.py`: the attacks on v0.4's claims. Each fails without its fix: seen red on v0.4, or shown by a
  mutation in `evidence/mutations.txt`.
- `evidence/mutations.txt`: 22 deliberate breaks of the rules above, each caught by a test (`tests/mutations.py`).

## Local regression checks (Python 3.13.18, Linux x86-64, 2026-12-13)

- All 111 unit checks and 18 scripted WebSocket scenarios ran successfully. A line that opens with a decimal number
  ("3.5 MB", "1234.56 matches") no longer counts as a numbered finding. A numbered finding after a heading
  still requires review, even if the last line says `PASS`. A failed repair now restores the worker's time reserve.
- The official kit validation below is a historical result. The updated code has not run against that kit.

## Previous verification (Python 3.13.18, Linux x86-64, 2026-12-09)

- The previous revision ran 100 unit tests and 18 scripted transport scenarios.
- Snapshot and restore at 60 KB, 300 KB, 2 MB and 11 MB under the protocol's limits; deleted folders come back;
  files created since are removed; an altered in-container copy is refused.
- A reviewer that overwrites a deliverable, creates files and deletes an input through its shell: all put back.
- A fix round that creates a missing deliverable with a shell command is kept.
- A fix that breaks a file is undone by the file check; a fix that leaves valid JSON with a wrong number is undone by
  the second reviewer; a second reviewer that gives no verdict does not undo a fix.
- 600 stray files, a folder put where a file was, a mode-only change, a hard link, an emptied file, a leftover pipe,
  file names with spaces, quotes, newlines and shell syntax: all restored.
- A working folder holding 8 GB is refused for the wide snapshot in under 3 seconds, without being hashed.
- A task container without `python3`: the worker's files and answer stand; no reviewer shell, no fix round.
- `python -m kit validate` accepts the folder.

## NOT RUN

- A real model. Whether the review raises scores, and whether `VERIFY_FIX` earns its tokens, is unknown until the
  pilot compares `REVIEW=0`, `VERIFY_FIX=0` and the default on the same tasks.
- The official kit with Docker: the build (`install` on Python 3.12), `kit check`, a task container. In particular
  that the evaluator reaches the server with `HARNESS_BIND=0.0.0.0`, and that the task image has `python3` (the file
  check and the snapshot need it; without it there is no shell for reviewers and no fix round).
- Tasks with MCP servers. Images through each allowed model's endpoint.

## Limits

- A reviewer or the fix round could start a background process that changes files later. Nothing here looks for
  that. (The evaluator stops every process when the task ends, before it collects files.)
- A symlink that existed before the snapshot is known by name only: pointing it somewhere else is not detected.
- Two tasks served by one harness process at the same time: not tested.
- Empty folders created during a review or a rolled-back fix stay. The exporter copies files only.
- With a working folder too large to hold, only the paths named in the task are watched. A reviewer's change
  elsewhere in the folder is then not seen.
- The file check is structural: a PDF header or a parsable JSON says nothing about the engineering content.
- A reviewer is the same model in a new context. `PASS` is its opinion after reading, not an acceptance.
- The readers give text and pictures, not geometry: no clash detection, no 3D checks.
- Files over 10 MB cannot be given to the readers.
- A restore that fails leaves the files in an unknown state. The log says `BLOCKED_ROLLBACK`; the answer stays the
  worker's first summary.

## Licence

Apache-2.0, as the kit sample (`custom-openai`) this started from. `taskbridge.py` is the kit's file with one line
changed (the listen address).
