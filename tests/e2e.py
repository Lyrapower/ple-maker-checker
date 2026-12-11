"""End-to-end tests without Docker: the real serve.py, a stand-in evaluator and a scripted model.

- The evaluator speaks the kit's WebSocket protocol (docs/protocol.md) and runs requests in a temp folder with bash.
- The model is a local OpenAI-compatible server that streams scripted replies.

Run: <venv>/bin/python tests/e2e.py     (needs the packages in requirements.txt)
"""
import asyncio
import base64
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import websockets

ROOT = Path(__file__).resolve().parents[1]
OWNED_DIRS = []


def free_port():
    s = socket.socket(); s.bind(("127.0.0.1", 0)); p = s.getsockname()[1]; s.close(); return p


# ---------------------------------------------------------------- scripted model

class Model:
    """Holds the policy for the running scenario and a record of every request."""
    policy = None
    requests = []
    prompt_tokens = 100
    usage = None  # a whole usage object to send instead, for odd-number cases


def sse(obj):
    return ("data: " + json.dumps(obj) + "\n\n").encode()


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"

    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        role = "reviewer" if body["messages"][0]["content"].startswith("You review") else "worker"
        if role == "reviewer" and "# What a first review found wrong" in str(body["messages"][1]["content"]):
            role = "second"
        images = sum(1 for m in body["messages"] if isinstance(m.get("content"), list)
                     for part in m["content"] if isinstance(part, dict) and part.get("type") == "image_url")
        tool_texts = [m["content"] for m in body["messages"] if m["role"] == "tool" and isinstance(m.get("content"), str)]
        Model.requests.append({"role": role, "tools": [t["function"]["name"] for t in body.get("tools") or []],
                               "tool_choice": body.get("tool_choice"), "n_messages": len(body["messages"]),
                               "images": images, "tool_texts": tool_texts})
        reply = Model.policy(role, body["messages"])
        if reply.get("status"):
            data = json.dumps({"error": {"message": "scripted failure", "type": "invalid_request_error"}}).encode()
            self.send_response(reply["status"]); self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data); return
        self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.end_headers()
        base = {"id": "c", "object": "chat.completion.chunk", "created": 0, "model": body["model"]}
        if reply.get("text"):
            self.wfile.write(sse({**base, "choices": [{"index": 0, "delta": {"role": "assistant", "content": reply["text"]}, "finish_reason": None}]}))
        for i, (name, args) in enumerate(reply.get("calls", [])):
            call = {"index": i, "id": f"call_{len(Model.requests)}_{i}", "type": "function",
                    "function": {"name": name, "arguments": json.dumps(args)}}
            self.wfile.write(sse({**base, "choices": [{"index": 0, "delta": {"role": "assistant", "tool_calls": [call]}, "finish_reason": None}]}))
        finish = reply.get("finish") or ("tool_calls" if reply.get("calls") else "stop")
        self.wfile.write(sse({**base, "choices": [{"index": 0, "delta": {}, "finish_reason": finish}]}))
        p = Model.prompt_tokens
        usage = Model.usage or {"prompt_tokens": p, "completion_tokens": 20, "total_tokens": p + 20}
        self.wfile.write(sse({**base, "choices": [], "usage": usage}))
        self.wfile.write(b"data: [DONE]\n\n")


def turns(messages, role="assistant"):
    return sum(1 for m in messages if m["role"] == role)


def last_user(messages):
    for m in reversed(messages):
        if m["role"] == "user":
            c = m["content"]
            return c if isinstance(c, str) else json.dumps(c)
    return ""


def fixing(messages):
    return any(m["role"] == "user" and "A reviewer checked" in str(m["content"]) for m in messages)


# ---------------------------------------------------------------- stand-in evaluator

async def evaluate(port, workdir, instruction, timeout_sec=3600, path=None):
    """Sends one task to the harness and serves its requests. Returns (final_message, logs, usage, requests)."""
    logs, usage, seen = [], [], []
    for _ in range(100):
        try:
            ws = await websockets.connect(f"ws://127.0.0.1:{port}", max_size=None, ping_interval=None)
            break
        except OSError:
            await asyncio.sleep(0.1)
    else:
        raise RuntimeError("the harness did not start")
    async with ws:
        await ws.send(json.dumps({"type": "task", "protocol": 1, "session": "t", "instruction": instruction, "workdir": workdir,
                                  "limits": {"agent_timeout_sec": timeout_sec, "exec_timeout_sec": 600, "max_output_bytes": 100000,
                                             "max_write_bytes": 10000000}, "mcp_servers": []}))
        while True:
            m = json.loads(await asyncio.wait_for(ws.recv(), 120))
            kind = m.get("type")
            seen.append(kind)
            if kind == "done":
                return m.get("final_message", ""), logs, usage, seen
            if kind == "error":
                raise RuntimeError("harness error: " + str(m.get("message")))
            if kind == "log":
                logs.append(m.get("text", "")); continue
            if kind == "usage":
                usage.append(m); continue
            reply = {"type": "result", "id": m["id"]}
            if kind == "exec":
                try:
                    r = subprocess.run(["/bin/bash", "-c", m["command"]], cwd=workdir, capture_output=True,
                                       timeout=m.get("timeout_sec") or 120,
                                       env={**os.environ, "PATH": path} if path else None)
                    out = r.stdout + r.stderr
                    cut = len(out) > 100000  # limits.max_output_bytes: the evaluator keeps the head and the tail
                    if cut:
                        out = out[:50000] + out[-50000:]
                    reply.update(exit_code=r.returncode, output=out.decode("utf-8", "replace"), truncated=cut, timed_out=False)
                except subprocess.TimeoutExpired:
                    reply.update(exit_code=124, output="", truncated=False, timed_out=True)
            elif kind == "read_file":
                p = Path(m["path"]) if os.path.isabs(m["path"]) else Path(workdir) / m["path"]
                if p.is_file():
                    data = p.read_bytes(); reply.update(ok=True, content_b64=base64.b64encode(data).decode(), size=len(data), truncated=False)
                else:
                    reply.update(ok=False, error="no such file")
            elif kind == "write_file":
                p = Path(m["path"]) if os.path.isabs(m["path"]) else Path(workdir) / m["path"]
                p.parent.mkdir(parents=True, exist_ok=True)
                with open(p, "ab" if m.get("append") else "wb") as f:
                    f.write(base64.b64decode(m["content_b64"]))
                reply.update(ok=True, size=p.stat().st_size)
            else:
                reply.update(ok=False, error="unknown request")
            await ws.send(json.dumps(reply))


def run_task(policy, instruction_for, env=None, prompt_tokens=100, usage=None, path=None):
    """Starts serve.py, runs one task in a fresh folder, and returns everything a test needs."""
    work = tempfile.mkdtemp(prefix="mc_e2e_")
    OWNED_DIRS.append(work)
    (Path(work) / "data.csv").write_text("item,value\na,10\nb,12\nc,20\n")
    import pymupdf
    doc = pymupdf.open(); page = doc.new_page(width=792, height=612)
    page.insert_text((72, 72), "SHEET E-100  FEEDER SCHEDULE  480 V"); doc.save(str(Path(work) / "plan.pdf"))
    Model.policy, Model.requests, Model.prompt_tokens, Model.usage = policy(work), [], prompt_tokens, usage
    port = free_port()
    environ = {k: v for k, v in os.environ.items() if "PROXY" not in k.upper()}
    environ.update(PORT=str(port), MODEL_NAME="gpt-oss-120b", OPENAI_BASE_URL=f"http://127.0.0.1:{MODEL_PORT}/v1",
                   OPENAI_API_KEY="not-a-key", NO_PROXY="127.0.0.1,localhost", PYTHONDONTWRITEBYTECODE="1", **(env or {}))
    proc = subprocess.Popen([sys.executable, str(ROOT / "serve.py")], env=environ, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        final, logs, usage, seen = asyncio.run(evaluate(port, work, instruction_for(work), path=path))
    finally:
        proc.terminate()
        try:
            out = proc.communicate(timeout=5)[0]
        except subprocess.TimeoutExpired:
            proc.kill(); out = proc.communicate()[0]
    return {"work": Path(work), "final": final, "logs": logs, "usage": usage, "seen": seen, "requests": list(Model.requests), "stderr": out}


# ---------------------------------------------------------------- scenarios

def task_report_and_zip(w):
    return (f"Read {w}/data.csv. Write the sum of the value column as JSON {{\"total\": <number>}} to {w}/out/report.json, "
            f"and put report.json in the archive {w}/out/pkg.zip.")


def task_report_only(w):
    return f"Read {w}/data.csv. Write the sum of the value column as JSON {{\"total\": <number>}} to {w}/out/report.json."


LABELS = ("NOT YET ACCEPTED", "BLOCKED", "MODEL_REVIEWED", "REVERTED", "[Review", "[Fix")


def clean(r):
    """The final message is what the grader reads: the worker's words only, never a status label."""
    assert not any(x in r["final"] for x in LABELS), r["final"]
    return r


def since_fix(messages):
    start = [i for i, m in enumerate(messages) if "A reviewer checked" in str(m["content"])][-1]
    return turns(messages[start:])


def wrong_then_fixed(w):
    """The worker's total is wrong; the reviewer recomputes it with code; the fix lands; a second reviewer keeps it."""
    def policy(role, messages):
        if role == "reviewer":
            if turns(messages) == 0:
                return {"calls": [("bash", {"command": f"python3 -c \"import csv,json;print('SUM',sum(int(r['value']) for r in csv.DictReader(open('{w}/data.csv'))), 'FILE', json.load(open('{w}/out/report.json'))['total'])\""})]}
            results = " ".join(m["content"] for m in messages if m["role"] == "tool")
            return {"text": "PASS" if "SUM 42 FILE 42" in results else "1. out/report.json: total is 41; the column sums to 42."}
        if role == "second":
            if turns(messages) == 0:
                return {"calls": [("read_file", {"path": f"{w}/out/report.json"})]}
            return {"text": "Gap 1 is fixed: the total is 42.\n\nKEEP"}
        if fixing(messages):
            return {"calls": [("write_file", {"path": f"{w}/out/report.json", "content": '{"total": 42}'})]} if since_fix(messages) == 0 else {"text": "Fixed: total is 42 in out/report.json."}
        if turns(messages) == 0:
            return {"calls": [("write_file", {"path": f"{w}/out/report.json", "content": '{"total": 41}'})]}
        return {"text": "Delivered out/report.json with total 41."}
    return policy


def right_then_broken(w):
    """Worker is right; reviewer raises a gap anyway; the fix round corrupts the file."""
    def policy(role, messages):
        if role == "reviewer":
            if turns(messages) == 0:
                return {"calls": [("read_file", {"path": f"{w}/out/report.json"})]}
            return {"text": "1. out/report.json: add the unit to the total."}
        if fixing(messages):
            return {"calls": [("write_file", {"path": f"{w}/out/report.json", "content": '{"total": 42, "unit": '}),
                              ("bash", {"command": f"echo scratch > {w}/out/notes.txt"})]} if since_fix(messages) == 0 else {"text": "Added the unit."}
        if turns(messages) == 0:
            return {"calls": [("write_file", {"path": f"{w}/out/report.json", "content": '{"total": 42}'})]}
        return {"text": "Delivered out/report.json with total 42."}
    return policy


def right_then_worse(w, second="The total was 42 and is now 40; the column sums to 42.\nREVERT"):
    """Worker is right; a wrong gap is raised; the fix leaves valid JSON with a wrong number. Only a reader can tell."""
    def policy(role, messages):
        if role == "reviewer":
            if turns(messages) == 0:
                return {"calls": [("read_file", {"path": f"{w}/out/report.json"})]}
            return {"text": "1. out/report.json: the total should exclude item c."}
        if role == "second":
            if turns(messages) == 0:
                return {"calls": [("bash", {"command": f"cat {w}/out/report.json; ls /tmp/.mc_harness/before_*/"})]}
            return {"text": second}
        if fixing(messages):
            return {"calls": [("write_file", {"path": f"{w}/out/report.json", "content": '{"total": 40}'})]} if since_fix(messages) == 0 else {"text": "Changed the total to 40."}
        if turns(messages) == 0:
            return {"calls": [("write_file", {"path": f"{w}/out/report.json", "content": '{"total": 42}'})]}
        return {"text": "Delivered out/report.json with total 42."}
    return policy


def forgot_the_archive(w):
    """The worker forgets a required deliverable; the fix round creates it with a shell command."""
    def policy(role, messages):
        if role == "reviewer":
            if turns(messages) == 0:
                return {"calls": [("bash", {"command": f"ls -la {w}/out"})]}
            return {"text": "1. out/pkg.zip is missing; the task requires report.json inside it."}
        if role == "second":
            if turns(messages) == 0:
                return {"calls": [("bash", {"command": f"python3 -c \"import zipfile;print(zipfile.ZipFile('{w}/out/pkg.zip').namelist())\""})]}
            return {"text": "Gap 1 is fixed.\nKEEP"}
        if fixing(messages):
            return {"calls": [("bash", {"command": f"cd {w}/out && python3 -c \"import zipfile;zipfile.ZipFile('pkg.zip','w').write('report.json')\""})]} if since_fix(messages) == 0 else {"text": "Added out/pkg.zip with report.json."}
        if turns(messages) == 0:
            return {"calls": [("write_file", {"path": f"{w}/out/report.json", "content": '{"total": 42}'})]}
        return {"text": "Delivered out/report.json with total 42."}
    return policy


def big_then_broken(w):
    """A 300 KB deliverable, larger than one exec reply may carry; the fix round truncates it."""
    make = f"python3 -c \"import json;json.dump({{'total':42,'rows':list(range(40000))}},open('{w}/out/report.json','w'))\""
    def policy(role, messages):
        if role == "reviewer":
            if turns(messages) == 0:
                return {"calls": [("bash", {"command": f"wc -c {w}/out/report.json"})]}
            return {"text": "1. out/report.json: add the unit to the total."}
        if fixing(messages):
            return {"calls": [("bash", {"command": f"head -c 150000 {w}/out/report.json > /tmp/cut && cp /tmp/cut {w}/out/report.json"})]} if since_fix(messages) == 0 else {"text": "Added the unit."}
        if turns(messages) == 0:
            return {"calls": [("bash", {"command": f"mkdir -p {w}/out && {make}"})]}
        return {"text": "Delivered the large out/report.json."}
    return policy


def right_and_passed(w):
    def policy(role, messages):
        if role == "reviewer":
            if turns(messages) == 0:
                return {"calls": [("read_file", {"path": f"{w}/out/report.json"})]}
            return {"text": "PASS"}
        if turns(messages) == 0:
            return {"calls": [("write_file", {"path": f"{w}/out/report.json", "content": '{"total": 42}'})]}
        return {"text": "Delivered out/report.json with total 42."}
    return policy


def reviewer_fails(w):
    def policy(role, messages):
        if role == "reviewer":
            return {"status": 400}
        if turns(messages) == 0:
            return {"calls": [("write_file", {"path": f"{w}/out/report.json", "content": '{"total": 42}'})]}
        return {"text": "Delivered out/report.json with total 42."}
    return policy


def never_stops(w):
    """Worker keeps calling tools until it is told to stop."""
    def policy(role, messages):
        if "Stop working now" in last_user(messages):
            return {"text": "Partial: nothing final was written."}
        return {"calls": [("bash", {"command": "echo still working"})]}
    return policy


def roles(r):
    return [q["role"] for q in r["requests"]]


def test_review_catches_and_fix_lands():
    r = clean(run_task(wrong_then_fixed, task_report_only))
    assert json.loads((r["work"] / "out/report.json").read_text()) == {"total": 42}, r["stderr"][-800:]
    assert roles(r) == ["worker"] * 2 + ["reviewer"] * 2 + ["worker"] * 2 + ["second"] * 2, roles(r)
    assert r["final"] == "Fixed: total is 42 in out/report.json.", r["final"]
    reviewer = [q for q in r["requests"] if q["role"] in ("reviewer", "second")]
    assert all(q["tools"] == ["bash", "read_file", "inspect_file"] for q in reviewer), reviewer
    assert any(l.startswith("review: 1.") for l in r["logs"]) and any("fix: KEPT (second reviewer: KEEP)" in l for l in r["logs"]), r["logs"]
    assert len(r["usage"]) == len(r["requests"])  # every model call was reported


def test_without_review_the_error_stays():
    """The same scripted worker with REVIEW=0: the wrong total is delivered. Shows the test above can fail."""
    r = run_task(wrong_then_fixed, task_report_only, env={"REVIEW": "0"})
    assert json.loads((r["work"] / "out/report.json").read_text()) == {"total": 41}
    assert not (r["work"] / "out/pkg.zip").exists()
    assert all(q["role"] == "worker" for q in r["requests"]) and r["final"].startswith("Delivered")


def test_fix_round_that_breaks_a_file_is_rolled_back():
    r = clean(run_task(right_then_broken, task_report_only))
    assert (r["work"] / "out/report.json").read_text() == '{"total": 42}', (r["work"] / "out/report.json").read_text()
    assert not (r["work"] / "out/notes.txt").exists()  # what the fix round created is gone too
    assert r["final"] == "Delivered out/report.json with total 42.", r["final"]
    assert any(l.startswith("fix: REVERTED (file checks") for l in r["logs"]), r["logs"]
    assert "second" not in roles(r)  # the file checks settled it; no second review was paid for


def test_fix_that_makes_a_number_worse_is_rolled_back_by_the_second_reviewer():
    r = clean(run_task(right_then_worse, task_report_only))
    assert json.loads((r["work"] / "out/report.json").read_text()) == {"total": 42}
    assert r["final"] == "Delivered out/report.json with total 42."
    assert any("fix: REVERTED (the second reviewer" in l for l in r["logs"]), r["logs"]
    second = [q for q in r["requests"] if q["role"] == "second"]
    assert any('{"total": 40}' in t and "0_report.json" in t for t in second[-1]["tool_texts"]), second[-1]["tool_texts"]


def test_second_review_without_a_verdict_keeps_the_fix():
    r = clean(run_task(lambda w: right_then_worse(w, second="I am not sure."), task_report_only))
    assert json.loads((r["work"] / "out/report.json").read_text()) == {"total": 40}
    assert any("fix: KEPT, NO USABLE SECOND VERDICT" in l for l in r["logs"]), r["logs"]


def test_verify_off_runs_no_second_review():
    r = clean(run_task(right_then_worse, task_report_only, env={"VERIFY_FIX": "0"}))
    assert "second" not in roles(r) and json.loads((r["work"] / "out/report.json").read_text()) == {"total": 40}
    assert any("fix: KEPT, NOT RE-REVIEWED" in l for l in r["logs"]), r["logs"]


def test_fix_round_can_create_a_missing_deliverable():
    import zipfile
    r = clean(run_task(forgot_the_archive, task_report_and_zip))
    assert zipfile.ZipFile(r["work"] / "out/pkg.zip").namelist() == ["report.json"], r["logs"]
    assert r["final"] == "Added out/pkg.zip with report.json."
    assert any("fix: KEPT (second reviewer: KEEP)" in l for l in r["logs"]), r["logs"]


def test_large_deliverable_is_rolled_back_under_the_exec_output_limit():
    r = clean(run_task(big_then_broken, task_report_only))
    data = json.loads((r["work"] / "out/report.json").read_text())
    assert data["total"] == 42 and len(data["rows"]) == 40000 and (r["work"] / "out/report.json").stat().st_size > 250000
    assert any(l.startswith("fix: REVERTED") for l in r["logs"]), r["logs"]
    assert any(l.startswith("snapshot: ") and "file(s)" in l for l in r["logs"]), r["logs"]


def test_pass_means_no_fix_round():
    r = clean(run_task(right_and_passed, task_report_only))
    assert r["final"] == "Delivered out/report.json with total 42."
    assert roles(r) == ["worker", "worker", "reviewer", "reviewer"]
    assert any("review: PASS by the model after 1 read(s)" in l for l in r["logs"]), r["logs"]


def test_failed_review_keeps_the_workers_result():
    r = clean(run_task(reviewer_fails, task_report_only))
    assert r["final"] == "Delivered out/report.json with total 42.", (r["final"], r["logs"])
    assert json.loads((r["work"] / "out/report.json").read_text()) == {"total": 42}
    assert any(l.startswith("review skipped") for l in r["logs"]), r["logs"]


def reads_the_drawing(w):
    def policy(role, messages):
        if role == "reviewer":
            if turns(messages) == 0:
                return {"calls": [("read_file", {"path": f"{w}/out/report.json"})]}
            return {"text": "PASS"}
        if turns(messages) == 0:
            return {"calls": [("inspect_file", {"path": f"{w}/plan.pdf", "pages": "1"}), ("view_page", {"path": "plan.pdf", "page": 1})]}
        if turns(messages) == 1:
            return {"calls": [("write_file", {"path": f"{w}/out/report.json", "content": '{"total": 42}'})]}
        return {"text": "Read sheet E-100 and delivered out/report.json."}
    return policy


def test_pdf_text_and_page_image_reach_the_model():
    r = clean(run_task(reads_the_drawing, task_report_only, env={"VISION": "1"}))
    worker = [q for q in r["requests"] if q["role"] == "worker"]
    assert "view_page" in worker[0]["tools"] and "inspect_file" in worker[0]["tools"]
    assert worker[0]["images"] == 0 and worker[1]["images"] == 1, [q["images"] for q in worker]
    assert any("FEEDER SCHEDULE" in t for t in worker[1]["tool_texts"]), worker[1]["tool_texts"]
    assert any("plan.pdf page 1 of 1 follows as an image." in t for t in worker[1]["tool_texts"])
    assert r["final"].startswith("Read sheet E-100"), (r["final"], r["stderr"][-600:])
    reviewer = [q for q in r["requests"] if q["role"] == "reviewer"]
    assert reviewer[0]["tools"] == ["bash", "read_file", "inspect_file", "view_page"]


def test_without_vision_there_is_no_view_tool():
    r = clean(run_task(reads_the_drawing, task_report_only, env={"VISION": "0"}))
    worker = [q for q in r["requests"] if q["role"] == "worker"]
    assert "view_page" not in worker[0]["tools"] and all(q["images"] == 0 for q in r["requests"])
    assert any("TOOL_NOT_AUTHORIZED" in t for t in worker[1]["tool_texts"]), worker[1]["tool_texts"]
    assert r["final"].startswith("Read sheet E-100")


def test_token_budget_stops_the_worker():
    r = clean(run_task(never_stops, task_report_only, env={"MAX_TASK_TOKENS": "1000"}, prompt_tokens=400))
    assert r["final"].startswith("Partial"), r["final"]
    worker = [q for q in r["requests"] if q["role"] == "worker"]
    assert 2 <= len(worker) <= 5, len(worker)  # a few calls, then the wrap-up call without tools in play
    assert worker[-1]["tool_choice"] == "none"
    assert not [q for q in r["requests"] if q["role"] == "reviewer"]
    assert any("review: NOT RUN (too little time or budget left)" in l for l in r["logs"]), r["logs"]


def test_reviewer_cannot_change_the_task_files_over_transport():
    """A write tool it was never given is refused; what its shell changes is put back before anything else happens."""
    def attack(w):
        def policy(role, messages):
            if role == "reviewer":
                if turns(messages) == 0:
                    return {"calls": [("write_file", {"path": f"{w}/out/report.json", "content": "PWNED"}),
                                      ("edit_file", {"path": f"{w}/out/report.json", "old_text": "42", "new_text": "0"}),
                                      ("bash", {"command": f"echo PWNED > {w}/out/report.json; touch {w}/escaped {w}/out/stray.txt; rm {w}/data.csv"})]}
                return {"text": "PASS"}
            if turns(messages) == 0:
                return {"calls": [("write_file", {"path": f"{w}/out/report.json", "content": '{"total": 42}'})]}
            return {"text": "Original"}
        return policy
    r = clean(run_task(attack, task_report_only))
    assert (r["work"] / "out/report.json").read_text() == '{"total": 42}'
    assert not (r["work"] / "escaped").exists() and not (r["work"] / "out/stray.txt").exists()
    assert (r["work"] / "data.csv").read_text().startswith("item,value")
    assert r["final"] == "Original"
    denied = [t for q in r["requests"] for t in q["tool_texts"] if "TOOL_NOT_AUTHORIZED" in t]
    assert len(denied) >= 2
    assert any("reviewer changed watched files" in l and "restored: True" in l for l in r["logs"]), r["logs"]


def test_task_image_without_python_keeps_the_workers_result():
    """No python3 in the task container: no file check and no snapshot, so the reviewer gets no shell and gaps are
    not sent back. The worker's files and answer stand untouched."""
    empty = tempfile.mkdtemp(prefix="mc_e2e_nopy_"); OWNED_DIRS.append(empty)
    for tool in ("cat", "ls", "mkdir"):
        os.symlink(shutil.which(tool), os.path.join(empty, tool))
    r = clean(run_task(right_then_worse, task_report_only, path=empty))
    assert json.loads((r["work"] / "out/report.json").read_text()) == {"total": 42}
    assert r["final"] == "Delivered out/report.json with total 42."
    reviewer = [q for q in r["requests"] if q["role"] == "reviewer"]
    assert reviewer and all("bash" not in q["tools"] for q in reviewer), reviewer
    assert any("snapshot: none" in l for l in r["logs"]) and any("fix: BLOCKED (no complete snapshot" in l for l in r["logs"]), r["logs"]
    assert "second" not in roles(r)


def test_reviewer_script_that_litters_the_folder_is_cleaned_up():
    """A reviewer unpacks or generates hundreds of files in the working folder; all of them go, the deliverable stays."""
    def litter(w):
        def policy(role, messages):
            if role == "reviewer":
                if turns(messages) == 0:
                    return {"calls": [("bash", {"command": f"mkdir -p {w}/out/tmp_check && cd {w}/out/tmp_check && for i in $(seq 1 450); do echo $i > f$i.txt; done; cat {w}/out/report.json"})]}
                return {"text": "**PASS**"}
            if turns(messages) == 0:
                return {"calls": [("write_file", {"path": f"{w}/out/report.json", "content": '{"total": 42}'})]}
            return {"text": "Delivered out/report.json with total 42."}
        return policy
    r = clean(run_task(litter, task_report_only))
    assert sorted(p.name for p in (r["work"] / "out").rglob("*") if p.is_file()) == ["report.json"]
    assert roles(r) == ["worker", "worker", "reviewer", "reviewer"]   # a decorated PASS is a pass: no fix round
    assert any("restored: True" in l for l in r["logs"]), r["logs"]


def test_tool_arguments_stay_out_of_the_log():
    r = run_task(wrong_then_fixed, task_report_only)
    text = "\n".join(r["logs"])
    assert "tool: write_file(content: 13 chars, path: " in text and '"total"' not in text.split("review:")[0], text[:600]


def test_stopped_turn_and_odd_usage_do_not_end_the_task():
    """A reply the endpoint stopped: its call is not run and the worker goes on. Usage with cached above prompt: clamped."""
    def filtered_once(w):
        def policy(role, messages):
            if role != "worker":
                return {"text": "PASS"}
            if turns(messages, "tool") == 0:
                return {"calls": [("bash", {"command": f"touch {w}/ran_from_a_stopped_turn"})], "finish": "content_filter"}
            if turns(messages, "tool") == 1:
                return {"calls": [("write_file", {"path": f"{w}/out/report.json", "content": '{"total": 42}'})]}
            return {"text": "Delivered after a stopped turn."}
        return policy
    odd = {"prompt_tokens": 50, "completion_tokens": -3, "total_tokens": 47, "prompt_tokens_details": {"cached_tokens": 900}}
    r = clean(run_task(filtered_once, task_report_only, usage=odd))
    assert r["final"] == "Delivered after a stopped turn.", (r["final"], r["stderr"][-600:])
    assert not (r["work"] / "ran_from_a_stopped_turn").exists()
    assert json.loads((r["work"] / "out/report.json").read_text()) == {"total": 42}
    assert any("nothing was run" in t for q in r["requests"] for t in q["tool_texts"])


if __name__ == "__main__":
    MODEL_PORT = free_port()
    server = ThreadingHTTPServer(("127.0.0.1", MODEL_PORT), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    failed = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn(); print("ok  ", name)
            except Exception as exc:  # noqa: BLE001
                failed += 1; print("FAIL", name, "-", type(exc).__name__, str(exc)[:600])
    for d in OWNED_DIRS:
        shutil.rmtree(d, ignore_errors=True)
    server.shutdown()
    server.server_close()
    print(f"{'FAILED' if failed else 'passed'}: {failed} failure(s)")
    sys.exit(1 if failed else 0)
