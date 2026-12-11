"""Adversarial regressions, no external network or production side effects."""
import asyncio
import json
import os
import sys
import time
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import checks
import readers
import safe_files
# Unit tests use a loopback-only dummy endpoint; do not inherit machine proxy routing.
for key in ('HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','http_proxy','https_proxy','all_proxy'):
    os.environ.pop(key, None)
import serve
from test_checks import Session


class AgentSession(Session):
    def __init__(self, path):
        super().__init__(str(path))
        self.instruction = f'Read and write {path}/a.json.'
        self.final_message = ''
        self.logs = []
        self.mcp_servers = []
        self.limits = {}
    def time_left(self):
        return 3600
    async def log(self, text):
        self.logs.append(text)
    def log_text(self):
        return '\n'.join(self.logs)


def test_readonly_dispatch_enforced(tmp_path):
    s = AgentSession(tmp_path)
    a = serve.Agent(s, tools=serve.READ_ONLY_TOOLS, use_mcp=False)
    for tool in ('bash', 'write_file', 'edit_file', 'mcp_find', 'mcp_call', 'unknown'):
        result = asyncio.run(a.run_tool(tool, {'path': str(tmp_path/'bad'), 'content':'pwned', 'command':'false'}))
        assert result == 'error: TOOL_NOT_AUTHORIZED'
    assert not list(tmp_path.iterdir())
    assert not s.logs


def test_explicit_empty_tools_stays_empty(tmp_path):
    a = serve.Agent(AgentSession(tmp_path), tools=[])
    assert a.tools == []
    assert 'NOT_AUTHORIZED' in asyncio.run(a.run_tool('read_file', {'path':'x'}))


def test_no_tool_arguments_in_logs(tmp_path):
    a = serve.Agent(AgentSession(tmp_path), tools=serve.READ_ONLY_TOOLS)
    (tmp_path/'secret.txt').write_text('secret')
    asyncio.run(a.run_tool('read_file', {'path':str(tmp_path/'secret.txt')}))
    assert all('secret' not in x for x in a.session.logs)


@pytest.mark.parametrize('values,spent', [((-1,2,0),2),((1,-2,0),1),((1,2,3),2.1),((float('nan'),2,0),2),
                                          ((True,2,0),2),((None,None,None),0),((10.0,2,'x'),12),((float('inf'),1,0),1)])
def test_odd_usage_is_clamped_and_never_ends_the_task(values, spent):
    """A provider's odd usage numbers must not raise inside the worker's loop: that would cost the whole task."""
    budget=serve.Budget(100)
    budget.add(*values)
    assert budget.spent == pytest.approx(spent)


def test_page_range_is_bounded():
    start=time.monotonic()
    assert readers._page_numbers('1-999999999999999999',4) == [1,2,3,4]
    assert len(readers._page_numbers('1-999999999999999999',10**20)) == 40
    assert time.monotonic()-start < 1
    for bad in ('5-1','0','1'*513):
        with pytest.raises(ValueError):
            readers._page_numbers(bad,4)


@pytest.mark.parametrize('kind', ['symlink','fifo','zip_bomb'])
def test_probe_rejects_adversarial_files(tmp_path, kind):
    p=tmp_path/'bad.json'
    if kind == 'symlink':
        (tmp_path/'target').write_text('{}');p.symlink_to(tmp_path/'target')
    elif kind == 'fifo':
        os.mkfifo(p)
    elif kind == 'parent_symlink':
        (tmp_path/'real').mkdir();(tmp_path/'real'/'a.json').write_text('{}')
        (tmp_path/'link').symlink_to(tmp_path/'real',target_is_directory=True);p=tmp_path/'link'/'a.json'
    else:
        p=tmp_path/'bomb.zip'
        with zipfile.ZipFile(p,'w',compression=zipfile.ZIP_DEFLATED) as z:
            z.writestr('x',b'0'*(33*1024*1024))
    result=asyncio.run(checks.preflight(Session(tmp_path),[str(p)]))
    assert result and result[str(p)]['ok'] is False


@pytest.mark.parametrize('field', ['truncated','timed_out','exit_code','wrong_shape'])
def test_probe_incomplete_is_unknown(field):
    class Bad:
        async def exec(self,*a,**kw):
            result={'exit_code':0,'output':'MC_PROBE {"/x":{"ok":true,"exists":true}}'}
            if field == 'wrong_shape':result['output']='MC_PROBE []'
            else:result[field]=1
            return result
    assert asyncio.run(checks.preflight(Bad(),['/x'])) == {}
    assert checks.regressions({'/x':{'ok':True}}, {}) == ['/x']


def test_probe_reads_through_a_linked_parent_folder(tmp_path):
    """Task images keep work folders behind links; a deliverable there is inspected, not flagged."""
    (tmp_path/'real').mkdir();(tmp_path/'real'/'a.json').write_text('{}')
    (tmp_path/'link').symlink_to(tmp_path/'real',target_is_directory=True);p=tmp_path/'link'/'a.json'
    assert asyncio.run(checks.preflight(Session(tmp_path),[str(p)]))[str(p)]['ok'] is True


def test_probe_does_not_call_a_large_deliverable_broken(tmp_path):
    big=tmp_path/'model.ifc'
    big.write_bytes(b'ISO-10303-21;\n'+b'#1=X();\n'*1_500_000+b'END-ISO-10303-21;\n')
    (tmp_path/'d').mkdir()
    for n in range(1100):(tmp_path/'d'/f'{n}.csv').write_text('a,b\n')
    state=asyncio.run(checks.preflight(Session(tmp_path),[str(big),str(tmp_path/'d')+'/']))
    assert big.stat().st_size > 10*1024**2 and all(v['ok'] for v in state.values()), state


def test_snapshot_is_per_session_and_out_of_the_containers_reach(tmp_path):
    p=tmp_path/'a.json';p.write_text('{"a":1}')
    s=AgentSession(tmp_path)
    snap=asyncio.run(checks.snapshot(s,[str(p)]))
    assert snap.files[str(p)]['data']==b'{"a":1}'
    # nothing of it is in the container: no archive under /tmp, and wiping /tmp-style scratch cannot touch it
    assert not [x for x in os.listdir('/tmp') if x.startswith('.mc_snapshot')]
    p.write_text('broken')
    assert asyncio.run(checks.restore(s,snap)) and p.read_text()=='{"a":1}'
    # two tasks at once keep separate snapshots
    q=tmp_path/'b.json';q.write_text('{"b":1}')
    other=asyncio.run(checks.snapshot(AgentSession(tmp_path),[str(q)]))
    assert list(other.files)==[str(q)] and list(snap.files)==[str(p)]


class Fake:
    """Stands in for serve.Agent in review_and_fix: reviewers answer from a script, in order."""
    script=[]; made=[]
    def __init__(self,session,**kw):
        self.kw=kw; self.session=session; Fake.made.append(self)
        self.answer,self.successful_reads,self.act=Fake.script.pop(0)
    async def run(self):
        if self.act: self.act()
        return self.answer


def review(tmp_path,monkeypatch,script,worker,summary='original'):
    s=AgentSession(tmp_path); s.instruction=f'Write {tmp_path}/a.json.'
    Fake.script,Fake.made=list(script),[]
    monkeypatch.setattr(serve,'Agent',Fake)
    return s,asyncio.run(serve.review_and_fix(s,worker,summary))


class Worker:
    def __init__(self,act=None,fail=False): self.act,self.fail,self.resumed=act,fail,0
    async def resume(self,text):
        self.resumed+=1
        if self.act: self.act()
        if self.fail: raise RuntimeError('fix failed')
        return 'fixed'


LABELS=('NOT YET ACCEPTED','BLOCKED','MODEL_REVIEWED','REVERTED','[Review','[Fix')


@pytest.mark.parametrize('verdict,reads', [('',1),('PASS but wrong',1),('UNKNOWN',1),('PASS',0),('1. wrong a',0),('PASS',1)])
def test_no_usable_verdict_sends_nothing_back_and_the_answer_stays_clean(tmp_path, monkeypatch, verdict, reads):
    (tmp_path/'a.json').write_text('{"a":1}'); w=Worker()
    s,result=review(tmp_path,monkeypatch,[(verdict,reads,None)],w)
    assert result=='original' and w.resumed==0            # the grader reads this text: no status words in it
    assert any(l.startswith('review:') for l in s.logs)    # the status is in the log instead
    if (verdict,reads)==('PASS',0): assert 'PASS WITHOUT ANY READ' in s.log_text()


def test_reviewer_has_a_shell_only_while_a_snapshot_is_held(tmp_path, monkeypatch):
    (tmp_path/'a.json').write_text('{"a":1}')
    review(tmp_path,monkeypatch,[('PASS',1,None)],Worker())
    assert [t['function']['name'] for t in Fake.made[0].kw['tools']][:2]==['bash','read_file']
    async def none(*a,**k): return None
    monkeypatch.setattr(checks,'snapshot',none)
    w=Worker(); s,result=review(tmp_path,monkeypatch,[('1. wrong a',1,None)],w)
    assert 'bash' not in [t['function']['name'] for t in Fake.made[0].kw['tools']]
    assert w.resumed==0 and result=='original' and 'fix: BLOCKED (no complete snapshot' in s.log_text()


def test_what_a_reviewer_changes_is_put_back(tmp_path, monkeypatch):
    p=tmp_path/'a.json';p.write_text('{"a":1}')
    def meddle():
        p.write_text('PWNED'); (tmp_path/'stray.py').write_text('print(1)'); (tmp_path/'data.csv').unlink()
    (tmp_path/'data.csv').write_text('x,y\n')
    s,result=review(tmp_path,monkeypatch,[('PASS',1,meddle)],Worker())
    assert p.read_text()=='{"a":1}' and not (tmp_path/'stray.py').exists() and (tmp_path/'data.csv').read_text()=='x,y\n'
    assert 'reviewer changed watched files' in s.log_text() and result=='original'


@pytest.mark.parametrize('case', ['exception','postcheck_unknown','breaks_json','second_says_revert'])
def test_fix_that_fails_or_harms_is_rolled_back(tmp_path, monkeypatch, case):
    p=tmp_path/'a.json';p.write_text('{"a":1}')
    def fix():
        p.write_text('{"a":' if case=='breaks_json' else '{"a":2}'); (tmp_path/'new.txt').write_text('made by the fix')
    w=Worker(fix,fail=case=='exception')
    script=[('1. wrong a',1,None)]+([('a is now wrong.\n\n**REVERT**',1,None)] if case=='second_says_revert' else [])
    if case=='postcheck_unknown':
        original=checks.preflight; count=[]
        async def preflight(*args):
            count.append(1)
            return await original(*args) if len(count)==1 else {}
        monkeypatch.setattr(checks,'preflight',preflight)
    s,result=review(tmp_path,monkeypatch,script,w)
    assert w.resumed==1 and result=='original' and s.final_message=='original'
    assert p.read_text()=='{"a":1}' and not (tmp_path/'new.txt').exists()
    assert 'fix: REVERTED' in s.log_text() and not any(x in result for x in LABELS)


@pytest.mark.parametrize('case', ['keep','gaps_remain_but_keep','no_verdict','revert_without_reading','second_review_raises','verify_off'])
def test_fix_that_does_no_harm_is_kept(tmp_path, monkeypatch, case):
    """A fix is thrown away only on evidence that it made things worse, not because a second look was incomplete."""
    p=tmp_path/'a.json';p.write_text('{"a":1}')
    def fix():
        p.write_text('{"a":2}'); (tmp_path/'missing.csv').write_text('now,delivered\n')
    second={'keep':('All fixed.\nKEEP',1,None),'gaps_remain_but_keep':('Gap 2 is still open.\nKEEP.',1,None),
            'no_verdict':('Looks fine to me',1,None),'revert_without_reading':('REVERT',0,None)}.get(case)
    def boom(): raise RuntimeError('endpoint down')
    script=[('1. wrong a\n2. missing.csv is not there',1,None)]
    if second: script.append(second)
    if case=='second_review_raises': script.append(('',0,boom))
    if case=='verify_off': monkeypatch.setattr(serve,'VERIFY_FIX',False)
    w=Worker(fix); s,result=review(tmp_path,monkeypatch,script,w)
    assert result=='fixed' and json.loads(p.read_text())=={'a':2} and (tmp_path/'missing.csv').exists()
    assert 'fix: KEPT' in s.log_text() and not any(x in result for x in LABELS)
    assert len(Fake.made)==(1 if case=='verify_off' else 2)
    if case in ('keep','gaps_remain_but_keep'):
        request=Fake.made[1].kw['instruction']
        assert 'a.json (the version before the fix: /tmp/.mc_harness/before_' in request and 'missing.csv (new)' in request
        before=request.split('the version before the fix: ')[1].split(')')[0]
        assert Path(before).read_text()=='{"a":1}'


def test_the_second_reviewer_cannot_alter_the_fixed_files(tmp_path, monkeypatch):
    p=tmp_path/'a.json';p.write_text('{"a":1}')
    w=Worker(lambda: p.write_text('{"a":2}'))
    s,result=review(tmp_path,monkeypatch,[('1. wrong a',1,None),('KEEP',1,lambda: p.write_text('{"a":3}'))],w)
    assert result=='fixed' and json.loads(p.read_text())=={'a':2}


def test_served_address_is_set_for_the_evaluation_container():
    """taskbridge listens on loopback unless told otherwise; the submission must tell it, or no task ever arrives."""
    root=Path(__file__).resolve().parents[1]
    text=(root/'submission.yaml').read_text()
    assert 'HARNESS_BIND: "0.0.0.0"' in text
    assert 'os.environ.get("HARNESS_BIND", "127.0.0.1")' in (root/'taskbridge.py').read_text()


def test_parser_subprocess_real_pdf(tmp_path):
    import pymupdf
    with pymupdf.open() as doc:
        doc.new_page().insert_text((20,20),'ISOLATED PDF SMOKE')
        data=doc.tobytes()
    result=asyncio.run(readers.run_isolated('inspect','x.pdf',data))
    assert 'ISOLATED PDF SMOKE' in result


def test_parser_subprocess_reads_dxf_and_ifc_under_its_limits():
    """The compiled readers must load and work inside the child's address-space and CPU limits."""
    from test_readers import make_dxf, make_ifc
    assert 'WALLS (3)' in asyncio.run(readers.run_isolated('inspect','plan.dxf',make_dxf(),'',''))
    assert 'IfcWall (2)' in asyncio.run(readers.run_isolated('inspect','model.ifc',make_ifc(),'',''))
    mime,image,label=asyncio.run(readers.run_isolated('page_png','p.pdf',__import__('test_readers').make_pdf(),2))
    assert mime=='image/png' and image[:4]==b'\x89PNG' and label=='p.pdf page 2 of 4'


def test_parser_timeout_is_killable():
    with pytest.raises(asyncio.TimeoutError):
        asyncio.run(readers.run_isolated('inspect','x.pdf',b'bad',timeout=0.000001))


def test_invalid_image_rejected():
    with pytest.raises(Exception):
        readers.page_png('x.png',b'not an image')


@pytest.mark.parametrize('finish', ['content_filter','unknown',None])
def test_calls_of_a_stopped_turn_are_not_run_and_the_task_goes_on(tmp_path, finish):
    s=AgentSession(tmp_path);a=serve.Agent(s);ran=[];turn=[]
    async def complete(**kw):
        turn.append(1)
        if len(turn)==1:
            return SimpleNamespace(finish=finish,calls={'x':{'id':'1','name':'bash','arguments':'{"command":"touch bad"}'}},text='',
                                   message=lambda:{'role':'assistant','content':None})
        return SimpleNamespace(finish='stop',calls={},text='Done after the retry.',message=lambda:{'role':'assistant','content':'Done'})
    async def run_tool(name,args): ran.append(name); return 'ran'
    a.complete=complete; a.run_tool=run_tool; a.compact_at=lambda:10**9
    assert asyncio.run(a.loop())=='Done after the retry.'
    assert not ran and not (tmp_path/'bad').exists()
    assert 'nothing was run' in a.messages[-2]['content']


def test_stopped_turns_three_times_end_with_what_there_is(tmp_path):
    a=serve.Agent(AgentSession(tmp_path))
    async def complete(**kw):
        return SimpleNamespace(finish='content_filter',calls={'x':{'id':'1','name':'bash','arguments':'{}'}},text='',
                               message=lambda:{'role':'assistant','content':None})
    async def finish(why): return 'ended: '+why
    a.complete=complete; a.finish=finish; a.compact_at=lambda:10**9
    assert asyncio.run(a.loop()).startswith('ended: The endpoint keeps stopping')


def test_a_whole_call_in_a_turn_cut_at_the_output_limit_still_runs(tmp_path):
    """The kit's own rule, kept: at the output limit a call whose arguments arrived whole runs; a cut one gets an error."""
    s=AgentSession(tmp_path);a=serve.Agent(s);ran=[];turn=[]
    async def complete(**kw):
        turn.append(1)
        if len(turn)==1:
            return SimpleNamespace(finish='length',text='',message=lambda:{'role':'assistant','content':None},
                calls={'x':{'id':'1','name':'bash','arguments':'{"command":"true"}'},'y':{'id':'2','name':'write_file','arguments':'{"path":"a","content":"cut'}})
        return SimpleNamespace(finish='stop',calls={},text='Done.',message=lambda:{'role':'assistant','content':'Done'})
    async def run_tool(name,args): ran.append(name); return 'ran'
    a.complete=complete; a.run_tool=run_tool; a.compact_at=lambda:10**9
    assert asyncio.run(a.loop())=='Done.' and ran==['bash']
