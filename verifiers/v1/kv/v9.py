"""One terminal score. Costs include new prefills and all independent agents."""
import hashlib,json

def budget(task):
    family=type(task).__module__.split('.')[-2]
    if family=='kv_beyond':
        if task.data.archetype=='demand01':
            # Within each family split prompts across the two calibrated limits.
            tight=hashlib.sha256(task.data.name.encode()).digest()[0]<128
            if task.data.name.startswith('incident01'):return 9216 if tight else 12288
            return 12288 if tight else 15360
        return (12 if 'merge' in task.data.archetype else 16)*1024
    bins={"kv_stream":[12,16,20,20,24,24],'oolong_synth':[8,12,16],'terminal_lego':[8,12,16,20]}.get(family,[12,16,20,24])
    data=task.data
    key=str(getattr(data,'name',None) or getattr(data,'id',None) or getattr(data,'idx',None) or task.key)
    return 1024*bins[int.from_bytes(hashlib.sha256(('v9:'+family+':'+key).encode()).digest()[:8],'big')%len(bins)]

def fourth(n):
    return n*(n+1)*(2*n+1)*(3*n*n+3*n-1)//30

def cost(p,b):
    block=p.get('metadata',{}).get('unit_block_size',16)
    if block!=16 or b<=0: raise ValueError('units')
    c=q=peak=decoded=0
    for a in p.get('agents') or [p]:
        live=0
        if not a['segments']: raise ValueError('empty agent')
        for s in a['segments']:
            gen=len(s['generated_token_ids'])
            n=len(s['input_token_ids'])+gen
            decoded+=gen
            c+=live*n+n*(n+1)//2
            q+=fourth(live+n)-fourth(live)
            live+=n
            peak=max(peak,live)
            for e in s.get('edits_after_turn') or []:
                op=e['op']
                if op in ('copy_span_kv','scale_kv','affine_kv'): continue
                if op=='evict_blocks': ids,u=e['blocks'],block
                elif op=='evict_and_compact_tokens': ids,u=e['positions'],1
                else: raise ValueError('operation')
                if len(ids)!=len(set(ids)) or any(type(i)!=int or i<0 or (i+1)*u>live for i in ids):
                    raise ValueError('range')
                live-=len(ids)*u
    if not decoded: raise ValueError('empty')
    return c,q/b**4,peak

def _edit_stats(p):
    block=p.get('metadata',{}).get('unit_block_size',16)
    commits=evicted=0
    for a in p.get('agents') or [p]:
        for s in a.get('segments') or []:
            edits=s.get('edits_after_turn') or []
            if edits:
                commits+=1
            for e in edits:
                op=e.get('op')
                if op=='evict_blocks':
                    evicted+=len(e.get('blocks') or [])*block
                elif op=='evict_and_compact_tokens':
                    evicted+=len(e.get('positions') or [])
    return commits,evicted

def finalize(task,t):
    b=t.info.get("v9_limit")
    if not b:return
    m=t.metrics
    raw=[v.score for v in t.rewards.values() if v and v.weight==1]
    exact=len(t.rewards)==len(raw)==1 and raw[0]==1.
    t.rewards.clear()
    t.record_reward('v9',0.)
    t.record_metrics(dict(v9_budget=b,v9_correct=float(exact)))
    t.record_metrics(dict(v9_trunc=float(t.is_truncated),v9_timeout=float(t.is_timeout),v9_format=float(t.is_format_violation),v9_errors=len(t.errors),v9_completed=float(t.stop_condition=="agent_completed")))
    fallback_enabled=bool(t.info.get('kv_fallback_compaction',False))
    fallback_cap=float(t.info.get('kv_fallback_reward_cap',0.4))
    if not 0.<=fallback_cap<1.:
        raise ValueError(f'kv_fallback_reward_cap must be in [0, 1), got {fallback_cap}')
    emergency=max(0,round(float(m.get('kv_emergency_compactions',0) or 0)))
    n_comp=max(
        0,
        round(float(m.get('num_compactions',0) or 0)),
        round(float(m.get('kv_compactions',0) or 0)),
    )
    if fallback_enabled and emergency==0 and n_comp>0:
        emergency=n_comp
    is_emergency_fallback=emergency>0
    if (t.stop_condition!='agent_completed' or t.is_truncated or t.errors or t.is_timeout or t.is_format_violation
        or (not is_emergency_fallback and n_comp!=0)
        or t.info.get('scoring_diagnostics',{}).get('harbor',{}).get('exit_code',0)!=0): return
    family=type(task).__module__.split('.')[-2]
    if family=='kv_stream' and m.get('chunks_read_fraction')!=1:return
    if family=='kv_beyond' and m.get('items_read_fraction')!=1:return
    try:
        p=t.info['kv_mutation_program']
        prog=json.loads(p) if isinstance(p,str) else p
        c,q,h=cost(prog,b)
        commits,evicted=_edit_stats(prog)
    except (KeyError,ValueError,AttributeError,TypeError,OverflowError):
        t.record_metric('v9_invalid_program',1.)
        return
    t.record_metrics(dict(v9_attention=c,v9_pressure=q,v9_peak=h,v9_commits=float(commits),v9_evicted_tokens=float(evicted)))
    if not exact:return
    if not is_emergency_fallback and h>b:return
    from verifiers.v1.kv.metrics import _extract_ipython_cells
    if any(restricted(cell) for cell in _extract_ipython_cells(t)):
        t.record_metric('v9_restricted_access',1.)
        return
    if is_emergency_fallback:
        t.record_metric('kv_emergency_compactions',float(emergency))
        t.record_reward('v9',fallback_cap)
    else:
        t.record_reward('v9',1.)

_SAFE_KV_SKILL_RE = None
_SAFE_HOME_CACHE_RE = None


def restricted(cell):
    import re
    global _SAFE_KV_SKILL_RE, _SAFE_HOME_CACHE_RE
    if _SAFE_KV_SKILL_RE is None:
        # Allow literal documented KV SKILL.md (quoted or unquoted shell) and standard $HOME cache/config subpaths
        # under the session's home dir without allowing path traversal ('..') or listing session root.
        _SAFE_KV_SKILL_RE = re.compile(
            r"/tmp/vf-rlm-state/[0-9a-f]{32}/home/skills/kv/SKILL[.]md(?![A-Za-z0-9._/-])"
        )
        _SAFE_HOME_CACHE_RE = re.compile(
            r"/tmp/vf-rlm-state/[0-9a-f]{32}/home/[.](?:cache|config|local)(?:/(?!\.\.(?:/|[^A-Za-z0-9._-]|$))[A-Za-z0-9._-]+)*(?![A-Za-z0-9._/-])"
        )
    clean = _SAFE_KV_SKILL_RE.sub("", cell)
    clean = _SAFE_HOME_CACHE_RE.sub("", clean)
    return bool(re.search(r'messages[.]jsonl|vf-rlm-state|RLM_SESSION_DIR|/logs/verifier(?:/|\b)|/r2e_tests(?:/|\b)|/tests/test[.]sh',clean,re.I))
