"""Terminal within-prompt competition. Inputs are trusted attention counts or None for a failed solve."""
import json
import math
import os

from verifiers.v1.kv.v9 import _edit_stats

_MIN_ACTIVE_EVICT_TOKENS = 1024


def ranks(costs, *, cliff_flags=None):
    # One percent indifference band against *each* sibling. No group min/max scaling.
    paid=[c for c in costs if c is not None]
    if not all(type(c) in (int,float) and math.isfinite(c) and c>=1 and int(c)==c for c in paid):
        raise ValueError('missing or invalid attention')
    if cliff_flags is not None:
        if len(cliff_flags)!=len(costs):
            raise ValueError('cliff_flags length mismatch')
        paid_entries=[(c,bool(f)) for c,f in zip(costs,cliff_flags,strict=True) if c is not None]
        has_non_cliff=any(not f for _,f in paid_entries)
        has_cliff=any(f for _,f in paid_entries)
        if has_non_cliff and has_cliff and len(paid_entries)>=2:
            def cliff_score(c,is_cliff):
                if c is None:return 0.
                wins=sum(
                    (not is_cliff and df) or (is_cliff==df and d*100>c*101)
                    for d,df in paid_entries
                )
                losses=sum(
                    (is_cliff and not df) or (is_cliff==df and c*100>d*101)
                    for d,df in paid_entries
                )
                return 1+.25*(wins+.5*(len(paid_entries)-1-wins-losses))/(len(paid_entries)-1)
            return [cliff_score(c,bool(f)) for c,f in zip(costs,cliff_flags,strict=True)]
    if len(paid)<2 or max(paid)*100<=min(paid)*101:
        return [float(c is not None) for c in costs]
    def score(c):
        if c is None:return 0.
        wins=sum(d*100>c*101 for d in paid)
        losses=sum(c*100>d*101 for d in paid)
        return 1+.25*(wins+.5*(len(paid)-1-wins-losses))/(len(paid)-1)
    return [score(c) for c in costs]


def _cliff_aware_enabled(traces,cliff_aware):
    if cliff_aware is not None:
        return bool(cliff_aware)
    env=os.environ.get('KV_V9_CLIFF_AWARE','').strip().lower()
    if env in ('1','true','yes'):
        return True
    if env in ('0','false','no'):
        return False
    return any(bool(t.info.get('v9_cliff_aware',False)) for t in traces)


def _trace_edit_stats(t):
    m=t.metrics
    has_commits='v9_commits' in m or 'kv_commits' in m
    has_evicted='v9_evicted_tokens' in m or 'kv_evicted_tokens' in m
    if has_commits and has_evicted:
        commits=round(float(m.get('v9_commits',m.get('kv_commits',0)) or 0))
        evicted=round(float(m.get('v9_evicted_tokens',m.get('kv_evicted_tokens',0)) or 0))
        return commits,evicted
    raw_prog=t.info.get('kv_mutation_program')
    if raw_prog:
        prog=json.loads(raw_prog) if isinstance(raw_prog,str) else raw_prog
        if isinstance(prog,dict):
            return _edit_stats(prog)
    commits=round(float(m.get('v9_commits',m.get('kv_commits',0)) or 0))
    evicted=round(float(m.get('v9_evicted_tokens',m.get('kv_evicted_tokens',0)) or 0))
    return commits,evicted


def apply(traces,*,cliff_aware=None):
    if len({(t.task.hash,t.info.get('v9_limit')) for t in traces})!=1:
        raise ValueError('mixed task or budget in training group')
    costs=[]
    tier2_rewards=[]
    tier1_meta=[]
    for t in traces:
        m=t.metrics
        limit=t.info['v9_limit']
        emergency=max(0,round(float(m.get('kv_emergency_compactions',0) or 0)))
        fallback_cap=float(t.info.get('kv_fallback_reward_cap',0.4))
        if not t.reward:
            costs.append(None)
            tier2_rewards.append(None)
            tier1_meta.append(None)
            continue
        if set(t.rewards)!={'v9'}:
            raise ValueError('unexpected pre-ranking reward')
        if emergency>=1 and 0.<t.reward<1.:
            if (t.reward>fallback_cap+1e-9 or t.errors or t.is_timeout or t.is_truncated or
                t.is_format_violation or t.stop_condition!='agent_completed' or
                m.get('v9_correct')!=1 or m.get('v9_budget')!=limit or
                any(m.get(k,0) for k in ('v9_invalid_program','v9_restricted_access'))):
                raise ValueError('unclean emergency-compacted episode')
            costs.append(None)
            tier2_rewards.append(float(t.reward))
            tier1_meta.append(None)
            continue
        if t.reward!=1.:
            raise ValueError('unexpected pre-ranking reward')
        if (t.errors or t.is_timeout or t.is_truncated or t.is_format_violation or
            t.stop_condition!='agent_completed' or m.get('v9_correct')!=1 or
            m.get('v9_budget')!=limit or not 0<m['v9_peak']<=limit or
            any(m.get(k,0) for k in ('num_compactions','kv_compactions','kv_emergency_compactions','v9_invalid_program','v9_restricted_access'))):
            raise ValueError('unclean paid episode')
        costs.append(m['v9_attention'])
        if costs[-1] is None:raise ValueError('missing cost')
        tier2_rewards.append(None)
        commits,evicted=_trace_edit_stats(t)
        tier1_meta.append((commits,evicted,m['v9_peak'],limit))

    cliff_flags=None
    if _cliff_aware_enabled(traces,cliff_aware):
        has_active_evictor=any(
            meta is not None and meta[0]>=1 and meta[1]>=_MIN_ACTIVE_EVICT_TOKENS
            for meta in tier1_meta
        )
        if has_active_evictor:
            cliff_flags=[
                bool(meta is not None and meta[0]==0 and meta[2]*5>meta[3]*4)
                for meta in tier1_meta
            ]

    for t,r,t2 in zip(traces,ranks(costs,cliff_flags=cliff_flags),tier2_rewards,strict=True):
        if t2 is not None:
            t.record_metric('rank_bonus',0.)
            t.record_reward('v9',t2)
        else:
            t.record_metric('rank_bonus',max(0.,r-1.))
            t.record_reward('v9',r)
