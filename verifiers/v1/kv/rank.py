"""Terminal within-prompt competition. Inputs are trusted attention counts or None for a failed solve."""
import math

def ranks(costs):
    # One percent indifference band against *each* sibling. No group min/max scaling.
    paid=[c for c in costs if c is not None]
    if not all(type(c) in (int,float) and math.isfinite(c) and c>=1 and int(c)==c for c in paid):
        raise ValueError('missing or invalid attention')
    if len(paid)<2 or max(paid)*100<=min(paid)*101:
        return [float(c is not None) for c in costs]
    def score(c):
        if c is None:return 0.
        wins=sum(d*100>c*101 for d in paid)
        losses=sum(c*100>d*101 for d in paid)
        return 1+.25*(wins+.5*(len(paid)-1-wins-losses))/(len(paid)-1)
    return [score(c) for c in costs]

def apply(traces):
    if len({(t.task.hash,t.info.get('v9_limit')) for t in traces})!=1:
        raise ValueError('mixed task or budget in training group')
    costs=[]
    for t in traces:
        if t.reward not in (0.,1.) or (t.reward and set(t.rewards)!={'v9'}):
            raise ValueError('unexpected pre-ranking reward')
        if not t.reward:
            costs.append(None)
            continue
        m=t.metrics
        if (t.errors or t.is_timeout or t.is_truncated or t.is_format_violation or
            t.stop_condition!='agent_completed' or m.get('v9_correct')!=1 or
            m.get('v9_budget')!=t.info['v9_limit'] or not 0<m['v9_peak']<=t.info['v9_limit'] or
            any(m.get(k,0) for k in ('num_compactions','kv_compactions','v9_invalid_program','v9_restricted_access'))):
            raise ValueError('unclean paid episode')
        costs.append(m['v9_attention'])
        if costs[-1] is None:raise ValueError('missing cost')
    for t,r in zip(traces,ranks(costs),strict=True):
        t.record_metric('rank_bonus',max(0.,r-1.))
        t.record_reward('v9',r)
