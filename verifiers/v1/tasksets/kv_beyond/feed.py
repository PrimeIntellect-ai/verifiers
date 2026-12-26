"""Delayed joins over variable-volume diagnostic logs, with read-once tool delivery."""
import random,json,re

def episode(idx,split):
    if idx>=6000:return incident(idx,split)
    rng=random.Random(f'demand01/{split}/{idx}')
    kind=['build','parcel','invoice'][idx%3]
    field,entity,metric={'build':('shard','test','duration_ms'),'parcel':('lane','shipment','delay_min'),'invoice':('account','invoice','fee_cents')}[kind]
    heavy=idx>=2000
    keys=rng.sample(range(110,990),8)
    updated=rng.sample(keys,4)
    records={}; chunks=[]
    for i in range(6):
        log=[]
        for j in range(rng.choice([68,86,104,129,155] if heavy else [41,53,71,84,103])):
            code=rng.randrange(100000,999999)
            if kind=='build':
                line=f'worker-{rng.randrange(24)} test_{code} suite={rng.choice(["auth","sync","parser","db"])} attempt={rng.randrange(1,4)} result={rng.choice(["pass","skip","retry"])} duration_ms={rng.randrange(5000)}'
            elif kind=='parcel':
                line=f'shipment {code} facility={rng.randrange(400)} scan={rng.choice(["arrived","sorted","loaded","held"])} container={rng.randrange(900)} delay_min={rng.randrange(900)}'
            else:
                line=f'invoice {code} merchant={rng.randrange(300)} currency=USD status={rng.choice(["draft","pending","paid"])} fee_cents={rng.randrange(8000)}'
            log.append(line)
        for key in (keys[i*2:i*2+2] if i<4 else updated[(i-4)*2:(i-3)*2]):
            value=rng.randrange(1000,10000)
            records[key]=value
            log.insert(rng.randrange(len(log)+1),f'AUDIT {field}={key} {metric}={value} revision={int(i>=4)+1}')
        chunks.append(dict(body=f'Window {i+1}/6. {kind} log\n'+'\n'.join(log)))
    ask=[rng.choice([k for k in keys[:4] if k not in updated] or [k for k in keys if k not in updated]),rng.choice(updated)]
    ask+=rng.sample([k for k in keys if k not in ask],2)
    rng.shuffle(ask)
    query=f'FINAL. Return latest {metric} for {field} IDs '+', '.join(map(str,ask))+'. Use only these four ID strings as keys and integer values.'
    prompt=f'Reconcile {kind} telemetry. Call beyond_next_item six times for six variable-size logs, then once more for the FINAL query. Only AUDIT lines are authoritative, two per log. Preserve all {field} IDs and their {metric} across windows. A later revision replaces the earlier reading. The requested IDs are disclosed only at the end. Return exactly a JSON object with the requested string IDs and integer values inside <answer>...</answer>.'
    return dict(id=f'demand01-{split}-{kind}-{idx}',prompt=prompt,archetype='demand01',items=chunks,query_turns=[dict(prompt=query)],expected={str(k):records[k] for k in ask})
def parse(text,expected):
    def unique(pairs):
        if len(pairs)!=4:raise ValueError()
        return dict(pairs)
    if len(text)>512:return {}
    m=re.fullmatch(r'\s*<answer>\s*(\{[^{}]*\})\s*</answer>\s*',text)
    if not m:return {}
    try:d=json.loads(m[1],object_pairs_hook=unique)
    except (ValueError,RecursionError):return {}
    return d if len(d)==4 and d.keys()==expected.keys() and all(type(v) is int for v in d.values()) else {}

def incident(idx,split):
    """Service owner attribution through a delayed artifact and failure join."""
    rng=random.Random(f'incident/v1/{split}/{idx}')
    svc=rng.sample(range(110,985),8)
    artifact=rng.sample(range(1100,9800),8)
    failure=rng.sample(range(10000,95000),8)
    aliases=dict(zip(svc,artifact)); out=dict(zip(artifact,failure))
    packages=[f'PUBLISH service={i} digest={aliases[i]}' for i in svc]
    crashes=[f'CRASH digest={j} incident={out[j]}' for j in artifact]
    rng.shuffle(crashes)
    chunks=[]
    for n in range(8):
        logs=[]
        for j in range(rng.choice([33,43,58,73,89,121])):
            logs.append(f'{rng.choice(["INFO","WARN","TRACE"])} job-{rng.randrange(10000)} service={rng.choice(svc)} build={rng.randrange(1000,9999)} test={rng.choice(["auth","api","frontend","clock","storage"])} result={rng.choice(["skip","retry","passed","timeout"])}')
        for rec in (packages+crashes)[n*2:n*2+2]:
            logs.insert(rng.randrange(len(logs)+1),rec)
        chunks.append(dict(body=f'CI feed #{n+1}\n'+'\n'.join(logs)))
    ask=rng.sample(svc,4)
    prompt='Investigate a release incident. Call beyond_next_item eight times for CI logs, then once for the final query. The first four logs record two PUBLISH lines each linking services to artifact digests. The next four each contain two CRASH lines linking digests to incident IDs. Ignore TRACE, INFO and WARN lines. Only at the end will you learn which services are in scope. Answer exactly <answer>{...}</answer> with service IDs as string keys and corresponding incident IDs as integer values.'
    return dict(id=f'incident01-{split}-{idx}',prompt=prompt,archetype='demand01',items=chunks,query_turns=[dict(prompt='FINAL: provide incident IDs for services '+', '.join(map(str,ask))+'.')],expected={str(i):out[aliases[i]] for i in ask})
