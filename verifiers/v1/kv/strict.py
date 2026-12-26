import json,re

def unique(pairs):
    d=dict(pairs)
    if len(d)!=len(pairs): raise ValueError('duplicate')
    return d

def parse(text):
    s=(text or '').strip()
    if len(s)>65536:return {}
    if re.search('</?answer>',s,re.I):
        if len(re.findall('</?answer>',s,re.I))!=2:return {}
        match=re.fullmatch(r'[^{}]*<answer>(.*?)</answer>',s,re.I|re.S)
        if not match:return {}
        s=match[1].strip()
    fence=re.fullmatch(r'```(?:json)?\s*(.*?)\s*```',s,re.S|re.I)
    try:
        obj=json.loads(fence[1] if fence else s,object_pairs_hook=unique)
    except (ValueError,RecursionError):return {}
    return obj if isinstance(obj,dict) and all(type(v) in (str,int) for v in obj.values()) else {}
