"""List R/A/C findings from the rescan that no existing Slither alert covers.

Usage: python scripts/rescan_candidates.py <workdir>
"""
import bisect, collections, csv, json, os, re, sys
sys.path.insert(0, os.path.dirname(__file__))
from tool_crosscheck import OUT, SRC, RE, UC, TX, SD, ES, DC, AR, jl, loc

W = sys.argv[1].rstrip('/\\') + '/'
key = lambda s: s.split('/', 1)[1].replace('/', '__')
V = {e['path']: e['vulnerabilities'] for e in json.load(open(SRC + 'vulnerabilities.json', encoding='utf-8'))}
A = jl(OUT + 'labels_v2_draft.jsonl')
PUB = json.load(open(W + 'published.json'))
FAM = {'reentrancy': 'R', 'access_control': 'A', 'unchecked_low_level_calls': 'C'}
KIND = {**{k: 'R' for k in RE}, **{k: 'C' for k in UC}, **{k: 'A' for k in TX | SD | ES | DC | AR},
        'checks-effects-interactions': 'R', 'external-call-return-value-not-checked': 'C',
        **{k: 'A' for k in ('access-control-modifier-commented-out', 'accessible-selfdestruct', 'always-true-sender-check',
                            'arbitrary-low-level-call', 'delegatecall-to-arbitrary-address', 'tx-origin-authentication',
                            'unprotected-initializer', 'unprotected-mint', 'unprotected-privileged-setter',
                            'unrestricted-transferownership')}}
SG = collections.defaultdict(list)
for r in json.load(open(W + 'semgrep.json', encoding='utf-8'))['results']:
    SG[os.path.basename(r['path'].replace('\\', '/'))].append((r['check_id'].split('.')[-1], r['start']['line']))


def walk(n, fn=None):
    if isinstance(n, dict):
        if n.get('nodeType') in ('FunctionDefinition', 'ModifierDefinition'):
            fn = n
        if 'nodeType' in n:
            yield n, fn
        for v in n.values():
            yield from walk(v, fn)
    elif isinstance(n, list):
        for v in n:
            yield from walk(v, fn)


def analyse(s):
    k = key(s)
    code = open(W + 'src/' + k, 'rb').read()
    nl = [i for i, b in enumerate(code) if b == 10]
    ln = lambda o: bisect.bisect_left(nl, o) + 1
    span = lambda n: (lambda a, l, _: (ln(a), ln(a + l)))(*map(int, n['src'].split(':')))
    o = json.load(open(W + 'solc/' + k + '.json'))
    F, funcs, extra = [], [], []
    for e in o.get('errors', []):
        if 'sourceLocation' in e and ('low-level calls not used' in e['message'] or "Failure condition of 'send'" in e['message']):
            F.append(('C', 'solc', 'unchecked', ln(e['sourceLocation']['start'])))
    ast = o.get('sources', {}).get('c.sol', {}).get('ast')
    for n, fn in walk(ast or {}):
        t = n['nodeType']
        if t in ('FunctionDefinition', 'ModifierDefinition'):
            funcs.append((*span(n), n.get('name') or 'fallback'))
        elif t == 'MemberAccess' and n.get('memberName') == 'origin' and n['expression'].get('name') == 'tx':
            extra.append(('A', 'ast', 'tx.origin', span(n)[0]))
        elif t == 'FunctionCall' and n['expression'].get('name') in ('selfdestruct', 'suicide'):
            extra.append(('A', 'ast', 'selfdestruct', span(n)[0]))
        elif t in ('Assignment', 'UnaryOperation') and n.get('operator') != '!':
            l = n.get('leftHandSide') or n.get('subExpression') or {}
            if l.get('nodeType') == 'MemberAccess' and l.get('memberName') == 'length':
                extra.append(('A', 'ast', '.length write', span(n)[0]))
        elif t == 'FunctionCall' and n['expression'].get('nodeType') == 'MemberAccess' and n['expression'].get('memberName') in ('delegatecall', 'callcode'):
            extra.append(('A', 'ast', n['expression']['memberName'], span(n)[0]))
    for t, fs in PUB.get(s, {}).items():
        F += [(KIND[v], t, v, l) for v, l in fs if v in KIND and l]
    F += [(KIND[v], 'semgrep', v, l) for v, l in SG[k] if v in KIND]
    ck = W + 'conkas/' + k + '.jsonl'
    if os.path.exists(ck):
        for line in open(ck, encoding='utf-8', errors='replace'):
            if line.startswith('{'):
                F += [(KIND[v], 'conkas', v, l) for v, l, _ in json.loads(line).get('v', []) if l]
    return sorted(set(F + extra), key=lambda x: (x[0], x[3])), funcs


def covered(x, fam, l):
    a, b, pts = loc(x)
    if fam == 'C':
        return x['family'] == 'C' and any(abs(l - p) <= 1 for p in pts)
    same = x['family'] == fam or x['detector'] == 'controlled-delegatecall'
    return same and (a <= l <= b or any(abs(l - p) <= 2 for p in pts))


by = collections.defaultdict(list)
for i, x in enumerate(A):
    by[x['source']].append((i, x))
rows = []
for s in sorted(V):
    F, funcs = analyse(s)
    src = open(W + 'src/' + key(s), encoding='utf-8').read().split('\n')
    groups = collections.defaultdict(list)
    for fam, t, v, l in F:
        if any(covered(x, fam, l) for _, x in by[s]):
            continue
        f = next((f for f in funcs if f[0] <= l <= f[1]), (l, l, '?'))
        groups[fam, (l, l, f[2]) if fam == 'C' else f].append((t, v, l))
    for (fam, (a, b, name)), g in groups.items():
        cur = any(FAM.get(v['category']) == fam and any(a - 1 <= l <= b + 1 for l in v['lines']) for v in V[s])
        other = sorted({i for i, x in by[s] for _, _, l in g if any(abs(l - p) <= 1 for p in loc(x)[2])})
        l0 = g[0][2]
        rows.append(dict(file=s, family=fam, function=name, start=a, end=b, lines=' '.join(map(str, sorted({l for *_, l in g}))),
                         n_tools=len({t for t, *_ in g}), tools='; '.join(sorted({f'{t}:{v}' for t, v, _ in g})),
                         in_curated=int(cur), other_family_alerts=' '.join(map(str, other)),
                         code=src[l0 - 1].strip()[:140] if l0 <= len(src) else ''))
with open(W + 'candidates.csv', 'w', newline='', encoding='utf-8-sig') as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print(collections.Counter((r['family'], r['in_curated'], min(r['n_tools'], 2)) for r in rows))
