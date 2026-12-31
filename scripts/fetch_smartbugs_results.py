"""Fetch published ICSE 2020 tool results for all SmartBugs Curated files.

Usage: python scripts/fetch_smartbugs_results.py <dir with results_*.json> <out.json>
"""
import difflib, json, os, re, sys, urllib.request
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.dirname(__file__))
from tool_crosscheck import CAP, WEAK_R, SRC, norm_lines, parse

d, out = sys.argv[1].rstrip('/\\') + '/', sys.argv[2]
C = json.load(open(d + 'results_curated.json', encoding='utf-8'))
W = json.load(open(d + 'results_wild.json', encoding='utf-8'))
files = sorted(e['path'] for e in json.load(open(SRC + 'vulnerabilities.json', encoding='utf-8')))


def get(url, p):
    if not os.path.exists(p):
        os.makedirs(os.path.dirname(p), exist_ok=True)
        for _ in range(3):
            try:
                b = urllib.request.urlopen(url, timeout=40).read()
                open(p, 'wb').write(b)
                break
            except Exception:
                pass
    return p if os.path.exists(p) else None


def one(s):
    n = os.path.basename(s)[:-4]
    if n in C:
        ds, r = 'curated', C[n]
    elif n in W:
        ds, r = 'icse20', W[n]
    else:
        return s, None
    m = {}
    if ds == 'icse20':
        o = get(f'https://raw.githubusercontent.com/smartbugs/smartbugs-wild/master/contracts/{n}.sol', d + f'orig/{n}.sol')
        sm = difflib.SequenceMatcher(None, norm_lines(o), norm_lines(SRC + s), autojunk=False)
        for b in sm.get_matching_blocks():
            m.update({b.a + k + 1: b.b + k + 1 for k in range(b.size)})

    def tr(l):
        if not isinstance(l, int) or l <= 0:
            return None
        if m:
            k = l if l in m else min(m, key=lambda k: abs(k - l))
            return l + m[k] - k
        return l - 1 if n == 'unchecked_return_value' else l

    tools = {}
    for t in CAP:
        if t not in r['tools']:
            continue
        p = get(f'https://raw.githubusercontent.com/smartbugs/smartbugs-results/master/results/{t}/{ds}/{n}/result.json',
                d + f'raw/{t}/{n}.json')
        if not p:
            continue
        a = json.load(open(p, encoding='utf-8')).get('analysis')
        if a is None or (not a and t in ('oyente', 'osiris', 'securify')) or (t == 'mythril' and a.get('error')):
            continue
        tools[t] = sorted({(v, tr(l)) for v, l in parse(t, a)}, key=str)
    return s, tools


with ThreadPoolExecutor(12) as ex:
    res = {s: t for s, t in ex.map(one, files) if t is not None}
json.dump(res, open(out, 'w'))
print(len(res), 'files with published results')
