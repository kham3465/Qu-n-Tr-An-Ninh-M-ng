"""Cross-check Slither alerts against findings from other analyzers.

Usage:
  python scripts/tool_crosscheck.py collect <workdir>   # build tool_findings.json
  python scripts/tool_crosscheck.py                     # build tool_check.csv and print stats

<workdir> layout: subset.json, raw/<tool>/<name>.json (smartbugs-results),
orig/<address>.sol (smartbugs-wild), ck3/<category>__<file>.jsonl (Conkas).
"""
import collections, csv, difflib, json, os, re, sys

OUT = 'data/labels/v2_draft/'
SRC = 'data/raw/smartbugs-curated/'

RE = {'State change after external call', 'Re-Entrancy Vulnerability.', 'reentrancy_bug', 'DAO',
      'Potential reentrancy vulnerability', 'Reentrancy multi-million ether bug', 'Reentrancy'}
WEAK_R = {'Message call to external contract', 'SOLIDITY_CALL_WITHOUT_DATA', 'DAOConstantGas'}
UC = {'Unchecked CALL return value', 'UnhandledException', 'SOLIDITY_UNCHECKED_CALL', 'SOLIDITY_SEND',
      'Returned value at CALL instruction is not used', 'Unchecked Low Level Call'}
TX = {'Use of tx.origin', 'SOLIDITY_TX_ORIGIN', 'Warning ORIGIN instruction used'}
SD = {'Unchecked SUICIDE', 'Reachable SELFDESTRUCT', 'is_suicidal_vulnerable'}
ES = {'Ether send', 'UnrestrictedEtherFlow', 'Reachable ether leak to sender',
      'Reachable ether leak to sender via argument', 'is_prodigal_vulnerable'}
DC = {'Call data forwarded with delegatecall()', 'DELEGATECALL to a user-supplied address',
      'Delegatecall to user controlled address', 'Delegatecall to user controlled function'}
AR = {'SOLIDITY_ARRAY_LENGTH_MANIPULATION', 'UnrestrictedWrite'}
CAP = {'mythril': RE | UC | TX | SD | ES | DC, 'oyente': RE, 'osiris': RE, 'securify': RE | UC | ES | AR,
       'smartcheck': UC | TX | AR, 'manticore': RE | UC | TX | SD | ES | DC, 'maian': SD | ES, 'conkas': RE | UC}


def kinds(det):
    if det.startswith('reentrancy'):
        return RE
    return {'tx-origin': TX, 'suicidal': SD, 'arbitrary-send-eth': ES, 'controlled-delegatecall': DC,
            'controlled-array-length': AR}.get(det, UC)


def jl(p):
    return [json.loads(l) for l in open(p, encoding='utf-8') if l.strip()]


def norm_lines(p):
    t = open(p, 'rb').read().decode('utf-8', 'replace').replace('\r\n', '\n')
    return [re.sub(r'\s+', '', l) for l in t.split('\n')]


def parse(t, a):
    if t == 'mythril':
        return [(r['title'].strip(), r.get('lineno')) for r in a.get('issues') or []]
    if t in ('oyente', 'osiris'):
        return [(r['message'].strip(), r.get('line')) for c in a for r in c.get('errors') or []]
    if t == 'manticore':
        return [(r['name'].strip(), r.get('line')) for c in a for r in c]
    if t == 'maian':
        return [(v, None) for v in a if a[v]]
    if t == 'securify':
        return [(v, l + 1) for f in a.values() for v, r in f['results'].items() for l in r['violations']]
    return [(r['name'].strip(), r.get('line')) for r in a]


def collect(d, alerts):
    d = d.rstrip('/\\') + '/'
    sub = json.load(open(d + 'subset.json'))
    res = {}
    for s in sorted({x['source'] for x in alerts}):
        n = os.path.basename(s)[:-4]
        tools, skip = {}, {}
        if s in sub:
            m = {}
            if sub[s]['ds'] == 'icse20':
                sm = difflib.SequenceMatcher(None, norm_lines(d + f'orig/{n}.sol'), norm_lines(SRC + s), autojunk=False)
                for b in sm.get_matching_blocks():
                    m.update({b.a + k + 1: b.b + k + 1 for k in range(b.size)})

            def tr(l):
                if not isinstance(l, int) or l <= 0:
                    return None
                if m:
                    k = l if l in m else min(m, key=lambda k: abs(k - l))
                    return l + m[k] - k
                return l - 1 if n == 'unchecked_return_value' else l

            for t in CAP:
                p = d + f'raw/{t}/{n}.json'
                if t == 'conkas' or not os.path.exists(p):
                    continue
                a = json.load(open(p, encoding='utf-8')).get('analysis')
                if a is None or (not a and t in ('oyente', 'osiris', 'securify')):
                    continue
                if t == 'mythril' and a.get('error'):
                    continue
                if t == 'oyente':
                    bad = [c['name'] for c in a if c.get('evm_code_coverage') in ('0/0', '0.0%')]
                    if bad:
                        skip[t] = bad
                tools[t] = sorted({(v, tr(l)) for v, l in parse(t, a) if v in CAP[t] | WEAK_R}, key=str)
        k = s.split('/', 1)[1].replace('/', '__')
        recs = [json.loads(l) for l in open(d + f'ck3/{k}.jsonl', encoding='utf-8', errors='replace') if l.startswith('{')]
        ok = [r for r in recs if 'v' in r]
        if ok:
            tools['conkas'] = sorted({(v, l) for r in ok for v, l, _ in r['v']}, key=str)
        res[s] = {'tools': tools, 'skipped': skip, 'conkas_contracts': sorted(r['c'] for r in ok)}
    json.dump(res, open(OUT + 'tool_findings.json', 'w', encoding='utf-8'), indent=1)


def loc(x):
    rx = r'\.sol#(\d+)(?:-(\d+))?\)'
    desc = x['description']
    a, b = re.findall(rx, desc)[0]
    rest = re.findall(rx, desc.split('can be used in cross function')[0])[1:]
    if 'can be used in cross function' in desc:
        rest = rest[:-1]
    return int(a), int(b or a), {int(p) for p, q in rest if not q or int(q) - int(p) < 4}


def hits(x, F, K):
    a, b, pts = loc(x)
    exact = x['family'] == 'C' or x['detector'] in ('tx-origin', 'controlled-array-length')
    out = {}
    for t, fs in F['tools'].items():
        for v, l in fs:
            if v not in K:
                continue
            if not l:
                if t == 'maian':
                    out.setdefault(t, set()).add(v + ' (cả file)')
                continue
            near, inside = any(abs(l - p) <= 1 for p in pts), a <= l <= b
            if (near or (not pts and inside)) if exact else (near or inside):
                out.setdefault(t, set()).add(f'{v}@{l}')
    return out


def main():
    alerts = jl(OUT + 'labels_v2_draft.jsonl')
    if len(sys.argv) > 2 and sys.argv[1] == 'collect':
        collect(sys.argv[2], alerts)
    F = json.load(open(OUT + 'tool_findings.json', encoding='utf-8'))
    hold = set(json.load(open('data/labels/holdout_sources.json', encoding='utf-8'))['sources'])
    rows = []
    for i, x in enumerate(alerts):
        f, K = F[x['source']], kinds(x['detector'])
        c = re.match(r'(?:Reentrancy in )?(\w+)', x['description']).group(1)
        h = hits(x, f, K)
        cap = [t for t in CAP if t in h or (t in f['tools'] and CAP[t] & K and c not in f['skipped'].get(t, [])
                                            and (t != 'conkas' or c in f['conkas_contracts']))]
        rows.append(dict(i=i, x=x, h=h, cap=cap, v1=x['label_v1'], v2=x['label'],
                         weak=hits(x, f, WEAK_R) if x['family'] == 'R' else {}))
    with open(OUT + 'tool_check.csv', 'w', newline='', encoding='utf-8-sig') as fh:
        w = csv.writer(fh)
        w.writerow(['stt', 'alert_id', 'file', 'tap', 'ho', 'detector', 'canh_bao', 'nhan_goc', 'nhan_de_xuat',
                    'so_tool_chay', 'so_tool_bao', 'ket_qua_tool', 'so_voi_nhan_de_xuat', *CAP,
                    'canh_bao_chung_R', 'ly_do_v2'])
        for r in rows:
            x, n = r['x'], len(r['h'])
            res = 'không có dữ liệu' if not r['cap'] else 'từ 2 tool báo' if n >= 2 else '1 tool báo' if n else 'không tool nào báo'
            ag = '' if not r['cap'] or r['v2'] == 'unknown' else 'khớp' if (r['v2'] == 'keep') == bool(n) else 'lệch'
            desc = ' '.join(re.sub(r'\([^()]*\.sol#', '(#', x['description']).split())[:300]
            w.writerow([r['i'], x['alert_id'], x['source'], 'holdout' if x['source'] in hold else 'train', x['family'],
                        x['detector'], desc, r['v1'], r['v2'], len(r['cap']), n, res, ag,
                        *['; '.join(sorted(r['h'][t])) if t in r['h'] else '-' if t in r['cap'] else '' for t in CAP],
                        '; '.join(f"{t}: {', '.join(sorted(v))}" for t, v in r['weak'].items()), x['review_reason']])

    ev = [r for r in rows if r['cap']]
    print('covered', len(ev), '/', len(rows), {t: sum(t in f['tools'] for f in F.values()) for t in CAP})
    groups = {'all': lambda r: True, **{f: (lambda r, f=f: r['x']['family'] == f) for f in 'RAC'},
              'changed': lambda r: r['v1'] != r['v2'], 'holdout': lambda r: r['x']['source'] in hold}
    for key in ('v1', 'v2'):
        for k in (1, 2):
            for g, sel in groups.items():
                q = [r for r in ev if sel(r) and r[key] != 'unknown']
                c = collections.Counter((r[key], len(r['h']) >= k) for r in q)
                print(f"{key} >={k} {g:8} keep {c['keep', True]}/{c['keep', True] + c['keep', False]}"
                      f"  drop {c['drop', True]}/{c['drop', True] + c['drop', False]}"
                      f"  agree {c['keep', True] + c['drop', False]}/{len(q)}")
    for t in CAP:
        for f in 'RAC':
            q = [r for r in ev if t in r['cap'] and r['x']['family'] == f]
            if q:
                print(t, f, ' '.join(f"{lb} {sum(t in r['h'] for r in q if r['v2'] == lb)}/{sum(r['v2'] == lb for r in q)}"
                                     for lb in ('keep', 'drop')))
    print('unknown', sorted(collections.Counter((r['x']['family'], min(len(r['h']), 2)) for r in ev if r['v2'] == 'unknown').items()))
    if '-v' in sys.argv:
        for r in rows:
            n = len(r['h'])
            if r['v1'] != r['v2'] or (r['v2'] == 'keep' and not n) or (r['v2'] == 'drop' and n >= 2) or not r['cap']:
                print(r['i'], os.path.basename(r['x']['source'])[:12], r['x']['detector'], r['v1'], '->', r['v2'],
                      f"{n}/{len(r['cap'])}", ','.join(r['h']))


if __name__ == '__main__':
    main()
