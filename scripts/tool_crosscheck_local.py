"""Cross-check Slither alerts with locally run tools: solc, Solhint, Semgrep, sb-heists.

Usage:
  python scripts/tool_crosscheck_local.py collect <workdir>
  python scripts/tool_crosscheck_local.py
"""
import collections, csv, json, os, re, subprocess, sys
sys.path.insert(0, os.path.dirname(__file__))
from tool_crosscheck import OUT, SRC, jl, loc

FAM = {'reentrancy': 'R', 'access_control': 'A', 'unchecked_low_level_calls': 'C'}
DATA = OUT + 'tool_findings_local.json'


def key(s):
    return s.split('/', 1)[1].replace('/', '__')


def collect(d):
    d = d.rstrip('/\\') + '/'
    st = json.load(open(d + 'static.json'))
    res = {s: {'solc': v['solc'] if v['ast'] else None, 'solhint': v['solhint'], 'semgrep': []} for s, v in st.items()}
    byk = {key(s): s for s in res}
    for s, v in res.items():
        if v['solc'] is None:  # solc 0.4.25 fails to compile but still emits warnings
            exe = os.path.expanduser('~/.solc-select/artifacts/solc-0.4.25/solc-0.4.25')
            err = subprocess.run([exe, d + 'src/' + key(s)], capture_output=True).stderr.decode('utf-8', 'replace')
            ls = [int(m) for m in re.findall(r':(\d+):\d+: Warning: Return value of low-level calls not used', err)]
            v['solc'] = ls or None
    for r in json.load(open(d + 'semgrep.json', encoding='utf-8'))['results']:
        res[byk[os.path.basename(r['path'].replace('\\', '/'))]]['semgrep'].append(
            [r['check_id'].split('.')[-1], r['start']['line']])
    passed = collections.defaultdict(list)
    for t in json.load(open(d + 'heists_res.json', encoding='utf-8'))['passes']:
        cat, f = t['file'].replace('\\', '/').split('/')[-2:]
        if not t['title'].startswith('functional check'):
            passed[f'dataset/{cat}/{f[:-8]}.sol'].append(t['title'])
    why = {}
    for line in open(d + 'sb-heists/not-exploitable.md', encoding='utf-8'):
        c = [x.strip() for x in line.strip().strip('|').split('|')]
        if len(c) == 4 and c[1].endswith('.sol'):
            cat = c[0].replace(' ', '_')
            why[f'dataset/{cat}/{c[1]}'] = c[2] + (f': {c[3]}' if c[3] else '')
    for s, v in res.items():
        v['heists'] = {'passed': passed.get(s, []), 'reason': why.get(s, '')}
    json.dump(res, open(DATA, 'w', encoding='utf-8'), indent=1)


def main():
    if len(sys.argv) > 2 and sys.argv[1] == 'collect':
        collect(sys.argv[2])
    A = jl(OUT + 'labels_v2_draft.jsonl')
    F = json.load(open(DATA, encoding='utf-8'))
    V = {e['path']: e['vulnerabilities'] for e in json.load(open(SRC + 'vulnerabilities.json', encoding='utf-8'))}
    hold = set(json.load(open('data/labels/holdout_sources.json', encoding='utf-8'))['sources'])
    rows = []
    for i, x in enumerate(A):
        f, det, fam = F[x['source']], x['detector'], x['family']
        a, b, pts = loc(x)
        near = lambda l: any(abs(l - p) <= 1 for p in pts)
        inside = lambda l: near(l) or a <= l <= b
        pick = lambda fs, rule, ok: '; '.join(sorted({f'{r}@{l}' for r, l in fs if r == rule and ok(l)})) or '-'
        solc = solhint = semgrep = heist = ''
        if fam == 'C':
            if f['solc'] is not None:
                solc = '; '.join(f'warning@{l}' for l in sorted(set(f['solc'])) if near(l)) or '-'
            if det == 'unchecked-send':
                solhint = pick(f['solhint'], 'check-send-result', near)
            if det == 'unchecked-lowlevel':
                semgrep = pick(f['semgrep'], 'external-call-return-value-not-checked', near)
        elif fam == 'R':
            solhint = pick(f['solhint'], 'reentrancy', inside)
        elif det == 'tx-origin':
            solhint = pick(f['solhint'], 'avoid-tx-origin', near)
            semgrep = pick(f['semgrep'], 'tx-origin-authentication', near)
        elif det == 'suicidal':
            semgrep = pick(f['semgrep'], 'accessible-selfdestruct', inside)
        # sb-heists only speaks about the vulnerability annotated by SmartBugs Curated
        lines = [l for v in V[x['source']] if FAM.get(v['category']) == fam for l in v['lines']]
        hit = [l for l in lines if (near(l) if fam == 'C' or det == 'tx-origin' else inside(l))]
        if hit:
            h = f['heists']
            fn = re.match(r'(?:Reentrancy in )?\w+(?:\.(\w+))?', x['description']).group(1) or ''
            ok = h['passed']
            if fam == 'C' and len(set(lines)) > 1:
                ok = [t for t in ok if (fn and fn + '()' in t) or any(f'line {l}' in t for l in hit)]
            if ok:
                heist = 'khai thác được'
            elif h['passed']:
                heist = 'không rõ (file có nhiều dòng lỗi)'
            elif h['reason'].startswith('not exploitable'):
                heist = 'không khai thác được (' + h['reason'].split(': ', 1)[-1] + ')'
            elif h['reason']:
                heist = f"chưa có test ({h['reason']})"
        rows.append(dict(i=i, x=x, solc=solc, solhint=solhint, semgrep=semgrep, heist=heist))
    with open(OUT + 'tool_check_local.csv', 'w', newline='', encoding='utf-8-sig') as fh:
        w = csv.writer(fh)
        w.writerow(['stt', 'alert_id', 'file', 'tap', 'ho', 'detector', 'nhan_goc', 'nhan_de_xuat',
                    'solc', 'solhint', 'semgrep', 'sb_heists'])
        for r in rows:
            x = r['x']
            w.writerow([r['i'], x['alert_id'], x['source'], 'holdout' if x['source'] in hold else 'train', x['family'],
                        x['detector'], x['label_v1'], x['label'], r['solc'], r['solhint'], r['semgrep'], r['heist']])
    for t in ('solc', 'solhint', 'semgrep'):
        for fam in 'RAC':
            for k in ('label_v1', 'label'):
                c = collections.Counter((r['x'][k], r[t] != '-') for r in rows if r[t] and r['x']['family'] == fam)
                if c:
                    print(t, fam, k, ' '.join(f'{l} {c[l, True]}/{c[l, True] + c[l, False]}' for l in ('keep', 'drop', 'unknown')))
    c = collections.Counter((r['x']['family'], r['heist'].split(' (')[0], r['x']['label_v1'], r['x']['label']) for r in rows if r['heist'])
    for k, n in sorted(c.items()):
        print(k, n)
    if '-v' in sys.argv:
        for r in rows:
            x = r['x']
            if r['heist'] and (x['family'] != 'C' or r['heist'].startswith('không rõ')) or x['label'] != x['label_v1']:
                print(r['i'], os.path.basename(x['source'])[:16], x['detector'], x['label_v1'], '->', x['label'],
                      '|', r['solc'], '|', r['solhint'], '|', r['heist'])


if __name__ == '__main__':
    main()
