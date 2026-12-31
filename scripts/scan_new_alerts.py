"""Scan SmartBugs Curated for R/A/C candidates that no existing Slither alert covers.

Run with the Python interpreter that has Slither installed:
  python scripts/scan_new_alerts.py <workdir> extract   # per-function facts -> <workdir>/facts
  python scripts/scan_new_alerts.py <workdir> scan      # candidates -> <workdir>/new_candidates.csv

<workdir>/src holds the sources named <category>__<file>.sol (see rescan_curated.py).
Candidates are leads for manual review; this script never changes labels.
"""
import collections, csv, glob, json, logging, os, re, subprocess, sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tool_crosscheck import OUT, SRC, jl, loc

key = lambda s: s.split('/', 1)[1].replace('/', '__')
solc = lambda v: os.path.expanduser(f'~/.solc-select/artifacts/solc-{v}/solc-{v}')
PRIV = re.compile(r'own|admin|creat|auth|master|manag|wizard|benef|operator|role|white', re.I)


def ln(o):
    lines = getattr(getattr(o, 'source_mapping', None), 'lines', None)
    return lines[0] if lines else 0


def extract_one(path, out, ver):
    logging.disable(logging.CRITICAL)
    from slither import Slither
    from slither.slithir.operations import HighLevelCall, LibraryCall, LowLevelCall, Send, SolidityCall, Transfer
    sl = Slither(path, solc=solc(ver))
    res, seen = [], set()
    for c in sl.contracts_derived + [c for c in sl.contracts if c not in sl.contracts_derived]:
        for f in list(c.functions) + list(c.modifiers):
            k = (f.contract_declarer.name, f.full_name, ln(f))
            if not f.is_implemented or f.is_constructor or f.is_shadowed or k in seen:
                continue
            seen.add(k)
            try:
                prot = bool(f.is_protected())
            except Exception:
                prot = None
            calls = []
            for n in f.nodes:
                for ir in n.irs:
                    if isinstance(ir, LibraryCall):
                        continue
                    if isinstance(ir, LowLevelCall):
                        kind = 'll:' + str(ir.function_name)
                    elif isinstance(ir, Send):
                        kind = 'send'
                    elif isinstance(ir, Transfer):
                        kind = 'transfer'
                    elif isinstance(ir, HighLevelCall):
                        kind = 'hl:' + str(ir.function_name)
                    elif isinstance(ir, SolidityCall) and re.match(r'(selfdestruct|suicide)', str(ir.function)):
                        kind = 'selfdestruct'
                    else:
                        continue
                    view = bool(getattr(ir.function, 'view', False) or getattr(ir.function, 'pure', False)) \
                        if isinstance(ir, HighLevelCall) else False
                    calls.append(dict(kind=kind, line=ln(n), expr=str(n.expression), dest=str(getattr(ir, 'destination', '')),
                                      value=str(getattr(ir, 'call_value', '') or ''), view=view))
            res.append(dict(name=f.full_name, start=ln(f), end=(f.source_mapping.lines or [0])[-1], vis=f.visibility,
                            mod=type(f).__name__, mods=[m.full_name for m in f.modifiers], prot=prot,
                            view=bool(f.view or f.pure), calls=calls, params=[p.name for p in f.parameters],
                            writes=[[v.name, ln(n), str(n.expression)] for n in f.nodes for v in n.state_variables_written],
                            conds=[str(n.expression) for n in f.nodes if n.contains_if() or n.contains_require_or_assert()],
                            allw=sorted(v.name for v in f.all_state_variables_written()),
                            icalls=sorted({getattr(i, 'function', i).full_name for i in f.internal_calls
                                           if hasattr(getattr(i, 'function', i), 'full_name')})))
    json.dump(res, open(out, 'w'))


def extract(W):
    os.makedirs(W + 'facts', exist_ok=True)
    VER = {key(r['file']): r['compiled version'] for r in csv.DictReader(open(SRC + 'versions.csv', encoding='utf-8'))}

    def run(p):
        k = os.path.basename(p)
        out = W + 'facts/' + k + '.json'
        err = ''
        for v in dict.fromkeys([VER.get(k, ''), '0.4.25', '0.4.26', '0.4.24', '0.4.19', '0.4.11', '0.4.9', '0.5.17']):
            if os.path.exists(out):
                return
            if not v or not os.path.exists(solc(v)):
                continue
            r = subprocess.run([sys.executable, os.path.abspath(__file__), W, 'one', p, out, v], capture_output=True)
            err = r.stderr.decode('utf-8', 'replace')[-500:]
        if not os.path.exists(out):
            open(out + '.err', 'w', encoding='utf-8').write(err)

    with ThreadPoolExecutor(7) as ex:
        list(ex.map(run, sorted(glob.glob(W + 'src/*.sol'), key=os.path.getsize, reverse=True)))
    print(len(glob.glob(W + 'facts/*.json')), 'files analysed;', glob.glob(W + 'facts/*.err'))


def strip(text):
    text = re.sub(r'/\*.*?\*/', lambda m: '\n' * m.group().count('\n'), text, flags=re.S)
    return [l.split('//')[0] for l in text.split('\n')]


def scan(W):
    by = collections.defaultdict(list)
    for x in jl(OUT + 'labels_v2_draft.jsonl'):
        by[x['source']].append(x)

    def covered(s, fam, a, b, pts):
        for x in by[s]:
            if ('A' if x['detector'] == 'controlled-delegatecall' else x['family']) != fam:
                continue
            p, q, ps = loc(x)
            if any(abs(u - v) <= 1 for u in ps for v in pts):
                return True
            if fam != 'C' and x['detector'] not in ('controlled-array-length', 'tx-origin') and \
                    ((p <= a and b <= q) or (a <= p and q <= b)):
                return True
        return False

    rows = []
    for e in json.load(open(SRC + 'vulnerabilities.json', encoding='utf-8')):
        s = e['path']
        p = W + 'facts/' + key(s) + '.json'
        if not os.path.exists(p):
            continue
        F = json.load(open(p))
        L = strip(open(W + 'src/' + key(s), encoding='utf-8').read())
        idx = {f['name']: f for f in F}

        def add(fam, rule, f, line, code):
            if not covered(s, fam, f['start'] if f else line, f['end'] if f else line, [line]):
                rows.append(dict(file=s, family=fam, rule=rule, function=f['name'] if f else '', line=line, code=code.strip()[:140]))

        def at(i):
            return next((f for f in F if f['start'] <= i <= f['end']), None)

        def reach(f, seen=None):
            seen = seen if seen is not None else {f['name']}
            out = [f]
            for n in f['icalls']:
                if n in idx and n not in seen:
                    seen.add(n)
                    out += reach(idx[n], seen)
            return out

        for i, t in enumerate(L, 1):
            f = at(i)
            if re.search(r'\.(call|callcode|delegatecall)(\s*\.\s*(value|gas)\s*\([^()]*\))+\s*;', t):
                add('C', 'call-missing-parentheses', f, i, t)
            m = re.search(r'(\w+)\s*=\s*[^=;]*\.(send|call|callcode|delegatecall)\s*[.(]', t)
            if m and f and not re.search(r'require|assert|\bif\b', t):
                rest = '\n'.join(L[i:f['end']])
                rest = re.sub(r'\b' + m.group(1) + r'\s*=(?!=)', '', rest)
                if not re.search(r'\b' + m.group(1) + r'\b', rest):
                    add('C', 'stored-result-unused', f, i, t)
            if re.search(r'tx\.origin\s*[!=]=|[!=]=\s*tx\.origin', t) and not re.search(r'msg\.sender', t):
                add('A', 'tx-origin-auth', f, i, t)

        guard, dest = set(), set()
        for f in F:
            for c in f['conds']:
                for g in re.findall(r'(?:msg\.sender|tx\.origin)\s*[!=]=\s*(\w+)|(\w+)(?:\[[^\]]*\])?\s*[!=]=\s*(?:msg\.sender|tx\.origin)', c):
                    guard |= {v for v in g if v}
            for c in f['calls']:
                dest |= set(re.findall(r'[A-Za-z_]\w*', c['expr'].split('.')[0]))
        body = '\n'.join(L)
        for f in F:
            if f['vis'] not in ('public', 'external') or f['view'] or f['mod'] == 'Modifier':
                continue
            R = reach(f)
            calls = [c for g in R for c in g['calls']]
            gas = [c for c in calls if c['kind'].startswith('ll:') or (c['kind'].startswith('hl:') and not c['view'])]
            if gas and f['allw'] and not covered(s, 'R', f['start'], f['end'], [c['line'] for c in gas]):
                add('R', 'external-call-with-state-write', f, gas[0]['line'], gas[0]['expr'])
            if f['prot']:
                continue
            for g in R:
                for v, l, w in g['writes']:
                    if (v in guard or v in dest or PRIV.search(v)) and '[msg.sender]' not in w and re.search(r'(?<![-+*/<>!=])=(?!=)', w):
                        add('A', 'unprotected-privileged-write', f, l, w)
                        break
            for c in calls:
                if c['kind'] in ('send', 'transfer', 'selfdestruct') or (c['kind'].startswith('ll:') and c['value']):
                    if not covered(s, 'A', f['start'], f['end'], [d['line'] for d in calls]):
                        add('A', 'unprotected-payout', f, c['line'], c['expr'])
                    break
            if 'transferFrom(address,address,uint256)' in body:
                for c in f['calls']:
                    m = re.search(r'\.call\(\s*[^,]+,\s*(\w+)\s*,', c['expr'])
                    if c['kind'] == 'll:call' and m and m.group(1) in f['params']:
                        add('A', 'arbitrary-from-transferFrom', f, c['line'], c['expr'])
    with open(W + 'new_candidates.csv', 'w', newline='', encoding='utf-8-sig') as fh:
        w = csv.DictWriter(fh, fieldnames=['file', 'family', 'rule', 'function', 'line', 'code'])
        w.writeheader()
        w.writerows(rows)
    for k, n in sorted(collections.Counter((r['family'], r['rule']) for r in rows).items()):
        print(*k, n)


if __name__ == '__main__':
    W, step = sys.argv[1].rstrip('/\\') + '/', sys.argv[2]
    if step == 'one':
        extract_one(*sys.argv[3:])
    else:
        {'extract': extract, 'scan': scan}[step](W)
