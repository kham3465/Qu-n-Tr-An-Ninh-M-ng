"""Independent multi-model review of the Slither alert labels.

  python scripts/multi_ai_review.py run <provider> <model>    # blind vote by one model
  python scripts/multi_ai_review.py judge <provider> <model>  # adjudicate disputed alerts
  python scripts/multi_ai_review.py add <name> <file>...      # import answers to inputs/pack*.txt
  python scripts/multi_ai_review.py merge                     # votes + evidence -> review_multi.csv

Providers: anthropic, openai, gemini, openrouter. Keys come from ANTHROPIC_API_KEY, OPENAI_API_KEY,
GEMINI_API_KEY, OPENROUTER_API_KEY. `run` and `judge` resume from saved votes.

Decision rule: with at least 3 blind reviewers, an alert is settled when all of them agree with the
v2 draft. Every other alert goes to adjudication; with at least 2 adjudicators the majority of all
votes (blind + adjudicators) decides. The v2 draft and the earlier FPShield runs have no vote.
"""
import collections, csv, json, os, random, re, sys, time, urllib.error, urllib.request
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tool_crosscheck import CAP, OUT as V2, SRC, jl, loc

D = 'data/labels/v2_multi/'
FAM = {'reentrancy': 'R', 'access_control': 'A', 'unchecked_low_level_calls': 'C'}
API = {'openai': ('https://api.openai.com/v1', 'OPENAI_API_KEY'),
       'gemini': ('https://generativelanguage.googleapis.com/v1beta/openai', 'GEMINI_API_KEY'),
       'openrouter': ('https://openrouter.ai/api/v1', 'OPENROUTER_API_KEY')}
MIN_BLIND, MIN_JUDGE = 3, 2

TASK = """You are an independent reviewer labeling static-analysis alerts for a defensive smart-contract triage dataset.
Label EVERY alert [n] as keep or drop strictly according to the criteria below, based on the actual source code.
Do not decide from the detector name alone. For R and A alerts check who can call the function (including callers
of internal functions and modifiers), who controls the callee, whether state is inconsistent during the call,
cross-function reentrancy, guards, shadowed state variables and unreachable paths. For controlled-array-length,
inspect every place that array's length is changed.
Reply with one JSON object per line, one line per alert, and nothing else:
{"n": <int>, "label": "keep"|"drop", "conf": "high"|"low", "reason": "<one short sentence in Vietnamese citing line numbers>"}

"""
JUDGE = """Reviewers disagreed on the alerts below. You get their arguments (anonymous, shuffled) and external evidence.
Decide each alert yourself from the source code and the criteria. Analyzer output is noisy and Curated annotates
only one category per file. sb-heists requires exploitability, which family C does not.

"""


def clean(t):
    t = re.sub(r'"(?:\\.|[^"\\\n])*"|\'(?:\\.|[^\'\\\n])*\'|//[^\n]*|/\*.*?\*/',
               lambda m: m.group() if m.group()[0] in '"\'' else re.sub(r'[^\n]', '', m.group()), t, flags=re.S)
    return re.sub(r'(?<=\S)[ \t]{20,}', ' ', t)  # expose code hidden behind long runs of spaces


def desc(x, n=1500):
    d = ' '.join(re.sub(r'\([^()]*\.sol#', '(#', x['description']).split())
    return d if len(d) <= n else d[:n] + ' ...'


def source(s):
    return clean(open(SRC + s, encoding='utf-8', errors='replace').read()).split('\n')


def batches(A, ids, extra=None):
    by = collections.defaultdict(list)
    for i in ids:
        by[A[i]['source']].append(i)
    files = sorted(by)
    random.Random(7).shuffle(files)
    for k, s in enumerate(files):
        code = '\n'.join(f'{i}: {l.rstrip()}' for i, l in enumerate(source(s), 1) if l.strip())
        for j in range(0, len(by[s]), 15):
            part = by[s][j:j + 15]
            al = '\n'.join(f"[{i}] {A[i]['detector']} ({A[i]['family']}): {desc(A[i])}" + (extra(i) if extra else '') for i in part)
            yield {'batch': f'f{k:03d}_{j}', 'ids': part, 'text': f'ALERTS\n{al}\n\nSOURCE\n{code}'}


def criteria():
    c = open(V2 + 'criteria.md', encoding='utf-8').read()
    return re.sub(r'\nCURATED annotations.*\n', '\nJudge from the source code only.\n', c).replace(' (SmartBugs Curated)', '')


def post(url, headers, body):
    for t in range(5):
        try:
            req = urllib.request.Request(url, json.dumps(body).encode(), {'content-type': 'application/json', **headers})
            return json.load(urllib.request.urlopen(req, timeout=600))
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 502, 503, 529) or t == 4:
                raise RuntimeError(f'HTTP {e.code}: {e.read()[:300]!r}')
        except OSError:
            if t == 4:
                raise
        time.sleep(10 * (t + 1))


def ask(provider, model, system, user):
    if provider == 'anthropic':
        r = post('https://api.anthropic.com/v1/messages',
                 {'x-api-key': os.environ['ANTHROPIC_API_KEY'], 'anthropic-version': '2023-06-01'},
                 {'model': model, 'max_tokens': 16000, 'system': system, 'messages': [{'role': 'user', 'content': user}]})
        return ''.join(b.get('text') or '' for b in r['content'])
    base, key = API[provider]
    r = post(base + '/chat/completions', {'authorization': 'Bearer ' + os.environ[key]},
             {'model': model, 'messages': [{'role': 'system', 'content': system}, {'role': 'user', 'content': user}]})
    return r['choices'][0]['message']['content'] or ''


def parse(text):
    out, dec = {}, json.JSONDecoder()
    for m in re.finditer(r'\{\s*"n"', text):
        try:
            r = dec.raw_decode(text, m.start())[0]
            if r.get('label') in ('keep', 'drop'):
                out[int(r['n'])] = {'n': int(r['n']), 'label': r['label'], 'conf': r.get('conf', ''), 'reason': r.get('reason', '')}
        except (ValueError, TypeError):
            pass
    return out


def fname(kind, name):
    os.makedirs(D + kind, exist_ok=True)
    return D + kind + '/' + re.sub(r'[^\w.-]', '_', name) + '.jsonl'


def collect(provider, model, system, B, out):
    done = {r['n'] for r in jl(out)} if os.path.exists(out) else set()
    todo = [b for b in B if not set(b['ids']) <= done]

    def one(b):
        got = {}
        for _ in range(3):
            got.update({i: r for i, r in parse(ask(provider, model, system, b['text'])).items() if i in b['ids']})
            if len(got) == len(b['ids']):
                return list(got.values())
        print('incomplete', b['batch'], sorted(set(b['ids']) - set(got)))
        return list(got.values())

    with ThreadPoolExecutor(4) as ex, open(out, 'a', encoding='utf-8') as fh:
        for rows in ex.map(one, todo):
            fh.writelines(json.dumps(r, ensure_ascii=False) + '\n' for r in rows if r['n'] not in done)
            fh.flush()
    print(len({r['n'] for r in jl(out)}), 'votes in', out)


def run(provider, model):
    A = jl(V2 + 'labels_v2_draft.jsonl')
    collect(provider, model, TASK + criteria(), list(batches(A, range(len(A)))), fname('votes', model))


def add(name, *files):
    n = len(jl(V2 + 'labels_v2_draft.jsonl'))
    out = fname('votes', name)
    got = {r['n']: r for r in jl(out)} if os.path.exists(out) else {}
    for f in files:
        got.update({i: r for i, r in parse(open(f, encoding='utf-8-sig').read()).items() if 0 <= i < n})
    with open(out, 'w', encoding='utf-8') as fh:
        fh.writelines(json.dumps(got[i], ensure_ascii=False) + '\n' for i in sorted(got))
    print(len(got), '/', n, 'votes in', out)


def votes(kind, key='n'):
    d = D + kind
    return {f[:-6]: {r[key]: r for r in jl(f'{d}/{f}')} for f in sorted(os.listdir(d)) if f.endswith('.jsonl')} if os.path.isdir(d) else {}


def blind(n):
    R = votes('votes')
    for m in [m for m in R if len(R[m]) < n]:
        print('skipping incomplete reviewer', m, len(R.pop(m)), '/', n)
    return R


def kappa(M):
    """Fleiss' kappa for binary votes; M is a list of rows of 0/1."""
    n = len(M[0])
    p = sum(map(sum, M)) / (len(M) * n)
    po = sum((k * (k - 1) + (n - k) * (n - k - 1)) / (n * (n - 1)) for k in map(sum, M)) / len(M)
    pe = p * p + (1 - p) ** 2
    return (po - pe) / (1 - pe)


def evidence(A):
    """Per alert: external evidence as [(source, label it supports, strength)] plus raw fields."""
    V = {e['path']: e['vulnerabilities'] for e in json.load(open(SRC + 'vulnerabilities.json', encoding='utf-8'))}
    rd = lambda f: list(csv.DictReader(open(V2 + f, encoding='utf-8-sig')))
    T, S = rd('tool_check.csv'), rd('tool_check_local.csv')
    out = []
    for i, x in enumerate(A):
        t, s = T[i], S[i]
        assert t['alert_id'] == s['alert_id'] == x['alert_id']
        a, b, pts = loc(x)
        exact = x['family'] == 'C' or x['detector'] == 'controlled-array-length'
        cur = any(any(abs(l - p) <= 1 for p in pts) or (not exact and a <= l <= b)
                  for v in V[x['source']] if FAM.get(v['category']) == x['family'] for l in v['lines'])
        nh, nr, h = int(t['so_tool_bao']), int(t['so_tool_chay']), s['sb_heists']
        ev = []
        if cur:
            ev.append(('Curated', 'keep', 'strong'))
        if h == 'khai thác được':
            ev.append(('sb-heists', 'keep', 'strong'))
        elif h.startswith('không khai thác') and x['family'] != 'C':
            ev.append(('sb-heists', 'drop', 'strong'))
        if nh >= 2:
            ev.append((f'{nh} công cụ báo', 'keep', 'medium'))
        elif nh == 0 and nr >= 2:
            ev.append(('không công cụ nào báo', 'drop', 'weak'))
        if x['family'] == 'C' and s['solc']:
            ev.append(('solc', 'drop' if s['solc'] == '-' else 'keep', 'medium'))
        out.append({'ev': ev, 'tap': t['tap'], 'cur': cur, 'tools': f'{nh}/{nr}', 'heists': h,
                    'names': ','.join(k for k in CAP if t[k] not in ('', '-'))})
    return out


def disputed(A, R):
    return [i for i, x in enumerate(A) if any(R[m][i]['label'] != x['label_proposed'] for m in R)]


def judge_context(A, R):
    E = evidence(A)

    def extra(i):
        args = sorted({f"{A[i]['label_proposed']}: {A[i]['review_reason']}"} |
                      {f"{R[m][i]['label']}: {R[m][i]['reason']}" for m in R})
        random.Random(i).shuffle(args)
        e = E[i]
        return ('\n' + '\n'.join('  - ' + a for a in args) +
                f"\n  Evidence: Curated same category here={'yes' if e['cur'] else 'no'}; analyzers reporting={e['tools']}"
                f" ({e['names'] or 'none'}); sb-heists={e['heists'] or 'n/a'}")
    return extra


def judge(provider, model):
    A = jl(V2 + 'labels_v2_draft.jsonl')
    R = blind(len(A))
    if len(R) < MIN_BLIND:
        raise SystemExit(f'need at least {MIN_BLIND} complete blind reviewers, have {len(R)}')
    crit = open(V2 + 'criteria.md', encoding='utf-8').read()
    collect(provider, model, JUDGE + TASK + crit, list(batches(A, disputed(A, R), judge_context(A, R))), fname('judges', model))


def twins(A):
    """Groups of alerts with the same detector and identical function body."""
    g, cache = collections.defaultdict(list), {}
    for i, x in enumerate(A):
        L = cache.setdefault(x['source'], source(x['source']))
        a, b, _ = loc(x)
        body = re.sub(r'\s+', '', ''.join(L[a - 1:b]))
        g[x['detector'], body, re.sub(r'#\d+(-\d+)?', '', desc(x, 10 ** 6))].append(i)
    return [v for v in g.values() if len(v) > 1]


def merge():
    A = jl(V2 + 'labels_v2_draft.jsonl')
    R, J, old, E = blind(len(A)), votes('judges'), votes('prior', 'alert_id'), evidence(A)
    final, how = [], []
    for i, x in enumerate(A):
        d, v = x['label_proposed'], [R[m][i]['label'] for m in R]
        j = [J[m][i]['label'] for m in J if i in J[m]]
        k, n = (v + j).count('keep'), len(v) + len(j)
        if len(R) < MIN_BLIND:
            f, s = d, 'chua_du_ai'
        elif all(t == d for t in v):
            f, s = d, 'dong_thuan'
        elif len(j) >= MIN_JUDGE and 2 * k != n:
            f, s = ('keep' if 2 * k > n else 'drop'), 'phan_xu'
        else:
            f, s = d, 'cho_phan_xu'
        final.append(f)
        how.append(s)
    clash = set()
    for g in twins(A):
        if len({final[i] for i in g}) == 1:
            continue
        if any(how[i] == 'cho_phan_xu' for i in g):
            clash |= set(g)
            continue
        v = [o[i]['label'] for i in g for o in [*R.values(), *J.values()] if i in o]
        k = v.count('keep')
        if 2 * k == len(v):
            clash |= set(g)
        for i in g:
            final[i] = A[i]['label_proposed'] if 2 * k == len(v) else 'keep' if 2 * k > len(v) else 'drop'
            how[i] = 'gop_code_trung'

    rows, labels = [], []
    for i, x in enumerate(A):
        f, e = final[i], E[i]
        v = [R[m][i]['label'] for m in R]
        ov = [o[x['alert_id']]['decision'] for o in old.values()]
        ev = list(e['ev'])
        if ov:
            ev.append((f"{max(ov.count('keep'), ov.count('drop'))}/{len(ov)} AI cũ", 'keep' if 2 * ov.count('keep') > len(ov) else 'drop', 'ai'))
        pro = [n for n, l, _ in ev if l == f]
        con = [n for n, l, w in ev if l != f and w != 'weak']
        strong_pro = any(l == f and w == 'strong' for _, l, w in ev)
        strong_con = any(l != f and w == 'strong' for _, l, w in ev)
        ai_con = any(l != f and w == 'ai' for _, l, w in ev)
        judged = how[i] in ('phan_xu', 'gop_code_trung')
        allv = v + [J[m][i]['label'] for m in J if i in J[m]]
        tally = f"{allv.count(f)}/{len(allv)}"
        if judged and allv.count(f) < len(allv):
            con.insert(0, f"{len(allv) - allv.count(f)}/{len(allv)} phiếu AI")
        if how[i] == 'cho_phan_xu' or i in clash or strong_con or (how[i] == 'chua_du_ai' and any(t != f for t in v)) \
                or (ai_con and not strong_pro and how[i] == 'chua_du_ai') \
                or (judged and (2 * allv.count(f) - len(allv) <= 1 or f != x['label_proposed'] or how[i] == 'gop_code_trung')):
            level = 'can_xem'
        elif not judged and not con and any(l == f and w != 'ai' for _, l, w in ev):
            level = 'cao'
        else:
            level = 'trung_binh'
        reason = x['review_reason'] if f == x['label_proposed'] else next(o[i]['reason'] for o in [*J.values(), *R.values()] if o.get(i, {}).get('label') == f)
        y = {k: val for k, val in x.items() if not k.startswith('review_')}
        y.update(label=f if x['label_v1'] != 'unknown' else 'unknown', label_v2_draft=x['label_proposed'], label_proposed=f,
                 multi_votes={m: R[m][i]['label'] for m in R}, multi_judges={m: J[m][i]['label'] for m in J if i in J[m]},
                 multi_status=how[i], multi_confidence=level, evidence_for=pro, evidence_against=con,
                 review_reason=reason, review_status='ai_multi')
        labels.append(y)
        rows.append({'stt': i, 'alert_id': x['alert_id'], 'file': x['source'][8:], 'tap': e['tap'], 'ho': x['family'],
                     'detector': x['detector'], 'canh_bao': desc(x, 300), 'nhan_v1': x['label_v1'], 'nhan_v2_nhap': x['label_proposed'],
                     **{m: R[m][i]['label'] for m in R}, **{'phan_xu_' + m: J[m].get(i, {}).get('label', '') for m in J},
                     **{'cu_' + m: o[x['alert_id']]['decision'] for m, o in old.items()},
                     'curated': 'x' if e['cur'] else '', 'tool_bao': e['tools'], 'ten_tool': e['names'], 'sb_heists': e['heists'],
                     'nhan_sau_gop': f, 'so_phieu': tally, 'trang_thai': how[i], 'do_tin_cay': level, 'ung_ho': '; '.join(pro),
                     'phan_doi': '; '.join(con + (['code giống nhau nhưng khác nhãn'] if i in clash else [])),
                     'ly_do': reason, **{'ly_do_' + m: R[m][i]['reason'] for m in R},
                     **{'ly_do_phan_xu_' + m: J[m].get(i, {}).get('reason', '') for m in J},
                     **{'ly_do_cu_' + m: o[x['alert_id']]['reason'] for m, o in old.items()}, 'nhom_chot': ''})

    path = D + 'review_multi.csv'
    if os.path.exists(path):  # keep decisions the team already entered
        prev = {r['alert_id']: r.get('nhom_chot', '') for r in csv.DictReader(open(path, encoding='utf-8-sig'))}
        for r in rows:
            r['nhom_chot'] = prev.get(r['alert_id'], '')
    with open(path, 'w', newline='', encoding='utf-8-sig') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    if len(R) >= MIN_BLIND:
        with open(D + 'labels_v2_multi.jsonl', 'w', encoding='utf-8') as fh:
            fh.writelines(json.dumps(y, ensure_ascii=False) + '\n' for y in labels)

    b = lambda l: int(l == 'keep')
    draft = [b(x['label_proposed']) for x in A]
    cols = {m: [b(R[m][i]['label']) for i in range(len(A))] for m in R}
    cols.update({'cu_' + m: [b(o[x['alert_id']]['decision']) for x in A] for m, o in old.items()})
    for m, c in cols.items():
        print(f'{m}: agrees with draft {sum(p == q for p, q in zip(c, draft))}/{len(A)}, kappa {kappa(list(zip(c, draft))):.3f}')
    if len(R) > 1:
        print(f"kappa among {len(R)} blind reviewers: {kappa([list(r) for r in zip(*(cols[m] for m in R))]):.3f}")
    if len(cols) > 1:
        print(f"kappa among {len(cols)} AI sources: {kappa([list(r) for r in zip(*cols.values())]):.3f}")
    for m in R:
        for g in twins(A):
            if len({R[m][i]['label'] for i in g}) > 1:
                print(m, 'inconsistent on identical code:', g)
    print(dict(collections.Counter(how)), dict(collections.Counter(r['do_tin_cay'] for r in rows)))


if __name__ == '__main__':
    {'run': run, 'judge': judge, 'add': add, 'merge': merge}[sys.argv[1]](*sys.argv[2:])
