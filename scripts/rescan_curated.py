"""Rescan all SmartBugs Curated files with Slither, solc and (optionally) Conkas.

Usage: python scripts/rescan_curated.py <workdir> [slither|solc|conkas ...]
Conkas is expected at <conkas_dir> given by env CONKAS_DIR (with ../ckvenv).
"""
import csv, glob, json, os, re, shutil, subprocess, sys
from concurrent.futures import ThreadPoolExecutor

SRC = 'data/raw/smartbugs-curated/'
W = sys.argv[1].rstrip('/\\') + '/'
VER = {r['file']: r['compiled version'] for r in csv.DictReader(open(SRC + 'versions.csv', encoding='utf-8'))}
FILES = sorted(e['path'] for e in json.load(open(SRC + 'vulnerabilities.json', encoding='utf-8')))
key = lambda s: s.split('/', 1)[1].replace('/', '__')


def solc(v):
    return os.path.expanduser(f'~/.solc-select/artifacts/solc-{v}/solc-{v}')


def cands(s):
    t = open(SRC + s, encoding='utf-8', errors='replace').read()
    m = re.search(r'pragma\s+solidity\s*([^;]+);', t)
    pr = m.group(1).strip() if m else ''
    c = [VER.get(s, ''), '0.4.25', '0.4.26', '0.4.24', '0.4.19', '0.4.11', '0.4.9']
    if '0.5' in pr and '0.4' not in pr:
        c = [VER.get(s, ''), '0.5.17', '0.5.0']
    return [v for v in dict.fromkeys(c) if v and os.path.exists(solc(v))]


def run_solc(s):
    out = W + 'solc/' + key(s) + '.json'
    if os.path.exists(out):
        return
    code = open(SRC + s, 'rb').read().decode('utf-8', 'replace').replace('\r\n', '\n')
    open(W + 'src/' + key(s), 'w', encoding='utf-8', newline='\n').write(code)
    inp = json.dumps({"language": "Solidity", "sources": {"c.sol": {"content": code}},
                      "settings": {"outputSelection": {"*": {"": ["ast"]}}}}).encode()
    cs = cands(s)
    # prefer 0.4.25, which emits the unchecked-call warnings
    cs = sorted(cs, key=lambda v: v != '0.4.25')
    first = None
    for v in cs:
        p = subprocess.run([solc(v), '--standard-json'], input=inp, capture_output=True)
        try:
            o = json.loads(p.stdout)
        except ValueError:
            continue
        o['version'] = v
        first = first or o
        if not any(e['severity'] == 'error' for e in o.get('errors', [])):
            o['ok'] = True
            json.dump(o, open(out, 'w'))
            return
    json.dump({**(first or {}), 'ok': False}, open(out, 'w'))


def run_slither(s):
    out = W + 'slither/' + key(s) + '.json'
    if os.path.exists(out):
        return
    err = ''
    for v in cands(s)[:4]:
        try:
            p = subprocess.run(['slither', W + 'src/' + key(s), '--solc', solc(v), '--json', out, '--disable-color'],
                               capture_output=True, timeout=240)
        except subprocess.TimeoutExpired:
            err = 'timeout'
            continue
        if os.path.exists(out):
            o = json.load(open(out, encoding='utf-8'))
            if o.get('success'):
                return
            os.remove(out)
            err = str(o.get('error'))[-300:]
        else:
            err = p.stderr.decode('utf-8', 'replace')[-300:]
    open(out + '.err', 'w', encoding='utf-8').write(err)


def run_conkas(s):
    d = os.environ['CONKAS_DIR']
    out = W + 'conkas/' + key(s) + '.jsonl'
    if os.path.exists(out):
        return
    v = json.load(open(W + 'solc/' + key(s) + '.json')).get('version') or cands(s)[0]
    with open(out, 'wb') as f:
        try:
            subprocess.run([d + '/../ckvenv/Scripts/python.exe', 'drv.py', W + 'src/' + key(s), solc(v)],
                           cwd=d, stdout=f, stderr=subprocess.STDOUT, timeout=150)
        except subprocess.TimeoutExpired:
            f.write(b'\n{"timeout":1}\n')


if __name__ == '__main__':
    for d in ('src', 'solc', 'slither', 'conkas'):
        os.makedirs(W + d, exist_ok=True)
    order = sorted(FILES, key=lambda s: -os.path.getsize(SRC + s))
    for step in sys.argv[2:]:
        fn = {'solc': run_solc, 'slither': run_slither, 'conkas': run_conkas}[step]
        with ThreadPoolExecutor(7) as ex:
            list(ex.map(fn, order))
        print(step, 'done', len(glob.glob(W + step + '/*')), flush=True)
