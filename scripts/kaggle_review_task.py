"""Build a Kaggle Benchmarks task that collects blind or adjudication votes for multi_ai_review.py.

  python scripts/kaggle_review_task.py blind <task-name> <out.py> [reasoning]
  python scripts/kaggle_review_task.py fill <task-name> <out.py> <reasoning> <id,id,...>
  python scripts/kaggle_review_task.py judge <task-name> <out.py> [reasoning]

Then: kaggle b t push <task-name> -f <out.py> --wait ; kaggle b t run <task-name> -m <model>
Each run writes votes.jsonl and usage.json.
"""
import base64, collections, json, os, random, re, sys, zlib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import multi_ai_review as M

TEMPLATE = r'''import base64, json, os, re, threading, time, zlib
import pandas as pd
import kaggle_benchmarks as kbench

os.environ["RENDER_SUBRUNS"] = "False"
P = json.loads(zlib.decompress(base64.b64decode("__DATA__")))
LOCK = threading.Lock()
VOTES, USAGE = {}, []


def parse(text):
    out, dec = {}, json.JSONDecoder()
    for m in re.finditer(r'\{\s*"n"', text or ""):
        try:
            r = dec.raw_decode(text, m.start())[0]
            lab = str(r.get("label", "")).strip().lower()
            if lab in ("keep", "drop"):
                out[int(r["n"])] = {"n": int(r["n"]), "label": lab, "conf": r.get("conf", ""), "reason": r.get("reason", "")}
        except (ValueError, TypeError):
            pass
    return out


@kbench.task(name="one_batch", store_task=False)
def one_batch(llm, k: int) -> int:
    b = P["batches"][k]
    got = {}
    for t in range(5):
        try:
            with kbench.chats.new(f"b{k}_{t}") as chat:
                msg = P["system"] + "\n\n" + b["text"]
                if got:
                    msg += "\n\nAnswer at least these ids: " + ", ".join(str(i) for i in b["ids"] if i not in got)
                kw = {"reasoning": P["reasoning"]} if P["reasoning"] else {}
                ans = llm.prompt(msg, **kw)
                u = chat.usage
                with LOCK:
                    USAGE.append({f: getattr(u, f, None) for f in ("input_tokens", "output_tokens",
                                  "input_tokens_cost_nanodollars", "output_tokens_cost_nanodollars")})
            new = {i: r for i, r in parse(ans).items() if i in b["ids"]}
            if not new:
                print("EMPTY", k, repr(ans)[:400], flush=True)
            got.update(new)
        except Exception as e:
            print("ERR", k, repr(e)[:300], flush=True)
            time.sleep(20 + 20 * t)
        if len(got) == len(b["ids"]):
            break
    with LOCK:
        VOTES.update(got)
        with open("votes.jsonl", "w", encoding="utf-8") as fh:
            for i in sorted(VOTES):
                fh.write(json.dumps(VOTES[i], ensure_ascii=False) + "\n")
        json.dump(USAGE, open("usage.json", "w"))
        print("DONE", k, len(got), len(b["ids"]), len(VOTES), flush=True)
    return len(got)


@kbench.task(name="__NAME__", description="Label Slither alerts keep or drop")
def main_task(llm) -> int:
    if P.get("skip") and P["skip"] in str(getattr(llm, "model", "")) + str(getattr(llm, "name", "")):
        print("SKIP default creation run", flush=True)
        return 0
    df = pd.DataFrame({"k": list(range(len(P["batches"])))})
    one_batch.evaluate(llm=[llm], evaluation_data=df, n_jobs=P.get("jobs", 3), timeout=1500, on_failure="continue",
                       max_attempts=1, remove_run_files=True)
    for i in sorted(VOTES):
        print("VOTE " + json.dumps(VOTES[i]))
    print("USAGE " + json.dumps({f: sum(u[f] or 0 for u in USAGE) for f in USAGE[0]}) if USAGE else "USAGE none")
    return len(VOTES)


main_task.run(kbench.llm)
'''


def short(x):
    d = M.desc(x, 10 ** 6)
    # keep the reported calls and writes; trim the long list of cross-function candidates
    m = re.search(r' \S+ \(#[\d-]+\) can be used in cross function', d)
    if m:
        d = d[:min(m.start(), 1400)] + ' [cross-function candidates: ' + d[m.start():m.start() + 250].strip() + ' ...]'
    return d[:1800]


def build(A, ids, extra=None, limit=20000, per=16, big=25):
    by = collections.defaultdict(list)
    for i in ids:
        by[A[i]['source']].append(i)
    files = sorted(by)
    random.Random(7).shuffle(files)
    blocks = []
    for k, s in enumerate(files):
        code = '\n'.join(f'{i}: {l.strip()}' for i, l in enumerate(M.source(s), 1) if l.strip())
        n = -(-len(by[s]) // (big if len(code) > 20000 else per))
        for j in range(n):
            part = by[s][j::n]
            al = '\n'.join(f"[{i}] {A[i]['detector']} ({A[i]['family']}): {short(A[i])}" + (extra(i) if extra else '') for i in part)
            blocks.append((part, f'######## FILE {k}\nALERTS\n{al}\nSOURCE\n{code}\n'))
    B, cur = [], None
    for part, t in blocks:
        if cur is None or len(cur['text']) + len(t) > limit or len(cur['ids']) + len(part) > per:
            cur = {'ids': [], 'text': ''}
            B.append(cur)
        cur['ids'] += part
        cur['text'] += t + '\n'
    return sorted(B, key=lambda b: -len(b['text']))


if __name__ == '__main__':
    mode, name, out = sys.argv[1:4]
    reasoning = sys.argv[4] if len(sys.argv) > 4 else ''
    A = M.jl(M.V2 + 'labels_v2_draft.jsonl')
    if mode == 'blind':
        system, B = M.TASK + M.criteria(), build(A, range(len(A)))
    elif mode == 'fill':
        system, B = M.TASK + M.criteria(), build(A, [int(i) for i in sys.argv[5].split(',')], limit=12000, per=10, big=10)
    else:
        R = M.blind(len(A))
        system = M.JUDGE + M.TASK + open(M.V2 + 'criteria.md', encoding='utf-8').read()
        ids = [int(i) for i in sys.argv[5].split(',')] if len(sys.argv) > 5 else M.disputed(A, R)
        B = build(A, ids, M.judge_context(A, R), limit=24000, per=8, big=8)
    # SKIP_MODEL avoids paying for the default run Kaggle starts when a task is created
    P = {'system': system, 'batches': B, 'reasoning': reasoning, 'skip': os.environ.get('SKIP_MODEL', ''),
         'jobs': int(os.environ.get('JOBS', 3))}
    data = base64.b64encode(zlib.compress(json.dumps(P).encode(), 9)).decode()
    open(out, 'w', encoding='ascii').write(TEMPLATE.replace('__DATA__', data).replace('__NAME__', name))
    print(len(B), 'batches,', sum(len(b['ids']) for b in B), 'alerts,', sum(len(b['text']) + len(system) for b in B) // 1000, 'k chars')
