"""V17 replay helpers and isolated public benchmark launcher."""
import math
import time


def replay(engine, rows, pressure=False, clock=time.perf_counter, sleep=time.sleep):
    tokens = {r['request_id']: [] for r in rows}
    times = {k: [] for k in tokens}
    steady = {r['request_id'] for r in rows if r.get('steady')}
    schedule = {r['request_id']: r['arrival_ms'] for r in rows
                if not pressure or r['request_id'] in steady}
    pending = list(rows)
    active = {}
    trigger = None
    start = clock()

    def elapsed():
        return (clock()-start)*1000

    def emit(k, token):
        nonlocal trigger
        stamp = elapsed()
        if k not in active or type(token) is not int or counts.get(k,0) >= 8:
            raise ValueError('Invalid commit')
        times[k].append(stamp)
        tokens[k].append(token)
        counts[k] = counts.get(k,0)+1
        active[k] -= 1
        if active[k] == 0:
            del active[k]
        if pressure and trigger is None and k in steady and len(tokens[k]) == 4:
            trigger = stamp
            for row in rows:
                if row['request_id'] not in steady:
                    schedule[row['request_id']] = stamp + row['arrival_ms']

    while pending or active:
        now = elapsed()
        if now >= 90000:
            raise TimeoutError('Replay exceeded 90 s')
        due = sorted([r for r in pending if schedule.get(r['request_id'],math.inf) <= now],
                     key=lambda r:schedule[r['request_id']])
        if not due and not active:
            wait = min(schedule[r['request_id']] for r in pending)-now
            sleep(wait/1000)
            continue
        arrivals = []
        for r in due:
            pending.remove(r)
            k = r['request_id']
            active[k] = r['output_tokens']
            arrivals.append(dict(request_id=k, arrival_ms=schedule[k],
                                 prompt_ids=r['prompt_ids'], output_tokens=active[k]))
        counts = {}
        engine.step(arrivals,emit)
    if elapsed() > 90000:
        raise TimeoutError('Replay exceeded 90 s')
    return dict(token_ids=tokens, scheduled_arrival_ms=schedule, commit_ms=times,
                repaid_chunks=engine.repaid_chunks, deferred_decodes=engine.deferred_decodes, extra_chunks=engine.extra_chunks)


def p95(values):
    v = sorted(values)
    return v[math.ceil(.95*len(v))-1]


def metrics(run, rows, reference):
    t, a, ids = (run[k] for k in ('commit_ms','scheduled_arrival_ms','token_ids'))
    gaps = [max(y-x for x,y in zip(ts,ts[1:])) for r in rows if r.get('steady')
            for ts in [t[r['request_id']]]]
    result = dict(exact_fraction=sum(ids[k]==reference[k] for k in ids)/len(ids),
                  makespan_ms=max(v[-1] for v in t.values())-min(a.values()),
                  ttft_p95_ms=p95(t[k][0]-a[k] for k in t))
    if gaps:
        result['worst_gap_p95_ms'] = p95(gaps)
    return result


def publish_receipt(receipt, destination):
    """Keep a backup beside the isolated lab and replace only after validation."""
    from pathlib import Path
    from shutil import copyfile
    from tempfile import NamedTemporaryFile
    from benchmark.audit_results import audit

    audit(receipt)
    if destination.exists():
        copyfile(destination, receipt.parents[2] / "previous-practice.json")
    with NamedTemporaryFile(dir=destination.parent, delete=False) as stream:
        staged = Path(stream.name)
    try:
        copyfile(receipt, staged)
        staged.replace(destination)
    finally:
        staged.unlink(missing_ok=True)


def main():
    import subprocess
    import sys
    from pathlib import Path
    from tempfile import mkdtemp
    from benchmark.lab import unpack

    if not __debug__:
        raise RuntimeError("Enable assertions for the V17 lab")
    Path("reruns").mkdir(exist_ok=True)
    folder = Path(mkdtemp(prefix="v17-", dir="reruns")) / "lab"
    print("Keeping the complete V17 lab and run in", folder, flush=True)
    unpack(folder)
    subprocess.run([sys.executable, "-B", "benchmark17.py"], cwd=folder, check=True)
    receipt = folder / "results/practice.json"
    publish_receipt(receipt, Path("results/practice.json"))
    print("Audited V17 rerun copied to results/practice.json from", receipt)


if __name__ == "__main__":
    main()
