"""Public TwoClock experiment. Run at the project root."""
import json
import math
import statistics
import time
from pathlib import Path
from types import SimpleNamespace
from benchmark.prepare_inputs import TARGET, TARGET_REVISION, prepare
from research.v06.submission import make_engine

WARM = [dict(request_id=str(i), arrival_ms=0, prompt_ids=[t]*n, output_tokens=3)
        for i,(t,n) in enumerate([(17,32),(21,160)])]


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


def build(ctx, mode):
    # The diagnostic V5 arm changes only the scheduling flag on the no-fork arm.
    engine = make_engine(ctx, 'ablation' if mode=='v5' else mode)
    if mode=='v5':
        engine.age_aware = False
    return engine


def main():
    import torch
    import transformers as hf
    gpu = torch.cuda.get_device_name(0)
    if (torch.cuda.device_count()!=1 or gpu.split()[-1]!='T4' or
        torch.__version__!='2.12.0+cu126' or hf.__version__!='5.15.1' or
        torch.version.cuda!='12.6' or torch.cuda.get_device_capability()!=(7,5)):
        raise RuntimeError('Use the pinned Colab T4 environment')
    tok = hf.AutoTokenizer.from_pretrained(TARGET, revision=TARGET_REVISION)
    traces = prepare(json.loads(Path('benchmark/fixtures/public-workloads.json').read_text()),tok)
    model = hf.Qwen2ForCausalLM.from_pretrained(TARGET, revision=TARGET_REVISION,
             dtype=torch.float16, attn_implementation='sdpa').to('cuda').eval()
    ctx = SimpleNamespace(target=model, device='cuda', eos_id=tok.eos_token_id, max_active=8)
    from research.v06.preflight import verify, verify_prefix
    checked = verify(ctx)
    prefix_checked = verify_prefix(ctx)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    results = dict(environment=dict(gpu=gpu, torch=str(torch.__version__),
                   transformers=hf.__version__, target_revision=TARGET_REVISION), workloads={},
                   experiment="V6", preflight_vectors=checked, prefix_vectors=prefix_checked,
                   v5_control={}, trial_order={})
    path = Path('results/v6_rerun.json')
    path.parent.mkdir(exist_ok=True)
    for name, rows in traces.items():
        group = results['workloads'][name] = {}
        reference = None
        # Rotate the three required modes. Insert V5 after a different mode each round.
        variants = ('baseline','optimized','ablation')
        results['trial_order'][name] = []
        for variant in variants+('v5',):
            group[variant] = dict(trials=[])
        for i in range(3):
            order = list(variants[i:] + variants[:i])
            order.insert(i+1,'v5')
            results['trial_order'][name].append(order)
            for mode in order:
                variant = mode
                trials = group[variant]['trials']
                replay(build(ctx,mode),WARM)
                torch.cuda.synchronize()
                start_setup = time.perf_counter()
                engine = build(ctx,mode)
                torch.cuda.synchronize()
                setup_ms = (time.perf_counter()-start_setup)*1000
                torch.cuda.reset_peak_memory_stats()
                run = replay(engine,rows,name=='pressure')
                run['peak_allocated_mib'] = torch.cuda.max_memory_allocated()/2**20
                run.update(backend=engine.backend, graph_decodes=engine.fast_steps,
                           factory_ms=setup_ms, transferred_turns=engine.transfers,
                           peak_kv_positions=engine.peak_tokens,
                           resident_positions=engine.resident_peak,
                           retained_peak=engine.retained_peak, prefix_hits=engine.hits,
                           saved_branches=engine.grants, reused_tokens=engine.reused,
                           computed_tokens=engine.computed, fair_steps=engine.fair_steps,
                           oldest_turns=engine.oldest_turns, finish_turns=engine.finish_turns,
                           bonus_turns=engine.bonus_turns)
                if engine.computed+engine.reused != sum(len(r['prompt_ids']) for r in rows):
                    raise RuntimeError('Prompt count changed')
                if engine.live_tokens or engine.spare or engine.retained or engine.has_work():
                    raise RuntimeError('KV accounting did not drain')
                if name=='burst':
                    run['burst_max_gap_ms']=max(y-x for seq in run['commit_ms'].values()
                                                for x,y in zip(seq,seq[1:]))
                expected=sum(x['output_tokens']-1 for x in rows) if mode!='baseline' else 0
                if engine.fast_steps!=expected:
                    raise RuntimeError('Decoder count mismatch')
                del engine
                if reference is None:
                    reference = run['token_ids']
                if name == 'pressure':
                    delayed = [run['commit_ms'][x['request_id']] for x in rows if not x.get('steady')]
                    run['delayed_max_ms'] = max(y-x for seq in delayed for x,y in zip(seq,seq[1:]))
                run.update(metrics(run, rows, reference))
                trials.append(run)
                print(name,variant,i+1,'exact',run['exact_fraction'],'TTFT ms',round(run['ttft_p95_ms'],1),
                      'reused tokens',run['reused_tokens'],'age-priority turns',run['oldest_turns'],flush=True)
                if run['token_ids'] != reference:
                    for key,seq in run['token_ids'].items():
                        if seq != reference[key]:
                            pos=next(j for j,(a,b) in enumerate(zip(seq,reference[key])) if a!=b)
                            print('Mismatch',key,'zero-based position',pos,'got',seq[pos],
                                  'expected',reference[key][pos],flush=True)
                            break
                path.with_suffix('.partial').write_text(json.dumps(results,indent=2))
        for variant in variants+('v5',):
            trials = group[variant]['trials']
            run = trials[0]
            summary = group[variant]['median'] = {k:statistics.median(t[k] for t in trials)
                         for k in [*metrics(run,rows,reference),'peak_allocated_mib']}
            base = group['baseline']['median']
            guards = ['makespan_ms'] + (['ttft_p95_ms'] if name=='pressure' else [])
            group[variant]['passes_practice_checks'] = (
                all(t['exact_fraction']==1 for t in trials+group['baseline']['trials'])
                and all(summary[k]<=1.25*base[k] for k in guards))
            print(summary,group[variant]['passes_practice_checks'],flush=True)
        results['v5_control'][name]=group.pop('v5')
    path.with_suffix('.partial').write_text(json.dumps(results,indent=2))
    path.with_suffix('.partial').replace(path)
    from research.v06.preflight import measure_decode, measure_prefix
    results['postrun_decode_diagnostic'] = measure_decode(ctx)
    results['postrun_prefix_diagnostic'] = measure_prefix(ctx)
    path.with_suffix('.partial').write_text(json.dumps(results,indent=2))
    path.with_suffix('.partial').replace(path)


if __name__ == '__main__':
    main()
