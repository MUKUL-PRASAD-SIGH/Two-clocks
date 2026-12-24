"""Offline cross-check of public receipts. Run from repository root."""
import json
from math import ceil, isfinite
from pathlib import Path
from statistics import median
from benchmark.prepare_inputs import TARGET_REVISION


def p95(items):
    items = sorted(items)
    return items[ceil(.95*len(items))-1]


def check(test, label):
    if not test:
        raise ValueError(label)


def main(receipt=Path('results/v06/practice_v6.json')):
    manifest = json.loads(Path('benchmark/fixtures/public-workloads.json').read_text())
    archive=Path('results/v01/practice_v1.json')
    prior = json.loads((archive if archive.exists() else Path('reference_extract.json')).read_text())
    data = json.loads(receipt.read_text())
    check(data['environment'] == prior['environment'] and
          data['environment']['target_revision']==TARGET_REVISION,'environment')
    check(data['experiment']=='V6' and data['preflight_vectors']==103 and
          data['prefix_vectors']==20,'preflight count or experiment')
    check(len(data['postrun_decode_diagnostic'])==12,'missing postrun diagnostic')
    probes=data['postrun_prefix_diagnostic']
    check([p['length'] for p in probes]==list(range(128,641,128)),'prefix probes')
    for probe in probes:
        for mode in ('prefill_ms','fork_ms'):
            check(len(probe[mode])==6 and all(isfinite(x) and x>0 for x in probe[mode]),
                  'invalid prefix cost')
    total = 0
    for name in ['burst','pressure']:
        group = dict(data['workloads'][name], v5=data['v5_control'][name])
        check(set(group)=={'baseline','optimized','ablation','v5'},'variants')
        order=data['trial_order'][name]
        check(len(order)==3 and all(len(o)==4 and set(o)==set(group) for o in order),'trial order')
        rows = {r['request_id']:r for r in manifest[name]}
        steady = {k for k,r in rows.items() if r.get('steady')}
        reference = prior['workloads'][name]['baseline']['trials'][0]['token_ids']
        for variant in ['baseline','ablation','optimized','v5']:
            entry = group[variant]
            check(len(entry['trials'])==3,'trial count')
            samples = []
            for trial in entry['trials']:
                t = trial['commit_ms']
                a = trial['scheduled_arrival_ms']
                ids = trial['token_ids']
                check(ids.keys()==t.keys()==a.keys()==rows.keys(),'request keys')
                for key,seq in ids.items():
                    if seq!=reference[key]:
                        pos=next((j for j,(a1,b1) in enumerate(zip(seq,reference[key])) if a1!=b1),
                                 min(len(seq),len(reference[key])))
                        raise ValueError(f'{name} {variant} {key} first difference from V1 at index {pos}')
                expected=sum(r['output_tokens']-1 for r in rows.values()) if variant!='baseline' else 0
                check(trial['graph_decodes']==expected and
                      trial['backend']==('piecewise' if expected else 'eager'),'graph decode')
                check(trial['computed_tokens']+trial['reused_tokens']==sum(r['prompt_tokens'] for r in rows.values()),
                      'prompt token accounting')
                check(0<=trial['retained_peak']<=512 and
                      trial['peak_kv_positions']<=trial['resident_positions']<=trial['peak_kv_positions']+512,
                      'cache occupancy')
                check(trial['reused_tokens']%128==0 and
                      0<=trial['saved_branches']<=trial['prefix_hits']<=len(rows) and
                      128*trial['prefix_hits']<=trial['reused_tokens']<=640*trial['prefix_hits'],'reuse accounting')
                if variant!='optimized':
                    check(trial['reused_tokens']==trial['retained_peak']==0,'control reused KV')
                if variant in ('v5','baseline'):
                    check(trial['fair_steps']==trial['oldest_turns']==trial['finish_turns']==trial['bonus_turns']==0,
                          'control changed scheduling policy')
                check(isfinite(trial['factory_ms']) and trial['factory_ms']>=0,'factory time')
                trigger = min((t[k][3] for k in steady),default=0)
                gaps = {}
                for k,r in rows.items():
                    check(a[k]==r['arrival_ms']+(0 if k in steady else trigger),k)
                    check(len(ids[k])==len(t[k])==r['output_tokens'] and
                          all(type(x) is int for x in ids[k]),k)
                    check(t[k]==sorted(t[k]) and a[k]<=t[k][0]<=t[k][-1]<=90000,k)
                    total += len(t[k])
                    gaps[k] = max((y-x for x,y in zip(t[k],t[k][1:])),default=0)
                peak = trial['peak_allocated_mib']
                check(isfinite(peak) and peak>0,'peak memory')
                stats = dict(ttft_p95_ms=p95(t[k][0]-a[k] for k in rows),
                             makespan_ms=max(v[-1] for v in t.values())-min(a.values()),
                             peak_allocated_mib=peak,exact_fraction=1)
                if steady:
                    stats['worst_gap_p95_ms'] = p95(gaps[k] for k in steady)
                check(all(trial[k]==v for k,v in stats.items()),'trial metric')
                stats['other_max_gap_ms'] = max(gaps[k] for k in rows if k not in steady)
                check(trial['delayed_max_ms' if steady else 'burst_max_gap_ms']==stats['other_max_gap_ms'],
                      'secondary max gap')
                samples.append(stats)
            summary = {k:median(s[k] for s in samples) for k in samples[0]}
            other = summary.pop('other_max_gap_ms')
            check(summary==entry['median'],'medians')
            if variant=='baseline':
                base = summary
            guards = ['makespan_ms'] + (['ttft_p95_ms'] if steady else [])
            passed = all(summary[k]<=1.25*base[k] for k in guards)
            check(passed==entry['passes_practice_checks'],'guards')
            print(name, variant, 'guards',passed,'median of replay maxima outside steady',round(other,2))
    check(total==7296,'unexpected output count')
    print(total,'token positions agree with the archived local V1 reference')


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", nargs="?", type=Path, default=Path("results/v06/practice_v6.json"))
    main(parser.parse_args().receipt)
