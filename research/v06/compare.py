"""Compare V6 with both paired controls and archived V5. Never promotes a run."""
import json
from math import isfinite
from pathlib import Path
from statistics import median
from research.v06.audit_results import main as audit


def summary(group, name):
    out = dict(group['median'])
    label = 'burst_max_gap_ms' if name=='burst' else 'delayed_max_ms'
    out[label] = median(t[label] for t in group['trials'])
    return out


def evaluate(data, history):
    goals={'burst':{'ttft_p95_ms':3000,'burst_max_gap_ms':250},
           'pressure':{'ttft_p95_ms':6000,'worst_gap_p95_ms':130,'delayed_max_ms':400}}
    flags=[]
    for name,group in data['workloads'].items():
        arms=[group['baseline'], data['v5_control'][name],group['ablation'],group['optimized']]
        base,v5,no_kv,v6=[summary(arm,name) for arm in arms]
        old=summary(history['workloads'][name]['optimized'],name)
        print('\n'+name.upper(),'  ms unless marked otherwise. Lower is better.')
        print(f'{"Metric":<23} {"FIFO":>9} {"V5 now":>9} {"No reuse":>9} {"V6":>9} {"V5 saved":>9} {"vs V5":>9}')
        for key,x in v6.items():
            if key=='exact_fraction':
                continue
            change=100*(x/v5[key]-1)
            print(f'{key:<23} {base[key]:9.2f} {v5[key]:9.2f} {no_kv[key]:9.2f} {x:9.2f} {old[key]:9.2f} {change:+8.2f}%')
            if x>v5[key] or x>old[key]:
                flags.append(f'{name} {key} increased vs '+', '.join(
                    label for label,v in [('same-session V5',v5[key]),('archived V5',old[key])] if x>v))
        for label,arm in zip(('baseline','v5','ablation','optimized'),arms):
            if not arm['passes_practice_checks']:
                flags.append(f'{name} {label} failed practice checks')
        print('All local token lists match. V6 meets practice guards',arms[3]['passes_practice_checks'])
        for key in ['makespan_ms']+(['ttft_p95_ms'] if name=='pressure' else []):
            print(key,'margin to 125% guard in ms',round(1.25*base[key]-v6[key],2))
        main='ttft_p95_ms' if name=='burst' else 'worst_gap_p95_ms'
        print('Primary metric as % of FIFO',round(100*v6[main]/base[main],2),'(public cap at 50% or below)')
        if v6[main]>.5*base[main]:
            flags.append(name+' exceeds half the FIFO primary metric')
        for key,target in goals[name].items():
            print('Internal goal',key,'under',target,'ms', 'met' if v6[key]<target else 'missed')
        if any(t['prefix_hits']==0 for t in arms[3]['trials']):
            flags.append(name+' missing a public prefix hit')
        for key in ('prefix_hits','reused_tokens','resident_positions','retained_peak',
                    'oldest_turns','bonus_turns','factory_ms'):
            print('V6',key,[round(t[key],2) for t in arms[3]['trials']])
    print('\nReview against V5')
    for flag in flags:
        print('REVIEW',flag)
    print('Keep V5 available. Review regressions before switching.' if flags else
          'All tracked V6 medians preserved or improved. Inspect individual runs before switching.')
    return flags


def main(receipt=Path('results/v06/practice_v6.json')):
    audit(receipt)
    data=json.loads(receipt.read_text())
    path=Path('results/v05/practice_v5.json')
    history=json.loads((path if path.exists() else Path('reference_extract.json')).read_text())
    for prompt in (128,512,768):
        for backend in ('eager','piecewise'):
            series=[x for d in data['postrun_decode_diagnostic']
                    if d['prompt']==prompt and d['backend']==backend for x in d['host_ready_ms']]
            if len(series)!=32 or not all(isfinite(x) and x>=0 for x in series):
                raise ValueError('Invalid decode diagnostic')
            print('Median host-ready decode',prompt,backend,round(median(series),3),'ms')
    for trial in data['postrun_prefix_diagnostic']:
        fork=median(trial['fork_ms'])
        fresh=median(trial['prefill_ms'])
        print('Prefix',trial['length'],'median fork and recompute ms',round(fork,2),round(fresh,2),
              'REVIEW copy cost' if fork>=fresh else '')
    evaluate(data,history)


if __name__=='__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", nargs="?", type=Path, default=Path("results/v06/practice_v6.json"))
    main(parser.parse_args().receipt)
