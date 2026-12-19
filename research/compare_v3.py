"""Offline decision aid. Never writes a result or promotes the candidate."""
import json
from pathlib import Path
from statistics import median
from research.verify_evidence import verify_files

def gap(r, keys):
    return max(y-x for k in keys for t in [r['commit_ms'][k]] for x,y in zip(t,t[1:]))

def evaluate(group, fixture, old):
    keys = [x['request_id'] for x in fixture['pressure'] if not x.get('steady')]
    paired = group['pressure']
    def samples(record):
        return [gap(r,keys) for r in record['trials']]
    v3 = samples(paired['optimized'])
    control = samples(paired['ablation'])
    history = samples(old['pressure']['optimized'])
    print('Delayed worst gaps in ms, V3 / paired V2 / archived V2',v3,control,history)
    good = max(v3)<1000 and median(v3)<min(median(control),median(history))
    for name, variants in group.items():
        good &= all(v['passes_practice_checks'] for v in variants.values())
        candidate = variants['optimized']['median']
        for metric in ['ttft_p95_ms','makespan_ms','peak_allocated_mib'] + (['worst_gap_p95_ms'] if name=='pressure' else []):
            value = candidate[metric]
            paired_v2 = variants['ablation']['median'][metric]
            archived = old[name]['optimized']['median'][metric]
            ok = value<=min(paired_v2,archived)
            good &= ok
            print(name,metric,'V3 %.3f | paired V2 %.3f | archived %.3f'%(value,paired_v2,archived),
                  'OK' if ok else 'REVIEW increase')
    print('All strict checks passed' if good else 'Keep V2 pending review. Inspect each flagged metric and repeat if noisy.')
    return good

if __name__ == '__main__':
    verify_files()
    read=lambda path: json.loads(Path(path).read_text())
    evaluate(read('results/v03/practice_v3.json')['workloads'],read('benchmark/fixtures/public-workloads.json'),
             read('results/v02/practice_v2.json')['workloads'])
