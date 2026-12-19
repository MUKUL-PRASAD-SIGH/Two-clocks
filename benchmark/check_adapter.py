"""Use real tensor argmax on the supplied synthetic logits before loading Qwen."""
import json
from pathlib import Path
from types import SimpleNamespace
import torch
from submission import make_engine
from benchmark.practice import replay

fixture = json.loads(Path('benchmark/fixtures/adapter-canary.json').read_text())


def target(input_ids, past_key_values, **kwargs):
    i = past_key_values or 0
    expected = fixture['request']['prompt_ids'] if not i else [fixture['expected_token_ids'][i-1]]
    assert input_ids.tolist() == [expected]
    logits = torch.tensor([[fixture['next_token_logits'][i]]], device=input_ids.device)
    return SimpleNamespace(logits=logits, past_key_values=i+1)


ctx = SimpleNamespace(target=target, max_active=8, eos_id=fixture['eos_id'], device='cuda')
for mode in ['optimized','ablation']:
    run = replay(make_engine(ctx,mode), [fixture['request']])
    assert run['token_ids']['adapter-canary'] == fixture['expected_token_ids']
    print(mode,run['token_ids'])
