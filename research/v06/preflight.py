"""Untimed, isolated full-vocabulary check. No probe state enters a replay."""
from research.v06.submission import PiecewiseDecode


def verify(ctx):
    import torch
    import inspect
    from transformers.integrations.sdpa_attention import sdpa_attention_forward
    print('SDPA entry',inspect.signature(sdpa_attention_forward))
    print('Layer',type(ctx.target.model.layers[0]).__name__)
    with torch.inference_mode():
        decoder = PiecewiseDecode(ctx.target,ctx.device)
        if len(decoder.segments)!=len(decoder.layers)+1:
            raise RuntimeError('Incomplete graph capture')
        def eager(tokens,cache):
            x=torch.tensor([tokens],device=ctx.device,dtype=torch.long)
            out=ctx.target(input_ids=x,past_key_values=cache,use_cache=True,
                           logits_to_keep=1,return_dict=True)
            return out.logits[0,-1],out.past_key_values
        checked=0
        for lengths,steps in [([1,127,128,129],5),([255,512,767,768],5),([768],63)]:
            states=[]
            for length in lengths:
                tokens=[(17+37*i)%5000 for i in range(length)]
                ref=fast=None
                for j in range(0,length,128):
                    piece=tokens[j:j+128]
                    start,ref=eager(piece,ref)
                    _,fast=eager(piece,fast)
                if fast is ref:
                    raise RuntimeError('Shared cache detected')
                states.append([length,start.argmax().item(),ref,fast])
            for step in range(steps):
                for state in states:
                    length,last,ref,fast=state
                    expected,state[2]=eager([last],ref)
                    actual=decoder.logits(last,fast)[0,-1]
                    if int(fast.get_seq_length())!=length+step+1:
                        raise RuntimeError('Cache length changed incorrectly')
                    if not torch.equal(expected,actual) or not torch.isfinite(actual).all().item():
                        error=(expected.float()-actual.float()).abs().max().item()
                        raise RuntimeError(f'Logit mismatch at prefix {length}, decode {step+1}, '
                                           f'max absolute difference {error}, greedy '
                                           f'{expected.argmax().item()} vs {actual.argmax().item()}')
                    state[1]=actual.argmax().item()
                    checked+=1
        print('Preflight passed',checked,'exact full-logit comparisons')
        return checked


def measure_decode(ctx):
    """Separate local diagnostic after the official-shaped timed replays."""
    import torch
    from research.v06.submission import make_engine
    from statistics import median
    from time import perf_counter
    records=[]
    for length in (128,512,768):
        for repeat in range(2):
            pair=[]
            modes=['baseline','optimized']
            if repeat:
                modes.reverse()
            for mode in modes:
                engine=make_engine(ctx,mode)
                cache=None
                for offset in range(0,length,128):
                    token,cache=engine.forward([29]*128,cache,True)
                for _ in range(3):
                    token,cache=engine.decode((token,),cache,True)
                torch.cuda.synchronize()
                values=[]
                generated=[]
                for _ in range(16):
                    start=perf_counter()
                    token,cache=engine.decode((token,),cache,True)
                    values.append(1000*(perf_counter()-start))
                    generated.append(token)
                pair.append(generated)
                records.append(dict(prompt=length,repeat=repeat,backend=engine.backend,
                                    host_ready_ms=values,median_ms=median(values)))
                print('Diagnostic',length,repeat,mode,round(median(values),3),'ms')
                del cache,engine
            if pair[0]!=pair[1]:
                raise ValueError('Diagnostic decode tokens differ')
    return records


def verify_prefix(ctx):
    """Probe real DynamicCache branches. No data or KV outlives these calls."""
    import torch
    from research.v06.submission import fork_prefix
    with torch.inference_mode():
        decoder = PiecewiseDecode(ctx.target, ctx.device)

        def run(tokens, cache=None):
            for start in range(0,len(tokens),128):
                x = torch.tensor([tokens[start:start+128]], dtype=torch.long, device=ctx.device)
                out = ctx.target(input_ids=x, past_key_values=cache, use_cache=True,
                                 logits_to_keep=1, return_dict=True)
                cache = out.past_key_values
            return out.logits[0,-1], cache

        src = [(41+17*i)%5000 for i in range(768)]
        scores, parent = run(src)
        _, parent = run([scores.argmax().item()], parent)
        checked = 0
        for length, tail in ((128,1),(256,128),(384,257),(512,73),(640,128)):
            # Distinct suffix in the child. The source also contains a decode.
            suffix = [7000+i for i in range(tail)]
            expected, ref = run(src[:length]+suffix)
            child = fork_prefix(parent, length, ctx.target.config)
            if len(child.layers)!=len(parent.layers):
                raise RuntimeError('Layer count changed during fork')
            for old,new in zip(parent.layers,child.layers):
                for before,after in ((old.keys,new.keys),(old.values,new.values)):
                    if (before.untyped_storage().data_ptr()==after.untyped_storage().data_ptr()
                            or not torch.equal(before[..., :length, :],after)):
                        raise RuntimeError('Shared or altered layer storage')
            actual, child = run(suffix, child)
            for step in range(4):
                if step:
                    last = expected.argmax().item()
                    expected, ref = run([last],ref)
                    actual = decoder.logits(last,child)[0,-1]
                if (int(parent.get_seq_length())!=769 or
                        int(child.get_seq_length())!=length+tail+step):
                    raise RuntimeError('Incorrect cache length after branch')
                if not torch.equal(actual,expected) or not torch.isfinite(actual).all().item():
                    raise RuntimeError(f'Fork logit mismatch at prefix {length}, suffix {tail}, step {step}')
                checked += 1
        print('Prefix checks passed',checked,'exact full-logit comparisons',flush=True)
        return checked


def measure_prefix(ctx):
    """Postrun microbenchmark, isolated from all timed public trials."""
    import torch
    from time import perf_counter
    from statistics import median
    from research.v06.submission import fork_prefix
    with torch.inference_mode():
        x = torch.tensor([[41]*128], dtype=torch.long, device=ctx.device)

        def prefill(n):
            kv = None
            for _ in range(n//128):
                kv = ctx.target(input_ids=x,past_key_values=kv,use_cache=True,
                                logits_to_keep=1,return_dict=True).past_key_values
            return kv

        parent=prefill(768)
        samples=[]
        for n in (128,256,384,512,640):
            record={'length': n, 'fork_ms': [], 'prefill_ms': []}
            for i in range(6):
                order=['fork_ms','prefill_ms']
                if i%2:
                    order.reverse()
                for mode in order:
                    torch.cuda.synchronize()
                    start=perf_counter()
                    child=fork_prefix(parent,n,ctx.target.config) if mode=='fork_ms' else prefill(n)
                    torch.cuda.synchronize()
                    duration=(perf_counter()-start)*1000
                    if int(child.get_seq_length())!=n:
                        raise RuntimeError('Diagnostic length mismatch')
                    record[mode].append(duration)
                    del child
            print('Prefix',n,'median fork / recompute ms',
                  round(median(record['fork_ms']),3), round(median(record['prefill_ms']),3),flush=True)
            samples.append(record)
        return samples
