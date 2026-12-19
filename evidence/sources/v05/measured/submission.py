"""TwoClock. Fair decode rotation with bounded prefill recovery."""
from collections import deque
from dataclasses import dataclass


@dataclass
class Stream:
    key: object
    prompt: tuple
    remaining: int
    owed: bool = False
    paceable: bool = False
    generated: int = 0
    offset: int = 0
    last: int | None = None
    cache: object = None


def quota(decoders, backlog):
    # Spend extra time on queued prompts only under light decode load.
    return 2 if backlog >= 2 and decoders <= 2 else 1


class Engine:
    """One decode round plus up to three prefill forwards per step."""
    def __init__(self, forward, limit, variant):
        if limit < 1 or variant not in ('optimized', 'ablation', 'baseline'):
            raise ValueError((limit, variant))
        self.forward = forward
        self.decode = forward
        self.fast_steps = 0
        self.backend = "eager"
        self.limit = limit
        self.transfer_limit = 0
        self.transfers = 0
        self.live_tokens = 0
        self.peak_tokens = 0
        self.adaptive = variant != "baseline"
        self.pace = variant != "baseline"
        self.rotate = variant == "optimized"
        self.deferred_decodes = 0
        self.extra_chunks = 0
        self.blocked_rounds = 0
        self.repaid_chunks = 0
        self.recovery_limit = 2
        self.waiting = deque()
        self.prefill = deque()
        self.decoding = deque()

    def has_work(self):
        return bool(self.waiting or self.prefill or self.decoding)

    def _advance(self, stream, ids, commit, emit):
        # A one-token prompt tail is still a prefill.
        self.live_tokens += len(ids)
        self.peak_tokens = max(self.peak_tokens, self.live_tokens)
        runner = self.decode if stream.generated else self.forward
        token, stream.cache = runner(ids, stream.cache, commit)
        if stream.generated and self.backend == "piecewise":
            self.fast_steps += 1
        if commit:
            stream.last = token
            stream.remaining -= 1
            stream.generated += 1
            # EOS is ordinary output under a fixed token budget.
            emit(stream.key, token)
            if stream.remaining:
                self.decoding.append(stream)
            else:
                self.live_tokens -= stream.offset + stream.generated - 1
                stream.cache = None
        else:
            self.prefill.appendleft(stream)

    def step(self, arrivals, emit):
        for req in arrivals:
            s = Stream(req['request_id'], tuple(req['prompt_ids']), req['output_tokens'])
            if not s.prompt or s.remaining < 0:
                raise ValueError('Expected nonempty prompt and nonnegative budget')
            if s.remaining:
                self.waiting.append(s)
        # Transfer turns only when competing budgets are comparable.
        # Preserve V4 pacing under mixed load. Do not skip a donor twice.
        current, self.decoding = self.decoding, deque()
        largest = max((s.remaining+s.generated for s in current), default=0)
        short = deque()
        donors = set()
        if (self.transfer_limit and len(current)>=2 and (self.waiting or (self.prefill and self.blocked_rounds))
                and all(x.remaining+x.generated==largest for x in (*current,*self.prefill,*self.waiting))):
            focus = min(current,key=lambda x:(x.remaining,-x.offset))
            peers = sorted((x for x in current if not x.owed and x.remaining>focus.remaining),
                           key=lambda x:-x.remaining)
            cap = self.transfer_limit if self.waiting else 1
            donors = {id(x) for x in peers[:min(cap,focus.remaining-1)]}
            self.transfers += len(donors)
        for s in current:
            protected = s.owed
            s.owed = id(s) in donors
            if s.owed:
                self.decoding.append(s)
                continue
            if self.pace and not protected and (not self.rotate or s.paceable) and 2 * (s.remaining+s.generated) <= largest:
                short.append(s)
            else:
                self._advance(s, (s.last,), True, emit)
        mixed = bool(short)
        if short:
            s = short.popleft()
            self.deferred_decodes += len(short)
            # V2 appended the served stream FIRST, giving it the next turn too.
            # In V3, queue the waiting peers before requeuing the served stream.
            if self.rotate:
                self.decoding.extend(short)
            self._advance(s, (s.last,), True, emit)
            if not self.rotate:
                self.decoding.extend(short)
        for _ in range(len(donors)):
            self.decoding.remove(focus)
            self._advance(focus,(focus.last,),True,emit)
        while self.waiting and len(self.prefill) + len(self.decoding) < self.limit:
            incoming = self.waiting.popleft()
            # Never demote a decoder solely because a larger job joins later.
            if self.rotate:
                incoming.paceable = any(2*incoming.remaining <= peer.remaining+peer.generated
                                        for peer in self.decoding)
            self.prefill.append(incoming)
        budget = quota(len(self.decoding), len(self.prefill)+len(self.waiting)) if self.adaptive else 1
        # Earn one credit per missed prefill round during contention.
        # Spend only after the budget classes reunite, on one queued prompt.
        recovering = False
        if self.rotate:
            if not self.prefill and not self.waiting:
                self.blocked_rounds = 0
            elif mixed and not self.prefill:
                self.blocked_rounds += 1
            elif not mixed and self.prefill and self.blocked_rounds and self.recovery_limit:
                head = self.prefill[0]
                chunks = (len(head.prompt) - head.offset + 127) // 128
                target = min(chunks, 1 + min(self.blocked_rounds, self.recovery_limit))
                if target > budget:
                    budget = target
                    recovering = True
        for index in range(budget):
            if not self.prefill:
                break
            if index:
                self.extra_chunks += 1
                if recovering:
                    self.blocked_rounds -= 1
                    self.repaid_chunks += 1
            s = self.prefill.popleft()
            ids = s.prompt[s.offset:s.offset + 128]
            s.offset += len(ids)
            self._advance(s, ids, s.offset == len(s.prompt), emit)
            if len(self.decoding) > 2 and not recovering:
                break
        if not self.prefill and not self.waiting:
            self.blocked_rounds = 0


class PiecewiseDecode:
    """One request per replay. Only fixed-shape tensor work is recorded.

    All buffers belong to one engine. Calls must be serial on one CUDA stream.
    Dynamic attention and cache writes never enter a graph capture.
    """
    def __init__(self, target, device):
        import torch
        from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb
        from transformers.integrations.sdpa_attention import sdpa_attention_forward

        self.target = target
        self.model = target.model
        self.layers = tuple(self.model.layers)
        self.rope = apply_rotary_pos_emb
        self.attend = sdpa_attention_forward
        if target.training or target.config._attn_implementation != 'sdpa':
            raise ValueError('Expected eval mode with SDPA')
        if getattr(target.config, 'use_sliding_window', False):
            raise ValueError('Only full attention supported')
        hidden = target.config.hidden_size
        self.token = torch.zeros((1,1), device=device, dtype=torch.long)
        self.pos = torch.zeros_like(self.token)
        self.attn = torch.zeros((1,1,hidden), device=device, dtype=torch.float16)
        self.residual = torch.zeros_like(self.attn)
        # Positions change per request, never per layer.
        self.cos, self.sin = self.model.rotary_emb(self.attn, self.pos)
        self.cos = self.cos.clone()
        self.sin = self.sin.clone()
        self.segments = []
        side = torch.cuda.Stream(device=device)
        parent = torch.cuda.current_stream(device)
        side.wait_stream(parent)
        with torch.cuda.stream(side):
            for _ in range(3):
                for index in range(len(self.layers)+1):
                    self._segment(index)
            side.synchronize()
            # Replay is always 0..N in order. Each segment's q/k/v is consumed
            # before the next one starts. Only persistent buffers cross boundaries.
            pool = torch.cuda.graph_pool_handle()
            for index in range(len(self.layers)+1):
                graph = torch.cuda.CUDAGraph()
                graph.capture_begin(pool=pool)
                try:
                    outputs = self._segment(index)
                finally:
                    graph.capture_end()
                self.segments.append((graph, outputs))
        parent.wait_stream(side)

    def _segment(self, index):
        if index == 0:
            x = self.model.embed_tokens(self.token)
            c, s = self.model.rotary_emb(x, self.pos)
            self.cos.copy_(c)
            self.sin.copy_(s)
        else:
            prev = self.layers[index-1]
            x = self.residual + prev.self_attn.o_proj(self.attn)
            x = x + prev.mlp(prev.post_attention_layernorm(x))
        if index == len(self.layers):
            return self.target.lm_head(self.model.norm(x))
        layer = self.layers[index]
        self.residual.copy_(x)
        x = layer.input_layernorm(x)
        attention = layer.self_attn
        def project(proj):
            return proj(x).view(1,1,-1,attention.head_dim).transpose(1,2)
        q,k,v = (project(proj) for proj in
                 (attention.q_proj, attention.k_proj, attention.v_proj))
        q,k = self.rope(q,k,self.cos,self.sin)
        return q,k,v

    def logits(self, token, cache):
        self.token.fill_(token)
        self.pos.fill_(int(cache.get_seq_length()))
        for i,layer in enumerate(self.layers):
            graph, (q,k,v) = self.segments[i]
            graph.replay()
            # DynamicCache is already populated by real prefill. For a single
            # query all keys in this unpadded prefix, including the new key, are visible.
            keys,values = cache.update(k,v,i)
            attn = layer.self_attn
            out,_ = self.attend(attn,q,keys,values,attention_mask=None,
                                dropout=0.0,scaling=attn.scaling,is_causal=False)
            self.attn.copy_(out.reshape_as(self.attn))
        graph,logits = self.segments[-1]
        graph.replay()
        return logits


def make_engine(context, variant):
    import torch

    @torch.inference_mode()
    def forward(ids, cache, commit):
        x = torch.tensor([ids], dtype=torch.long, device=context.device)
        out = context.target(input_ids=x, past_key_values=cache,
                             use_cache=True, logits_to_keep=1, return_dict=True)
        token = out.logits[0, -1].argmax().item() if commit else None
        return token, out.past_key_values

    # V5 ablation keeps V4 scheduling and the same graph backend.
    mode = 'optimized' if variant == 'ablation' else variant
    engine = Engine(forward, context.max_active, mode)
    if variant == 'optimized':
        engine.transfer_limit = 3
    if (variant in ('optimized','ablation') and str(context.device).startswith('cuda')
            and hasattr(context.target, 'model')):
        with torch.inference_mode():
            decoder = PiecewiseDecode(context.target, context.device)

        @torch.inference_mode()
        def decode(ids,cache,commit):
            if len(ids)!=1 or not commit or cache is None:
                raise ValueError('Unexpected decode input')
            logits = decoder.logits(ids[0],cache)
            return logits[0,-1].argmax().item(),cache

        engine.decode = decode
        engine.backend = 'piecewise'
    return engine
