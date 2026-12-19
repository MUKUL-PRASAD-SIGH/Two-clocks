"""TwoClock. Fair decode rotation with bounded prefill recovery."""
from collections import deque
from dataclasses import dataclass


@dataclass
class Stream:
    key: object
    prompt: tuple
    remaining: int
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
        self.limit = limit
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
        token, stream.cache = self.forward(ids, stream.cache, commit)
        if commit:
            stream.last = token
            stream.remaining -= 1
            stream.generated += 1
            # EOS is ordinary output under a fixed token budget.
            emit(stream.key, token)
            if stream.remaining:
                self.decoding.append(stream)
            else:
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
        # Snapshot the round so a stream gets at most one token per step.
        # Recover each original output budget from its own state. Give large
        # streams one turn each, then one FIFO slot to the shorter group.
        current, self.decoding = self.decoding, deque()
        largest = max((s.remaining+s.generated for s in current), default=0)
        short = deque()
        for s in current:
            if self.pace and (not self.rotate or s.paceable) and 2 * (s.remaining+s.generated) <= largest:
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


def make_engine(context, variant):
    import torch

    @torch.inference_mode()
    def forward(ids, cache, commit):
        x = torch.tensor([ids], dtype=torch.long, device=context.device)
        out = context.target(input_ids=x, past_key_values=cache,
                             use_cache=True, logits_to_keep=1, return_dict=True)
        # Take the first maximum. Avoid synchronizing intermediate prompt chunks.
        token = out.logits[0, -1].argmax().item() if commit else None
        return token, out.past_key_values

    return Engine(forward, context.max_active, variant)
