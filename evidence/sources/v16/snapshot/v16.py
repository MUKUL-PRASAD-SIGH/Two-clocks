"""TwoClock V16. Bounded admission and deadline protection with local timing feedback."""
from collections import deque
from dataclasses import dataclass
from time import perf_counter

CANDIDATE = "V14"  # inherit the V14 recovery policy


def configure(engine, policy):
    if policy not in ("V14","V13", "V12", "V11", "eager_prompt", "ablation", "unpaired"):
        raise ValueError(policy)
    engine.isolate = True
    engine.fair_cap = 2
    engine.coalesce = policy != "unpaired"
    engine.modern = policy in ("V14","V13", "V12", "unpaired", "eager_prompt")
    engine.serial = policy != "ablation"
    engine.width = 3 if engine.serial else 4
    engine.turns, engine.age_threshold = 2, 6
    engine.position_budget = 106 * 1024 // 28
    if engine.modern:
        engine.turns = 1
        engine.width = 5
        engine.age_threshold = 4
        engine.position_budget = 72 * 1024 // 28
    engine.allow_tail = policy in ("V14","V13","unpaired","eager_prompt")
    engine.deadlines = policy in ("V14","unpaired","eager_prompt")
    engine.tail = False
    if policy == "V14":
        engine.early = engine.adaptive_admit = engine.learn_cost = True
    return engine


@dataclass(eq=False)
class Stream:
    key: object
    prompt: tuple
    remaining: int
    served: int = 0
    owed: bool = False
    paceable: bool = False
    generated: int = 0
    offset: int = 0
    last: int | None = None
    cache: object = None
    follower: object = None
    emitted_at: float = 0.0


def quota(decoders, backlog):
    # Spend extra time on queued prompts only under light decode load.
    return 2 if backlog >= 2 and decoders <= 2 else 1


class Engine:
    """Replay-local scheduling. Only the factory selects the public variants."""
    def __init__(self, forward, limit, variant):
        if limit < 1 or variant not in ('optimized', 'ablation', 'baseline'):
            raise ValueError((limit, variant))
        self.deadlines = False
        self.gap_target = .185
        self.decode_cost = .024
        self.block_cost = .028
        self.cuts = self.deferred_blocks = self.infeasible = 0
        self.forward = forward
        self.decode = forward
        self.fast_steps = 0
        self.head_counter = [0]
        self.omit = [False]
        self.tail = self.allow_tail = False
        self.tail_limit = 88 * 1024 // 28
        self.initial_width = 6
        self.grouping = True
        self.parking = None
        self.owners = []
        self.tail_holds = 0
        self.modern = self.promoted = False
        self.coalesce = self.serial = False
        self.paired_active = self.matches = self.shared_commits = 0
        self.repeated_prompt = self.repeated_chunks = 0
        self.extra_service = self.finish_barriers = 0
        self.peak_active = 0
        self.shared_backlog = False
        self.timer = perf_counter
        self.early = self.adaptive_admit = self.learn_cost = False
        self.early_holds = self.admit_holds = self.forced = 0
        self.wait_head = None
        self.wait_rounds = self.cooldown = 0
        self.service = [0.021, 0.020, 0.044]  # decode, silent block, final block
        self.samples = [deque(maxlen=12) for _ in range(3)]
        self.calibrated = self.fallbacks = self.saved_turns = 0
        self.mean_decode = None
        self.reserves = 0
        self.backend = "eager"
        self.limit = limit
        self.transfer_limit = 0
        self.age_aware = False
        self.clock = 0
        self.fair_steps = 0
        self.oldest_turns = 0
        self.finish_turns = 0
        self.bonus_turns = 0
        self.separate = False
        # V9 uses a service quantum in decode calls. Never infer cohorts.
        self.isolate = False
        self.fair_cap = self.redirects = self.streak = 0
        self.previous = None
        self.admission_guard = True
        self.min_backlog = 6
        self.credit = self.swaps = self.catchups = self.holds = 0
        self.age_threshold = 6
        self.turns = 2
        self.width = 4
        self.short_limit = 3
        self.position_budget = 106 * 1024 // 28  # soft KV target, in positions
        self.ceiling = 0
        self.releases = 0
        self.accel = 2
        self.drain_limit = 0
        self.postponed_prefill = 0
        self.fork = None
        self.spare = {}  # Identity of a queued stream -> (length, independent cache)
        self.retained=0
        self.hits = 0
        self.grants = 0
        self.reused = 0
        self.computed = 0
        self.retained_peak = 0
        self.resident_peak = 0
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

    @staticmethod
    def match(source, dest):
        # Preserve every 128-token model boundary. Compute at least the last
        # prompt chunk on its own, including for identical requests.
        n = 128 * (min(len(source),len(dest)-1)//128)
        while n and dest[:n] != source[:n]:
            n -= 128
        return n

    def _save_prefix(self, stream):
        # Reserve one single-use branch for an already arrived destination.
        # The total across all reservations is capped at four chunks.
        if self.retained >= 512:
            return
        for dest in (*self.prefill,*self.waiting):
            if dest.offset or dest in self.spare:
                continue
            n=min(self.match(stream.prompt,dest.prompt),512-self.retained)
            if n:
                self.spare[dest] = n,self.fork(stream.cache,n)
                self.retained+=n
                self.grants+=1
                self.retained_peak=max(self.retained_peak,self.retained)
                return

    def _restore(self, stream):
        if stream in self.spare:
            count,cache=self.spare.pop(stream)
            self.retained-=count
        else:
            count,source = 0,None
            for other in self.decoding:
                if self.parking and other is self.parking.cold:
                    continue
                n = self.match(other.prompt, stream.prompt)
                if n > count:
                    count,source = n,other
            if not count:
                return
            cache = self.fork(source.cache,count)
        stream.cache = cache
        stream.offset = count
        self.hits += 1
        self.reused += count
        self.live_tokens += count

    def occupancy(self):
        return len(self.decoding) + len(self.prefill) + self.paired_active

    def _order_prompts(self):
        # Equal budgets under saturation. Order by prompt work per occupied
        # slot, breaking ties in favor of unshared work. Never preempt a chunk.
        pending = (*self.prefill, *self.waiting)
        def priority(job):
            shared = any(other is not job and job.prompt == other.prompt
                         and job.remaining == other.remaining for other in pending)
            if self.modern:
                return (-len(job.prompt), shared)
            return (-len(job.prompt) / (2 if shared else 1), shared)
        self.prefill = deque(sorted(self.prefill, key=priority))

    def _join(self, owner):
        # Join before either output begins. A follower consumes a real slot.
        # No past tokens, hidden vectors or future inputs are consulted.
        for job in (*self.prefill, *self.waiting):
            if (job.offset or job in self.spare or job.remaining != owner.remaining
                    or job.prompt != owner.prompt):
                continue
            if job in self.prefill:
                self.prefill.remove(job)
            elif self.prefill and not self.prefill[-1].offset:
                # Return an untouched reservation to the front of the queue.
                self.waiting.remove(job)
                self.waiting.appendleft(self.prefill.pop())
            else:
                return
            owner.follower = job
            self.paired_active += 1
            self.matches += 1
            self.repeated_prompt += len(job.prompt)
            self.repeated_chunks += (len(job.prompt)-1)//128
            return

    def _advance(self, stream, ids, commit, emit):
        timed = self.deadlines and bool(stream.generated) and self.tail
        observe = self.learn_cost and not self.tail
        if observe:
            kind = 0 if stream.generated else (2 if commit else 1)
        if timed or observe:
            before=self.timer()
        if self.parking:
            if stream not in self.owners:
                self.owners.append(stream)
            self.parking.prepare(stream,self.owners,self.live_tokens+self.retained+len(ids),
                                 self.drain_limit if self.tail else 0)
        self.live_tokens += len(ids)
        self.peak_tokens = max(self.peak_tokens, self.live_tokens)
        self.resident_peak = max(self.resident_peak, self.live_tokens +
                                 self.retained)
        if not stream.generated:
            self.computed += len(ids)
        self.clock += 1
        runner = self.decode if stream.generated else self.forward
        token, stream.cache = runner(ids, stream.cache, commit)
        if observe:
            # Host-ready observations only. No synchronizing the GPU to measure
            # silent work. Its launch cost can understate actual service time.
            elapsed = self.timer()-before
            self.samples[kind].append(elapsed)
        if stream.generated and self.backend == "piecewise":
            self.fast_steps += 1
        if commit:
            self._commit(stream,token,emit)
            if self.deadlines:
                stream.emitted_at=self.timer()
                if timed:
                    dt=stream.emitted_at-before
                    self.decode_cost=max(.018,min(.040,.8*self.decode_cost+.2*dt))
        else:
            self.prefill.appendleft(stream)

    def _commit(self,stream,token,emit):
        stream.served = self.clock
        stream.last = token
        stream.remaining -= 1
        stream.generated += 1
        emit(stream.key,token)
        if stream.follower is not None:
            emit(stream.follower.key, token)
            self.shared_commits += 1
            if not stream.remaining:
                self.paired_active -= 1
                stream.follower = None
        if self.fair_cap:
            self.streak = self.streak + 1 if self.previous is stream else 1
            self.previous = stream if stream.remaining else None
        if stream.remaining:
            self.decoding.append(stream)
        else:
            self.live_tokens -= stream.offset + stream.generated - 1
            if self.fork is not None:
                self._save_prefix(stream)
            stream.cache = None
            if self.parking:
                self.owners.remove(stream)

    def _repayable(self, short):
        # The exchange can cost first-token latency when prompts are cheap
        # or the queued jobs will also require many decode turns. Enter only
        # with substantial block work and a separated budget distribution.
        if not self.admission_guard or self.ceiling:
            return True
        queued = (*self.prefill,*self.waiting)
        if len(queued)<self.min_backlog or len(self.decoding)<2:
            return False
        blocks = sum((len(s.prompt)-s.offset+127)//128 for s in queued)
        hi = max(x.remaining+x.generated for x in (*short,*queued))
        lo = min(x.remaining+x.generated for x in self.decoding)
        return (hi*2 <= lo and blocks >= 2*len(queued) and
                sum(s.remaining for s in queued) <= 4*blocks)

    def _limit_prefill(self, proposed):
        """Reserve the time to reach each stream in the next decode round."""
        if not self.decoding or not proposed:
            return proposed
        now=self.timer()
        room=min(s.emitted_at+self.gap_target-now-i*self.decode_cost
                 for i,s in enumerate(self.decoding,1))
        # Reserve one possible transfer plus scheduler jitter. A single
        # block is the progress floor when a deadline is already infeasible.
        fit=int((room-.006)/self.block_cost)
        self.infeasible+=int(fit<1)
        admitted=min(proposed,max(1,fit))
        self.cuts+=int(admitted<proposed)
        self.deferred_blocks+=proposed-admitted
        return admitted

    def _worth_staging(self, pending):
        # Forecast the next admissions in units of one token service. Both
        # alternatives see the same arrived jobs. No future traffic assumed.
        if self.waiting or not self.decoding:
            return False
        def forecast(limit,width,group):
            active=[(x.remaining,len(x.prompt)+x.generated-1) for x in self.decoding]
            work=[(x.remaining,len(x.prompt),x.offset) for x in pending]
            branches=[self.spare.get(x,(0,))[0] for x in pending]
            served=0
            peak=0
            intervals=0
            while work:
                remaining,n,off=work[0]
                occupied=sum(k for _,k in active)+off+sum(branches)
                room=limit-occupied
                hold=(group and len(active)>=2 and not off and
                      sum(k-j for _,k,j in work)>=limit*7//8)
                if not active or (not hold and room>=min(n-off,128)):
                    off+=branches[0]
                    branches[0]=0
                    off+=min(n-off,128*min(width,max(1,room//128)))
                    work[0]=(remaining,n,off)
                    if off==n:
                        active.append((remaining-1,n))
                        work.pop(0)
                        branches.pop(0)
                peak=max(peak,sum(k for _,k in active)+sum(branches)+(work[0][2] if work else 0))
                if not work:
                    break
                served+=len(active)
                intervals+=1
                active=[(r-1,k+1) for r,k in active if r>1]
                if intervals>128:
                    return None
            return served,peak
        a=forecast(self.position_budget,self.width,False)
        b=forecast(self.tail_limit,self.initial_width,self.grouping)
        return bool(a and b and a[0]-b[0]>=4 and b[1]<=self.tail_limit
                    and b[1]-min(len(x.prompt) for x in (*pending,*self.decoding))<=2480)

    def _release(self, emit):
        # Predict appends through the next release in stable round-robin order.
        owners = list(self.decoding)
        n = len(owners)
        if n < 2:
            return
        first = min(owners, key=lambda x:x.remaining)
        excess = self.live_tokens + (first.remaining-1)*n + owners.index(first)+1 - self.position_budget
        if excess <= 0:
            return
        count = min(self.accel, first.remaining, (excess+n-2)//(n-1))
        if self.fair_cap:
            prior = self.streak if self.previous is first else 0
            count = min(count, max(0,self.fair_cap-prior))
        if not count:
            return
        rank = self.decoding.index(first)
        for _ in range(count):
            self.decoding.remove(first)
            self._advance(first,(first.last,),True,emit)
            self.releases += 1
        if first.remaining:
            self.decoding.insert(rank, self.decoding.pop())

    def _forecast(self,kind):
        # Trust the central half of recent service samples only when stable.
        # Silent prefill launch time is a lower bound on GPU work.
        v=sorted(self.samples[kind])
        prior=self.service[kind]
        if len(v)>=6:
            mid=v[len(v)//2]
            spread=v[3*len(v)//4]-v[len(v)//4]
            if .65*prior<=mid<=1.5*prior and spread<=.22*mid:
                self.calibrated+=1
                estimate=.35*prior+.65*mid
                return max(prior,estimate) if kind==1 else estimate
        self.fallbacks+=1
        return prior

    def _reserve(self):
        v=sorted(self.samples[0])
        if len(v)<6:
            return .004
        return .003+min(.006,v[int(.85*len(v))]-v[len(v)//2])

    def _admission_capacity(self):
        # A temporary limit applies only to new entrants. A waiting head
        # gets the normal capacity after at most two constrained decisions.
        if not self.adaptive_admit or not self.waiting or self.tail or self.admit_holds>=4:
            return self.limit
        head=self.waiting[0]
        if self.wait_head is not head:
            self.wait_head=head
            self.wait_rounds=0
        if self.wait_rounds>=2:
            self.forced+=1
            return self.limit
        if not self.decoding or self.limit<=6 or self.occupancy()>=self.limit:
            return self.limit
        total=len(self.waiting)+self.occupancy()
        budgets={x.remaining+x.generated for x in (*self.decoding,*self.prefill,*self.waiting)}
        if total<=6 or len(budgets)<2 or len(self.decoding)<3:
            return self.limit
        # Next-round upper estimate if new work converts to active decodes.
        # Only defer when a slot can free soon or prefill is already queued.
        dec=self._forecast(0)
        next_prompt=self.prefill[0] if self.prefill else head
        work=self._forecast(2 if len(next_prompt.prompt)-next_prompt.offset<=128 else 1)
        risk=min(self.limit,total)*dec+work+self._reserve()
        if risk>.165 and min(self.limit,total)>6 and (self.prefill or min(x.remaining for x in self.decoding)<=2):
            self.admit_holds+=1
            self.wait_rounds+=1
            return 6
        return self.limit

    def _protect(self,budget):
        if self.cooldown:
            self.cooldown-=1
            return budget
        if self.early_holds>=3 or len(self.prefill)+len(self.waiting)<2:
            return budget
        if not budget or not self.decoding or not self.prefill:
            return budget
        head=self.prefill[0]
        if all(x.generated+x.remaining==head.remaining for x in self.decoding):
            return budget
        # Preserve one full prompt turn after a hold. No output is buffered.
        dec=self._forecast(0)
        now=self.timer()
        blocks=(len(head.prompt)-head.offset+127)//128
        cost=self._forecast(2 if blocks==1 else 1)
        # Delay a final block only if a decoder will finish next round.
        # Skip holds when the deadline is infeasible even with decode alone.
        imminent=any(x.remaining==1 for x in self.decoding)
        if not imminent and (blocks==1 or min(x.remaining for x in self.decoding)>3):
            return budget
        room=min(.145-(now-x.emitted_at)-i*dec for i,x in enumerate(self.decoding,1))
        if (room>=0 or imminent) and room<cost+self._reserve() and len(self.decoding)>=3:
            self.saved_turns+=int(imminent)
            self.early_holds+=1
            self.cooldown=2
            return 0
        return budget

    def step(self, arrivals, emit):
        for req in arrivals:
            s = Stream(req['request_id'], tuple(req['prompt_ids']), req['output_tokens'])
            if not s.prompt or s.remaining < 0:
                raise ValueError('Expected nonempty prompt and nonnegative budget')
            if s.remaining:
                self.waiting.append(s)
        # Near capacity with equal budgets, favor the nearest completion.
        # Give older streams priority after at least one pass plus slack.
        # No arrival times, fixture labels or future requests are used.
        age_round = bool(self.age_aware and self.waiting and self.decoding and
                  len(self.waiting)+self.occupancy() >= self.limit-1 and
                  all(s.remaining+s.generated==self.decoding[0].remaining+self.decoding[0].generated
                      for s in (*self.waiting,*self.prefill,*self.decoding)))
        if self.fair_cap and age_round and not self.shared_backlog:
            untouched = [s.prompt for s in (*self.prefill,*self.waiting) if not s.offset]
            self.shared_backlog = len(set(untouched)) < len(untouched)
        had_prefill = bool(self.prefill)
        bonus = None
        isolated = False
        exchange = False
        if age_round:
            self.fair_steps += 1
            mixed = False
            dec=list(self.decoding)
            self.decoding.clear()
            # Allow one extra turn when at least three streams share service.
            for _ in range(7 if self.fair_cap and (self.shared_backlog or len(dec)!=2) else 6):
                if not dec:
                    break
                earliest=min(dec,key=lambda x:x.served)
                focus=min(dec,key=lambda x:(x.remaining,-x.offset))
                age_limit = max(6, 3*len(dec)//2)
                if self.clock - earliest.served >= age_limit or earliest.owed:
                    pick = earliest
                    self.oldest_turns += 1
                else:
                    pick = focus
                    self.finish_turns += 1
                if (self.fair_cap and len(dec)>1 and self.previous is pick
                        and self.streak >= self.fair_cap):
                    pick = min((x for x in dec if x is not pick),key=lambda x:x.served)
                    self.redirects += 1
                pick.owed = False
                dec.remove(pick)
                self._advance(pick,(pick.last,),True,emit)
                if self.decoding:
                    dec.append(self.decoding.pop())
                if not self.prefill and not pick.remaining:
                    break
            self.decoding.extend(dec)
        else:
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
                if self.fair_cap:
                    cap = int(not self.redirects and self.previous is not focus)
                donors = {x for x in peers[:min(cap,focus.remaining-1)]}
                self.transfers += len(donors)
            if self.serial and not self.modern:
                begin = self.timer()
            # After all first tokens, amortize rotations over two tokens
            # only in a small homogeneous tail. No callback is postponed.
            double = (self.tail and self.grouping and self.drain_limit and not self.waiting and not self.prefill
                      and 2<=len(current)<=4 and self.live_tokens>2480 and
                      all(x.generated>=2 and x.remaining+x.generated==largest<=self.drain_limit for x in current))
            for s in current:
                protected = s.owed
                s.owed = s in donors
                if s.owed:
                    self.decoding.append(s)
                    continue
                if self.pace and not protected and (not self.rotate or s.paceable) and 2 * (s.remaining+s.generated) <= largest:
                    short.append(s)
                else:
                    self._advance(s, (s.last,), True, emit)
                    if double and s.remaining:
                        self.decoding.pop()
                        self._advance(s,(s.last,),True,emit)
            mixed = bool(short)
            if self.isolate and short and self._repayable(short):
                # One prompt block competes with up to two short decodes.
                # Never stack them. FIFO within the short queue bounds bypasses.
                isolated = True
                self.ceiling = max(self.ceiling, max(x.generated+x.remaining for x in short))
                # A final block starts another latency clock. When an older
                # short stream needs more than one exchange, defer the new clock.
                closing = (self.serial and self.prefill and short[0].remaining > self.turns and
                           len(self.prefill[0].prompt)-self.prefill[0].offset <= 128)
                if closing:
                    self.finish_barriers += 1
                exchange = (closing or not self.prefill or len(short) >= self.short_limit or
                            self.clock - short[0].served >= self.age_threshold)
                # Estimate the observed service cost before any discretionary work.
                # Time is a hint only. It cannot affect token selection.
                slow = False
                if self.serial and not self.modern:
                    cost = (self.timer()-begin) / (len(current)-len(short))
                    prev = self.mean_decode
                    slow = prev is not None and cost > prev
                    self.mean_decode = cost if prev is None else .8*prev + .2*cost
                picks = []
                if exchange:
                    self.swaps += 1
                    for _ in range(min(self.turns, len(short))):
                        picks.append(short.popleft())
                self.deferred_decodes += len(short)
                self.decoding.extend(short)
                for pick in picks:
                    self._advance(pick,(pick.last,),True,emit)
                # After the first quarter of service, fill a spare decode turn. The second
                # forward consumes the just-emitted token. Never delay emit.
                # V12 reserves that second turn for incumbent service.
                if (self.serial and not self.modern and len(picks) == 1 and picks[0].remaining
                        and 3*picks[0].generated >= picks[0].remaining
                        and self.streak < self.fair_cap):
                    pick = picks[0]
                    if slow and pick.generated < pick.remaining:
                        self.reserves += 1
                    else:
                        self.decoding.pop()
                        self._advance(pick, (pick.last,), True, emit)
                        self.extra_service += 1
            elif short:
                s = short.popleft()
                # Rescue at most one more aged short stream per mixed round.
                if self.age_aware and short and self.clock - short[0].served >= 12:
                    bonus = short.popleft()
                    self.bonus_turns += 1
                self.deferred_decodes += len(short)
                # V2 appended the served stream FIRST, giving it the next turn too.
                # In V3, queue the waiting peers before requeuing the served stream.
                if self.rotate:
                    self.decoding.extend(short)
                self._advance(s, (s.last,), True, emit)
                if bonus is not None:
                    self._advance(bonus, (bonus.last,), True, emit)
                if not self.rotate:
                    self.decoding.extend(short)
            for _ in range(len(donors)):
                self.decoding.remove(focus)
                self._advance(focus,(focus.last,),True,emit)
            # At the end of catch-up, project KV growth until the next
            # natural completion. Advance a near-finished owner immediately
            # only when this would cross the soft watermark. No extra prefill.
            if (self.isolate and self.drain_limit and not self.waiting and
                    not self.prefill and not mixed and len(self.decoding)>1 and
                    all(x.generated+x.remaining <= self.drain_limit for x in self.decoding)):
                self._release(emit)
        # Start expensive prompts early. Python sorting preserves FIFO ties.
        if age_round and self.waiting:
            self.waiting=deque(sorted(self.waiting,key=lambda x:-len(x.prompt)))
        capacity=self._admission_capacity()
        while self.waiting and self.occupancy() < capacity:
            incoming = self.waiting.popleft()
            # Never demote a decoder solely because a larger job joins later.
            if self.rotate:
                incoming.paceable = any(2*incoming.remaining <= peer.remaining+peer.generated
                                        for peer in self.decoding)
            self.prefill.append(incoming)
        self.peak_active = max(self.peak_active, self.occupancy())
        if self.shared_backlog and age_round and self.prefill and not self.prefill[0].offset:
            self._order_prompts()
        # For uniform budgets expose long reusable prefixes first. At the
        # first completion allow one recent long prompt to win a length tie.
        # Committed chunks stay pinned. All subsequent ties are stable.
        if (self.modern and self.prefill and not self.prefill[0].offset
                and not self.shared_backlog and not self.promoted
                and len(self.prefill) >= 3 and
                all(x.generated+x.remaining == self.prefill[0].remaining
                    for x in (*self.decoding,*self.prefill,*self.waiting))):
            if not self.decoding:
                self.prefill = deque(sorted(self.prefill,key=lambda x:-len(x.prompt)))
            else:
                pick = max(reversed(self.prefill),key=lambda x:len(x.prompt))
                self.prefill.remove(pick)
                self.prefill.appendleft(pick)
                self.promoted = True
        budget = quota(len(self.decoding), len(self.prefill)+len(self.waiting)) if self.adaptive else 1
        # Earn one credit per missed prefill round during contention.
        # Spend only after the budget classes reunite, on one queued prompt.
        if age_round:
            budget = 1
        # Recover first-token progress after a fairness redirect, only in a
        # homogeneous drain with few active decoders and no queued arrivals.
        paired = (self.fair_cap and self.redirects and not self.waiting and
                  bool(self.prefill) and len(self.decoding)<=(4 if self.shared_backlog else 3) and
                  all(x.generated+x.remaining == self.prefill[0].remaining
                      for x in (*self.decoding,*self.prefill)))
        if paired:
            budget = 2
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
        # A completion during decode can open a slot after the decision above.
        # Only defer an entirely new prefill queue. Existing work always advances.
        if self.separate and not had_prefill and bonus is not None and self.prefill:
            self.postponed_prefill += 1
            budget = 0
        catchup = False
        if self.isolate:
            if not self.prefill and not self.waiting:
                self.credit = self.ceiling = 0
            elif isolated and exchange:
                # One lost opportunity, including when admission was blocked.
                self.credit = min(48, self.credit + 1)
                budget = 0
            elif isolated:
                budget = 1
            elif (self.credit and self.prefill and not age_round and
                  all(x.remaining+x.generated <= self.ceiling for x in self.decoding)):
                head = self.prefill[0]
                # Mixed remaining service can make grouping counterproductive.
                # Only change V12 at the start of a homogeneous recovery phase.
                if self.allow_tail and not self.drain_limit:
                    pending = (*self.prefill,*self.waiting)
                    self.tail = (sum(len(x.prompt)-x.offset for x in pending)>self.position_budget
                                 and all(x.generated+x.remaining==head.remaining
                                         for x in (*self.decoding,*pending)) and self._worth_staging(pending))
                    if self.tail:
                        self.position_budget=self.tail_limit
                        self.width=self.initial_width
                left = len(head.prompt)-head.offset
                space = self.position_budget - self.live_tokens - self.retained
                # Only accelerate a single queued head. Keep the ceiling soft
                # so every request can progress even at a tiny cache budget.
                # Avoid filling the last wave with nearly finished owners.
                # When pending work alone can fill the budget, finish one of
                # two active owners before opening another latency clock.
                backlog = sum(len(x.prompt)-x.offset for x in (*self.prefill,*self.waiting))
                consolidate = (self.tail and self.grouping and not head.offset and len(self.decoding)>=2
                               and backlog >= self.position_budget*7//8
                               and all(x.remaining<=self.ceiling for x in (*self.prefill,*self.waiting)))
                if consolidate:
                    self.tail_holds += 1
                if consolidate or (self.decoding and space < min(left,128)):
                    budget = 0
                    self.holds += 1
                else:
                    budget = min(self.width, 1+self.credit, (left+127)//128,
                                 max(1,space//128))
                    catchup = True
                    self.drain_limit = self.ceiling
                recovering = False
        # Only a completed prompt gives a host-ready timing boundary.
        # Estimate block cost across consecutive work on the same owner.
        if self.early and not (self.tail or catchup or recovering or age_round or isolated):
            budget=self._protect(budget)
        if self.deadlines and self.tail and catchup:
            budget=self._limit_prefill(budget)
        sample = self.modern and catchup and budget >= 2
        if sample:
            start_blocks = self.timer()
        for index in range(budget):
            if not self.prefill:
                break
            if index:
                self.extra_chunks += 1
                if catchup:
                    self.credit -= 1
                    self.catchups += 1
                elif recovering:
                    self.blocked_rounds -= 1
                    self.repaid_chunks += 1
            s = self.prefill.popleft()
            if not s.offset:
                if self.coalesce:
                    self._join(s)
                if self.fork is not None:
                    self._restore(s)
            ids = s.prompt[s.offset:s.offset + 128]
            s.offset += len(ids)
            self._advance(s, ids, s.offset == len(s.prompt), emit)
            if sample and s.generated and index:
                seconds = max(1e-6, (self.timer()-start_blocks)/(index+1))
                if self.deadlines and self.tail:
                    self.block_cost=max(.024,min(.045,.75*self.block_cost+.25*seconds))
                self.width = max(2,min(6,int((.169 if self.tail and self.grouping else .155)/seconds)))
            if len(self.decoding) > 2 and not (recovering or catchup or paired):
                break
        if not self.prefill and not self.waiting:
            self.blocked_rounds = 0
        if not self.has_work():
            self.drain_limit = self.credit = self.ceiling = 0


class Parking:
    """One cold owner. Rotate using two non-overlapping host slots on one stream."""
    def __init__(self,save,load):
        self.save,self.load=save,load
        self.cold=None
        self.slot=0
        self.writes=self.reads=self.positions=0

    def prepare(self,active,owners,forecast,drain):
        old=self.cold
        if old is not None and active is not old:
            return
        if old is None and (not drain or forecast<=2480):
            return
        victim=None
        if forecast>2480:
            # Most recently served is normally furthest from its next turn.
            victim=max((s for s in owners if s is not active and s.generated
                        and s.cache is not None and s.offset>=384),
                       key=lambda s:s.served,default=None)
        if victim:
            size=victim.offset+victim.generated-1
            self.save(victim.cache,size,1-self.slot)
            victim.cache=None
            self.writes+=1
            self.positions+=size
        if old:
            old.cache=self.load(old.offset+old.generated-1,self.slot)
            self.reads+=1
        if victim:
            self.slot=1-self.slot
        self.cold=victim


def pinned_store(config,device):
    """Lossless storage only. All model math stays on the assigned GPU."""
    import torch
    from transformers.cache_utils import DynamicCache
    heads=config.num_key_value_heads
    dim=getattr(config,'head_dim',None) or config.hidden_size//config.num_attention_heads
    slots=torch.empty((2,config.num_hidden_layers,2,832*heads*dim),
                      dtype=torch.float16,device='cpu',pin_memory=True)
    def buf(i,j,slot,n):
        return slots[slot,i,j,:n*heads*dim].view(1,heads,n,dim)
    @torch.inference_mode()
    def save(cache,n,slot):
        if len(cache.layers)!=config.num_hidden_layers or n>832:
            raise RuntimeError('Invalid cache extent')
        for i,layer in enumerate(cache.layers):
            for j,t in enumerate((layer.keys,layer.values)):
                dst=buf(i,j,slot,n)
                if t.shape!=dst.shape or t.dtype!=dst.dtype:
                    raise RuntimeError('Unexpected KV format')
                dst.copy_(t,non_blocking=True)
    @torch.inference_mode()
    def load(n,slot):
        cache=DynamicCache(config=config)
        for i in range(config.num_hidden_layers):
            k,v=(buf(i,j,slot,n).to(device,non_blocking=True) for j in range(2))
            cache.update(k,v,i)
        return cache
    return Parking(save,load)


class PiecewiseDecode:
    """One request per replay. Only fixed-shape tensor work is recorded.

    All buffers belong to one engine. Calls must be serial on one CUDA stream.
    Dynamic attention and cache writes never enter a graph capture.
    """
    def __init__(self, target, device, width=1):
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
        self.width = width
        self.scratch = None
        self.token = torch.zeros((1,width), device=device, dtype=torch.long)
        self.pos = torch.zeros_like(self.token)
        self.attn = torch.zeros((1,width,hidden), device=device, dtype=torch.float16)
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
                    self._record(index)
            side.synchronize()
            # Replay is always 0..N in order. Each segment's q/k/v is consumed
            # before the next one starts. Only persistent buffers cross boundaries.
            pool = torch.cuda.graph_pool_handle()
            for index in range(len(self.layers)+1):
                graph = torch.cuda.CUDAGraph()
                graph.capture_begin(pool=pool)
                try:
                    outputs = self._record(index)
                finally:
                    graph.capture_end()
                self.segments.append((graph, outputs))
        parent.wait_stream(side)

    def _record(self, index):
        import torch
        out = self._segment(index)
        if self.width == 1 or index == len(self.layers):
            return out
        # Every layer consumes the same scratch before the next replay.
        # Avoid retaining 28 separate block-sized query tensors.
        if self.scratch is None:
            self.scratch = tuple(torch.empty_like(t) for t in out)
        for dst, src in zip(self.scratch, out):
            dst.copy_(src)
        return self.scratch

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
            normalized = self.model.norm(x)
            return self.target.lm_head(normalized[:, -1:, :] if getattr(self,"width",1)>1 else normalized)
        layer = self.layers[index]
        self.residual.copy_(x)
        x = layer.input_layernorm(x)
        attention = layer.self_attn
        def project(proj):
            return proj(x).view(1,getattr(self,"width",1),-1,attention.head_dim).transpose(1,2)
        q,k,v = (project(proj) for proj in
                 (attention.q_proj, attention.k_proj, attention.v_proj))
        q,k = self.rope(q,k,self.cos,self.sin)
        return q,k,v

    def block(self, ids, cache, commit):
        """Full aligned block, single unpadded request and its own DynamicCache."""
        import torch
        from transformers.cache_utils import DynamicCache
        if len(ids) != self.width or self.width != 128:
            raise ValueError("Expected one full prompt block")
        if cache is None:
            cache = DynamicCache(config=self.target.config)
        past = int(cache.get_seq_length())
        device = self.token.device
        self.token.copy_(torch.as_tensor([ids], dtype=torch.long, device=device))
        self.pos.copy_(torch.arange(past,past+self.width,device=device).view(1,-1))
        mask = None
        if past:
            # Query row i sees exactly the keys through past+i.
            mask = torch.ones((1,1,self.width,past+self.width),
                              device=device,dtype=torch.bool).tril_(diagonal=past)
        for i,layer in enumerate(self.layers):
            graph,(q,k,v) = self.segments[i]
            graph.replay()
            # A new cache may keep its input tensors. Never let it alias
            # scratch. Existing append operations concatenate into new storage.
            if not past:
                k,v = k.clone(),v.clone()
            keys, values = cache.update(k,v,i)
            if not commit and i+1 == len(self.layers):
                # The last layer's KV is the final dependency of a silent block.
                return None,cache
            a = layer.self_attn
            out,_ = self.attend(a,q,keys,values,attention_mask=mask,
                                dropout=0.0,scaling=a.scaling,is_causal=not past)
            self.attn.copy_(out.reshape_as(self.attn))
        graph, logits = self.segments[-1]
        graph.replay()
        return logits,cache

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


def fork_prefix(cache, count, config):
    """Copy only fully computed prompt blocks into independent layer storage."""
    import torch
    from transformers.cache_utils import DynamicCache
    if count <= 0 or count % 128 or count > int(cache.get_seq_length()):
        raise ValueError('Invalid cache prefix')
    branch = DynamicCache(config=config)
    for index, layer in enumerate(cache.layers):
        keys = layer.keys[..., :count, :].clone(memory_format=torch.contiguous_format)
        values = layer.values[..., :count, :].clone(memory_format=torch.contiguous_format)
        branch.update(keys, values, index)
    if int(branch.get_seq_length()) != count:
        raise RuntimeError('Incorrect prefix position')
    return branch


def prefill_call(target, x, cache, skip_head):
    """Preserve the transformer and cache. Only omit an unused vocabulary projection."""
    if skip_head:
        return target.model(input_ids=x, past_key_values=cache,
                            use_cache=True, return_dict=True)
    return target(input_ids=x, past_key_values=cache, use_cache=True,
                  logits_to_keep=1, return_dict=True)


def make_engine(context, variant):
    import torch

    prompt_graph = None
    counter = [0]
    omit = [variant in ("optimized","ablation")]

    @torch.inference_mode()
    def forward(ids, cache, commit):
        if prompt_graph is not None and len(ids)==128:
            logits, cache = prompt_graph.block(ids,cache,commit)
            if not commit:
                counter[0] += 1
                return None, cache
            return logits[0,-1].argmax().item(),cache
        x = torch.tensor([ids], dtype=torch.long, device=context.device)
        skip = omit[0] and not commit and hasattr(context.target, 'model')
        out = prefill_call(context.target, x, cache, skip)
        if skip:
            counter[0] += 1
        token = out.logits[0, -1].argmax().item() if commit else None
        return token, out.past_key_values

    # Ablate early deadline protection only.
    mode = 'optimized' if variant == 'ablation' else variant
    engine = Engine(forward, context.max_active, mode)
    if variant != "baseline":
        configure(engine, CANDIDATE)
        engine.early = variant=="optimized"
    engine.head_counter = counter
    engine.omit = omit
    if variant in ('optimized','ablation'):
        engine.transfer_limit = 3
        engine.age_aware = True
        engine.separate = True
    if (variant in ('optimized','ablation') and str(context.device).startswith('cuda')
            and hasattr(context.target, 'model')):
        with torch.inference_mode():
            decoder = PiecewiseDecode(context.target, context.device)
            if variant in ("optimized","ablation"):
                engine.parking = pinned_store(context.target.config,context.device)
            if variant in ("optimized","ablation"):
                prompt_graph = PiecewiseDecode(context.target, context.device, 128)

        @torch.inference_mode()
        def decode(ids,cache,commit):
            if len(ids)!=1 or not commit or cache is None:
                raise ValueError('Unexpected decode input')
            logits = decoder.logits(ids[0],cache)
            return logits[0,-1].argmax().item(),cache

        if variant in ('optimized','ablation'):
            @torch.inference_mode()
            def fork(cache, count):
                return fork_prefix(cache, count, context.target.config)
            engine.fork = fork
        engine.decode = decode
        engine.backend = 'piecewise'
    return engine
