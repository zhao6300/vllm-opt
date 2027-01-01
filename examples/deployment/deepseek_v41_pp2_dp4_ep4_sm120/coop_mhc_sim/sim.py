# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Wait-for simulation of the SM120 mega mHC cooperative launch under DP x PP=2.

Each (dp, pp) worker owns one GPU with `--sms` SM slots and three streams:
`main`, `bcast` (PPHandler's sampled-token/draft broadcasts) and `c10d` (the
PP activation isend/irecv). The per-step op order follows the code:

- `gpu_worker.Worker.execute_model`: PP1 receives activations, PP0 sends them
  through the send ring after its forward.
- `model_runner.execute_model`: `update_pp_decode_requests(has_forward)`
  runs before the zero-token early return, so an idle step on PP0 posts the
  deferred receive (`PPHandler.get_prev_sampled_outputs`) before the dummy
  batch's forward. A real step posts it from `sample_tokens` after the forward.
- `model_runner.sample_tokens`: the last rank broadcasts the sampled tokens,
  then runs the DSpark drafter, then broadcasts the drafts.
- Each forward (target and drafter) has an mHC and two EP collectives per
  layer; the EP group spans the DP ranks of one PP stage.
- An NCCL op holds its SM slot from dispatch until every peer has dispatched
  the matching op. `--coop` makes the mHC wait until every SM slot is free at
  once, as FlashInfer's SM120 mega mHC does (grid = all SMs, one CTA per SM,
  cudaLaunchAttributeCooperative). `--policy reserve` also stops other
  streams from dispatching while a cooperative grid waits.

Idle steps are what LMCache's WAITING_FOR_REMOTE_KVS requests produce under
DP > 1: the scheduler emits a zero-token step (`skip_idle_steps` is off) and
the DP busy loop follows it with `execute_dummy_batch`.

Run: python sim.py            (the A/B matrix)
     python sim.py --trace 3  (one deadlock, with its wait-for cycle)
"""

import argparse
import collections
import random
from dataclasses import dataclass, field

STREAMS = ("main", "bcast", "c10d", "eplb")
FIXES = ("none", "idle-recv", "idle-recv+wait")


@dataclass
class Op:
    kind: str  # k: kernel, c: cooperative kernel, n: NCCL op, w: stream wait
    name: str
    ctas: int = 1
    dur: int = 1
    comm: tuple | None = None
    seq: int = -1
    wait_stream: str = ""
    wait_count: int = 0
    dispatched: int = 0
    finished: int = 0
    sms: int = 1  # SM slots each CTA of an NCCL op holds (0: copy engine)
    ends: list = field(default_factory=list)
    chan_end: dict = field(default_factory=dict)


class Gpu:
    def __init__(self, key, nsm):
        self.key = key
        self.nsm = nsm
        self.free = nsm
        self.ops = {s: [] for s in STREAMS}
        self.done = dict.fromkeys(STREAMS, 0)
        self.comm_seq = collections.Counter()

    def outstanding(self):
        return sum(len(self.ops[s]) - self.done[s] for s in STREAMS)

    def head(self, stream):
        ops = self.ops[stream]
        i = self.done[stream]
        return ops[i] if i < len(ops) else None


class Sim:
    def __init__(self, args, plan, rng):
        self.a = args
        self.plan = plan
        self.rng = rng
        self.dp = len(plan)
        self.gpus = {
            (d, p): Gpu((d, p), args.sms) for d in range(self.dp) for p in (0, 1)
        }
        self.flags = set()
        self.results = {}
        self.barriers = collections.defaultdict(set)
        self.resident = collections.defaultdict(set)
        self.freed_rows = {}
        self.tick = 0
        self.workers = {}
        self.blocked = {}
        for d in range(self.dp):
            self.workers[(d, 0)] = self.pp0(d)
            self.workers[(d, 1)] = self.pp1(d)
        self.pending = dict.fromkeys(self.workers)

    # ---------------------------------------------------------------- CPU side

    def members(self, comm):
        kind, x = comm
        if kind in ("ep", "eplb"):
            return [(d, x) for d in range(self.dp)]
        return [(x, 0), (x, 1)]

    def enq(self, g, stream, op):
        if op.kind == "n":
            op.ctas = self.a.nccl_ctas
            sm_free = {
                "nccl": (),
                "ce": ("pp", "bc"),
                "ce-act": ("pp",),
                "ce-event": ("pp", "bc"),
            }
            if op.comm[0] in sm_free[self.a.pp_transport]:
                op.ctas, op.sms = 1, 0
            op.seq = g.comm_seq[op.comm]
            g.comm_seq[op.comm] += 1
        return ("enq", g, stream, op)

    def wait_on(self, g, stream, other):
        return self.enq(
            g,
            stream,
            Op("w", f"wait {other}", wait_stream=other, wait_count=len(g.ops[other])),
        )

    def dur(self):
        return self.rng.randint(1, self.a.max_dur)

    def forward(self, g, layers, pp, tag):
        for i in range(layers):
            yield self.enq(g, "main", Op("k", f"{tag} attn{i}", g.nsm, self.dur()))
            if self.a.coop:
                ctas = g.nsm - self.a.coop_headroom
                yield self.enq(g, "main", Op("c", f"{tag} mhc{i}", ctas, self.dur()))
            else:
                yield self.enq(g, "main", Op("k", f"{tag} mhc{i}", g.nsm, self.dur()))
            yield self.enq(g, "main", Op("n", f"{tag} ep-dispatch{i}", comm=("ep", pp)))
            yield self.enq(g, "main", Op("k", f"{tag} moe{i}", g.nsm, self.dur()))
            yield self.enq(g, "main", Op("n", f"{tag} ep-combine{i}", comm=("ep", pp)))

    def eplb(self, g, pp, t):
        every = self.a.eplb_every
        if every and t % every == every - 1:
            yield self.wait_on(g, "eplb", "main")
            yield self.enq(g, "eplb", Op("n", f"eplb transfer({t})", comm=("eplb", pp)))

    def gate(self, d, t):
        need = []
        if t >= 2:
            need.append(("result", d, t - 2))
        if t >= 1 and not self.plan[d][t - 1].real:
            need += [("done", (d, 0), t - 1), ("done", (d, 1), t - 1)]
        return ("flags", need)

    def post_recvs(self, g, d, queue):
        slot = queue[0]
        if isinstance(slot, tuple) and slot[0] == "deferred":
            _, t, drafts = slot
            # Over PCIe events, the host waits for the sender to queue its send.
            hosted = self.a.pp_transport == "ce-event"
            if hosted:
                yield ("flags", [("sent", d, "sampled", t)])
            yield self.wait_on(g, "bcast", "main")
            yield self.enq(g, "bcast", Op("n", f"recv sampled({t})", comm=("bc", d)))
            if drafts:
                if hosted:
                    yield ("flags", [("sent", d, "drafts", t)])
                yield self.enq(g, "bcast", Op("n", f"recv drafts({t})", comm=("bc", d)))
            queue[0] = ("pending", t, len(g.ops["bcast"]))

    def freed(self, d, t):
        """Whether every row of the slot step `t` consumes was freed."""
        key = (0 if self.a.tp else d, t)
        if key not in self.freed_rows:
            self.freed_rows[key] = self.rng.random() < self.a.exclude_prob
        return self.freed_rows[key]

    def pp0(self, d):
        g = self.gpus[(d, 0)]
        queue = collections.deque([None, None])
        sends = []
        for t, step in enumerate(self.plan[d]):
            yield self.gate(d, t)
            if step.real and len(sends) >= 2:
                yield self.enq(
                    g,
                    "main",
                    Op(
                        "w",
                        f"send ring slot ({t - 2})",
                        wait_stream="c10d",
                        wait_count=sends[-2],
                    ),
                )
            slot = queue.popleft()
            queue.append(None)
            if not step.real and self.a.fix == "none":
                yield from self.post_recvs(g, d, queue)
            if slot is not None and (
                self.a.fix == "idle-recv+wait" or not self.freed(d, t)
            ):
                yield self.enq(
                    g,
                    "main",
                    Op(
                        "w",
                        f"token_wait({slot[1]})",
                        wait_stream="bcast",
                        wait_count=slot[2],
                    ),
                )
            if not self.a.tp:
                yield ("barrier", ("dp", 0, t), self.dp)
            yield from self.forward(
                g, self.a.layers, 0, f"fwd({t})" if step.real else f"dummy({t})"
            )
            if not step.real and self.a.fix != "none":
                yield from self.post_recvs(g, d, queue)
            if step.real:
                yield self.enq(g, "main", Op("k", f"send copy({t})", 1, 1))
                yield self.wait_on(g, "c10d", "main")
                yield self.enq(g, "c10d", Op("n", f"isend act({t})", comm=("pp", d)))
                sends.append(len(g.ops["c10d"]))
                yield ("set", ("meta", d, t))
                if step.need_sampled:
                    queue[-1] = ("deferred", t, step.drafts)
                yield from self.post_recvs(g, d, queue)
            yield from self.eplb(g, 0, t)
            yield ("set", ("done", (d, 0), t))
        # The steps after the run would post the last receives.
        for _ in range(len(queue)):
            yield from self.post_recvs(g, d, queue)
            queue.rotate(-1)

    def pp1(self, d):
        g = self.gpus[(d, 1)]
        for t, step in enumerate(self.plan[d]):
            yield self.gate(d, t)
            if step.real:
                yield ("flags", [("meta", d, t)])
                yield self.wait_on(g, "c10d", "main")
                yield self.enq(g, "c10d", Op("n", f"irecv act({t})", comm=("pp", d)))
                yield self.wait_on(g, "main", "c10d")
            else:
                yield ("result", ("result", d, t), None)
            if not self.a.tp:
                yield ("barrier", ("dp", 1, t), self.dp)
            tag = f"fwd({t})" if step.real else f"dummy({t})"
            yield from self.forward(g, self.a.layers, 1, tag)
            if step.real:
                yield self.enq(g, "main", Op("k", f"sample({t})", 1, 1))
                yield ("result", ("result", d, t), (g, "main", len(g.ops["main"])))
                if step.need_sampled:
                    yield self.wait_on(g, "bcast", "main")
                    yield self.enq(
                        g, "bcast", Op("n", f"send sampled({t})", comm=("bc", d))
                    )
                    yield ("set", ("sent", d, "sampled", t))
            if self.a.spec:
                yield from self.forward(
                    g,
                    self.a.draft_layers,
                    1,
                    f"draft({t})" if step.real else f"dummy draft({t})",
                )
                if step.real and step.need_sampled and step.drafts:
                    yield self.wait_on(g, "bcast", "main")
                    yield self.enq(
                        g, "bcast", Op("n", f"send drafts({t})", comm=("bc", d))
                    )
                    yield ("set", ("sent", d, "drafts", t))
            yield from self.eplb(g, 1, t)
            yield ("set", ("done", (d, 1), t))

    def flag_ok(self, f):
        if f[0] == "result":
            r = self.results.get(f)
            if r is None:
                return False
            if r is True:
                return True
            gpu, stream, count = r
            return gpu.done[stream] >= count
        return f in self.flags

    def try_request(self, w, req):
        kind = req[0]
        if kind == "enq":
            _, g, stream, op = req
            if g.outstanding() >= self.a.queue_depth:
                return False
            g.ops[stream].append(op)
            return True
        if kind == "flags":
            return all(self.flag_ok(f) for f in req[1])
        if kind == "set":
            self.flags.add(req[1])
            return True
        if kind == "result":
            self.results[req[1]] = True if req[2] is None else req[2]
            return True
        if kind == "barrier":
            _, key, n = req
            self.barriers[key].add(w)
            return len(self.barriers[key]) >= n
        raise AssertionError(req)

    def run_cpus(self):
        progressed = False
        for w, gen in self.workers.items():
            if gen is None:
                continue
            for _ in range(self.a.cpu_rate):
                req = self.pending[w]
                if req is None:
                    try:
                        req = next(gen)
                    except StopIteration:
                        self.workers[w] = None
                        self.blocked.pop(w, None)
                        break
                    self.pending[w] = req
                if not self.try_request(w, req):
                    self.blocked[w] = req
                    break
                self.pending[w] = None
                self.blocked.pop(w, None)
                progressed = True
        return progressed

    # ---------------------------------------------------------------- GPU side

    def run_gpu(self, g):
        progressed = False
        for stream in STREAMS:
            op = g.head(stream)
            if op is not None and op.kind == "n":
                for ch, e in list(op.chan_end.items()):
                    if e is not None and e <= self.tick:
                        del op.chan_end[ch]
                        op.finished += 1
                        g.free += op.sms
                        progressed = True
                if op.finished == op.ctas:
                    g.done[stream] += 1
                    progressed = True
                continue
            if op is None or not op.ends:
                continue
            keep = [e for e in op.ends if e is None or e > self.tick]
            freed = len(op.ends) - len(keep)
            if freed:
                op.ends = keep
                op.finished += freed
                g.free += freed
                progressed = True
            if op.finished == op.ctas:
                g.done[stream] += 1
                progressed = True
        heads = [(s, g.head(s)) for s in STREAMS]
        waiting_coop = any(
            op is not None and op.kind == "c" and not op.dispatched for _, op in heads
        )
        self.rng.shuffle(heads)
        for stream, op in heads:
            if op is None:
                continue
            if op.kind == "w":
                if g.done[op.wait_stream] >= op.wait_count:
                    g.done[stream] += 1
                    progressed = True
                continue
            if op.kind == "c":
                if not op.dispatched and g.free >= op.ctas:
                    op.dispatched = op.ctas
                    g.free -= op.ctas
                    op.ends = [self.tick + op.dur] * op.ctas
                    progressed = True
                continue
            if op.kind == "n" and not op.sms:
                # A stream memory op launches no kernel, so nothing delays it.
                if not op.dispatched:
                    op.dispatched = 1
                    op.chan_end[0] = None
                    self.resident[(op.comm, op.seq, 0)].add(g.key)
                    progressed = True
                continue
            if waiting_coop and self.a.policy == "reserve":
                continue
            n = min(g.free, op.ctas - op.dispatched)
            if n <= 0:
                continue
            g.free -= n
            op.dispatched += n
            progressed = True
            if op.kind == "k":
                # CTAs finish at different times: a kernel's tail frees SMs early.
                op.ends += [self.tick + self.rng.randint(1, op.dur) for _ in range(n)]
            else:
                # Each channel pairs with the same channel on every peer.
                for ch in range(op.dispatched - n, op.dispatched):
                    op.chan_end[ch] = None
                    self.resident[(op.comm, op.seq, ch)].add(g.key)
        return progressed

    def match_comms(self):
        progressed = False
        for (comm, seq, ch), keys in list(self.resident.items()):
            if len(keys) < len(self.members(comm)):
                continue
            for key in keys:
                g = self.gpus[key]
                for stream in STREAMS:
                    op = g.head(stream)
                    if (
                        op is not None
                        and op.kind == "n"
                        and op.comm == comm
                        and op.seq == seq
                    ):
                        op.chan_end[ch] = self.tick + 1
            del self.resident[(comm, seq, ch)]
            progressed = True
        return progressed

    def finished(self):
        return all(w is None for w in self.workers.values()) and all(
            g.outstanding() == 0 for g in self.gpus.values()
        )

    def run(self):
        idle = 0
        while not self.finished():
            self.tick += 1
            p = self.run_cpus()
            for g in self.gpus.values():
                p |= self.run_gpu(g)
            p |= self.match_comms()
            idle = 0 if p else idle + 1
            if idle > self.a.max_dur + 3:
                return False
            if self.tick > 200000:
                raise RuntimeError("no termination")
        return True

    # ---------------------------------------------------------------- report

    def describe(self):
        lines = []
        for key, g in sorted(self.gpus.items()):
            lines.append(f"  GPU dp{key[0]} pp{key[1]}  free SMs {g.free}/{g.nsm}")
            for stream in STREAMS:
                op = g.head(stream)
                if op is None:
                    continue
                if op.kind == "w":
                    other = g.head(op.wait_stream)
                    state = (
                        f"waits for {op.wait_stream} ({other.name if other else '-'})"
                    )
                elif op.kind == "c":
                    state = "cooperative, waiting for all SMs"
                elif op.kind == "n":
                    peers = [k for k in self.members(op.comm) if k != key]
                    held = "resident" if op.sms else "copy engine"
                    state = (
                        f"{held}, waiting for peer {peers}"
                        if op.dispatched
                        else "not dispatched"
                    )
                else:
                    state = f"{op.dispatched}/{op.ctas} CTAs dispatched"
                lines.append(f"    {stream:5s} {op.name:22s} {state}")
        for w, req in sorted(self.blocked.items()):
            what = req[0]
            if what == "enq":
                what = f"enqueue blocked (GPU queue full) at {req[3].name}"
            elif what == "barrier":
                what = f"CPU barrier {req[1]}"
            elif what == "flags":
                what = f"waits for {req[1]}"
            lines.append(f"  CPU dp{w[0]} pp{w[1]}: {what}")
        return "\n".join(lines)


@dataclass
class Step:
    real: bool
    need_sampled: bool = True
    drafts: bool = True


def make_plan(rng, dp, steps, idle_prob, spec):
    plan = []
    for _ in range(dp):
        row, idle_left = [], 0
        for t in range(steps):
            if idle_left == 0 and t > 1 and rng.random() < idle_prob:
                idle_left = rng.randint(1, 4)
            if idle_left:
                idle_left -= 1
                row.append(Step(False))
            else:
                row.append(Step(True, rng.random() < 0.9, spec))
        plan.append(row)
    return plan


def trial(args, seed):
    rng = random.Random(seed)
    if args.tp:
        # TP ranks run the same batch: identical steps, and DP=1 skips idle ones.
        plan = make_plan(rng, 1, args.steps, 0.0, args.spec) * args.dp
    else:
        idle_prob = args.idle_prob if args.dp > 1 else 0.0
        plan = make_plan(rng, args.dp, args.steps, idle_prob, args.spec)
    sim = Sim(args, plan, rng)
    return sim.run(), sim, plan


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dp", type=int, default=2)
    p.add_argument(
        "--tp",
        action="store_true",
        help="the --dp ranks are TP ranks of one DP rank: identical steps, "
        "no idle steps, no DP sync",
    )
    p.add_argument("--sms", type=int, default=4)
    p.add_argument("--layers", type=int, default=3)
    p.add_argument("--draft-layers", type=int, default=1)
    p.add_argument("--steps", type=int, default=40)
    p.add_argument("--max-dur", type=int, default=3)
    p.add_argument("--cpu-rate", type=int, default=4)
    p.add_argument("--queue-depth", type=int, default=24)
    p.add_argument("--idle-prob", type=float, default=0.15)
    p.add_argument("--seeds", type=int, default=300)
    p.add_argument(
        "--fix",
        choices=FIXES,
        default=None,
        help="none: the code today; idle-recv: an idle step posts the deferred "
        "receive after the dummy forward, as a real step does; idle-recv+wait: "
        "also wait for the receive when every row of its step was freed. "
        "Default: all three.",
    )
    p.add_argument(
        "--exclude-prob",
        type=float,
        default=0.1,
        help="chance that every row of a consumed slot was freed, so "
        "get_prev_sampled_outputs returns before its token_wait",
    )
    p.add_argument(
        "--eplb-every",
        type=int,
        default=5,
        help="async EPLB transfer at the end of every N-th step (0: off)",
    )
    p.add_argument(
        "--nccl-ctas",
        type=int,
        default=1,
        help="CTAs (channels) per NCCL op; an op completes once all are resident "
        "on every peer",
    )
    p.add_argument(
        "--coop-headroom",
        type=int,
        default=0,
        help="SMs the cooperative mHC leaves free (grid = sms - headroom)",
    )
    p.add_argument(
        "--pp-transport",
        choices=("nccl", "ce", "ce-act", "ce-event"),
        default="nccl",
        help="ce: PP activations and broadcasts run on copy engines and stream "
        "memory ops or events, which hold no SM; ce-act: activations only; "
        "ce-event: as ce, and the receiving host waits for the sender to queue "
        "each broadcast",
    )
    p.add_argument("--trace", type=int, default=None, metavar="SEED")
    args = p.parse_args()

    if args.trace is not None:
        for seed in range(args.trace, args.trace + 10000):
            args.coop, args.policy, args.spec = True, "free", True
            args.fix = args.fix or "none"
            ok, sim, plan = trial(args, seed)
            if not ok:
                print(f"seed {seed}: deadlock at tick {sim.tick}")
                for d, row in enumerate(plan):
                    print(
                        f"  dp{d} steps: "
                        + "".join("R" if s.real else "." for s in row)
                    )
                print(sim.describe())
                return
        print("no deadlock found")
        return

    fixes = (args.fix,) if args.fix else FIXES
    print(
        f"dp={args.dp} sms={args.sms} layers={args.layers}+{args.draft_layers} "
        f"steps={args.steps} seeds={args.seeds} exclude={args.exclude_prob} "
        f"eplb_every={args.eplb_every} pp_transport={args.pp_transport}"
    )
    print(
        f"{'mHC':6s} {'policy':8s} {'DSpark':7s} {'idle':5s} "
        + " ".join(f"{f:>15s}" for f in fixes)
    )
    idle_prob = args.idle_prob
    for coop in (False, True):
        for policy in ("free", "reserve") if coop else ("free",):
            for spec in (True, False):
                for idle in (0.0, idle_prob):
                    args.coop, args.policy, args.spec = coop, policy, spec
                    args.idle_prob = idle
                    cells = []
                    for fix in fixes:
                        args.fix = fix
                        bad = sum(not trial(args, s)[0] for s in range(args.seeds))
                        cells.append(f"{bad}/{args.seeds}")
                    print(
                        f"{'coop' if coop else 'normal':6s} {policy:8s} "
                        f"{'on' if spec else 'off':7s} {idle:<5.2f} "
                        + " ".join(f"{c:>15s}" for c in cells)
                    )
    args.idle_prob = idle_prob


if __name__ == "__main__":
    main()
