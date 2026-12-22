# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Trace-free simulator of the cost-based prefill hold on lockstep DP (+PP).

Every step all DP ranks run one microbatch together, so the step lasts as long
as the cost model says for the busiest rank and the group total. A decoding
request decodes once every `pp` steps (its microbatch). Prefill is chunked to
the token budget left by the step's decodes; a request has one chunk in flight
at a time, which under PP takes `pp` steps to come back.

The hold arm drives the real `PrefillHoldPolicy` with rows built from the
simulated ranks and prices them with the real `StepCostSolver`, fed the merged
steps the same way `PrefillHold` feeds it. The cost model is synthetic: the
numbers say how the policy reacts to that model, not what a GPU will measure.

    python benchmarks/sched/simulate_prefill_hold.py --dp 8 --pp 1 --rate 12
"""

import argparse
import dataclasses
import random
import statistics

from vllm.v1.core.sched.cost_fit import StepCostFitter, StepCostSolver, StepSample
from vllm.v1.core.sched.dp_prefill_hold import PrefillHoldPolicy, _RankRow


@dataclasses.dataclass
class Cost:
    """Per-microbatch period in ms. With PP each stage runs 1/pp of the layers,
    so the compute terms scale by 1/pp; the mixed-step overhead (e.g. leaving
    full CUDA graphs) is paid by every stage, so it scales the same way."""

    d0: float = 18.0
    d1: float = 0.02
    f: float = 30.0
    a: float = 0.035
    b: float = 0.004
    noise: float = 0.02

    def period_ms(self, m: int, s: int, mixed: bool, pp: int, rng) -> float:
        ms = self.f + self.a * m + self.b * s if mixed else self.d0 + self.d1 * m
        return ms / pp * (1.0 + self.noise * rng.standard_normal())


@dataclasses.dataclass
class Req:
    arrival: float
    prompt: int
    output: int
    computed: int = 0
    generated: int = 0
    bucket: int = -1
    inflight_until: int = -1
    first_token: float | None = None
    done_at: float | None = None


class _Rng:
    def __init__(self, seed: int):
        self.r = random.Random(seed)

    def standard_normal(self) -> float:
        return self.r.gauss(0.0, 1.0)


def simulate(args, hold_on: bool) -> dict:
    rng = _Rng(args.seed)
    arrivals = random.Random(args.seed + 1)
    cost = Cost()
    budget = args.budget
    ranks: list[dict] = [
        {"waiting": [], "prefilling": [], "decoding": []} for _ in range(args.dp)
    ]
    all_reqs: list[Req] = []
    policy = PrefillHoldPolicy(
        args.max_wait, args.weight, token_budget=budget, input_budget=budget
    )
    fitter = StepCostFitter(
        StepCostSolver((0.0, 0.0, 0.0)), 64, 60_000.0, lambda *_: None
    )
    fitter.use_external_exchange()
    hold = False
    clock = 0.0
    next_arrival = arrivals.expovariate(args.rate)
    step = 0
    last_prefill = [0] * args.dp
    while clock < args.duration:
        while next_arrival <= clock:
            req = Req(
                next_arrival,
                arrivals.choice(args.prompts),
                arrivals.randint(args.min_out, args.max_out),
            )
            # Route to the rank with the least queued prompt tokens.
            target = min(
                range(args.dp),
                key=lambda r: (
                    sum(q.prompt - q.computed for q in ranks[r]["waiting"])
                    + 4 * len(ranks[r]["decoding"])
                ),
            )
            ranks[target]["waiting"].append(req)
            all_reqs.append(req)
            next_arrival += arrivals.expovariate(args.rate)

        bucket = step % args.pp
        tokens, prefill = [], []
        for r, rank in enumerate(ranks):
            dec = [q for q in rank["decoding"] if q.bucket == bucket]
            local_hold = hold and bool(dec)
            n_tok = len(dec)
            pre = 0
            if not local_hold:
                room = budget - n_tok
                queue = [q for q in rank["prefilling"] if q.inflight_until <= step]
                for q in queue + rank["waiting"]:
                    if room <= 0:
                        break
                    if q.inflight_until > step:
                        continue
                    chunk = min(q.prompt - q.computed, room)
                    q.computed += chunk
                    q.inflight_until = step + args.pp
                    room -= chunk
                    pre += chunk
                    if q in rank["waiting"]:
                        rank["waiting"].remove(q)
                        rank["prefilling"].append(q)
            tokens.append(n_tok + pre)
            prefill.append(pre)
            last_prefill[r] = pre
        m, s = max(tokens), sum(tokens)
        mixed = max(prefill) > 0
        period = cost.period_ms(m, s, mixed, args.pp, rng) / 1e3
        clock += period
        # The step's outputs: decodes in this microbatch produce a token.
        for rank in ranks:
            for q in [q for q in rank["decoding"] if q.bucket == bucket]:
                q.generated += 1
                if q.generated >= q.output:
                    q.done_at = clock
                    rank["decoding"].remove(q)
            for q in list(rank["prefilling"]):
                if q.computed >= q.prompt and q.inflight_until <= step + 1:
                    rank["prefilling"].remove(q)
                    q.first_token = clock
                    q.generated = 1
                    q.bucket = (step + 1) % args.pp
                    rank["decoding"].append(q)

        if hold_on:
            fitter.ingest([StepSample(step, period * 1e3, m, 0.0, max(prefill), s)])
            next_bucket = (step + 1) % args.pp
            rows = []
            for r, rank in enumerate(ranks):
                decodes = len(rank["decoding"])
                step_dec = sum(1 for q in rank["decoding"] if q.bucket == next_bucket)
                ready = [
                    q for q in rank["prefilling"] if q.inflight_until <= step + 1
                ] + rank["waiting"]
                room = max(0, budget - step_dec)
                x = 0
                for q in ready:
                    x += min(q.prompt - q.computed, room - x)
                    if x >= room:
                        break
                rows.append(
                    _RankRow(
                        1.0,
                        period,
                        float(last_prefill[r]),
                        1.0 if ready else 0.0,
                        float(x),
                        float(decodes),
                        float(len(ready)),
                        float(step_dec),
                    )
                )
            policy.update(rows, fitter.solver.step_cost())
            hold = policy.hold
        step += 1

    done = [q for q in all_reqs if q.done_at is not None and q.arrival > args.warmup]
    ttft = [q.first_token - q.arrival for q in done]
    tpot = [(q.done_at - q.first_token) / max(q.output - 1, 1) for q in done]
    out_tokens = sum(q.generated for q in all_reqs)
    return {
        "reqs": len(done),
        "tok/s": out_tokens / clock,
        "ttft_p50": statistics.median(ttft) if ttft else float("nan"),
        "ttft_p90": statistics.quantiles(ttft, n=10)[-1]
        if len(ttft) > 10
        else float("nan"),
        "tpot_p50_ms": 1e3 * statistics.median(tpot) if tpot else float("nan"),
        "tpot_p90_ms": 1e3 * statistics.quantiles(tpot, n=10)[-1]
        if len(tpot) > 10
        else float("nan"),
        "reasons": dict(sorted(policy._reasons.items())) if hold_on else {},
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dp", type=int, default=8)
    p.add_argument("--pp", type=int, default=1)
    p.add_argument("--rate", type=float, default=10.0, help="requests/s")
    p.add_argument("--budget", type=int, default=8192)
    p.add_argument("--prompts", type=int, nargs="+", default=[1024, 2048, 4096, 8192])
    p.add_argument("--min-out", type=int, default=200)
    p.add_argument("--max-out", type=int, default=800)
    p.add_argument("--duration", type=float, default=300.0)
    p.add_argument("--warmup", type=float, default=30.0)
    p.add_argument("--weight", type=float, default=1.0)
    p.add_argument("--max-wait", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    for name, on in (("off", False), ("hold", True)):
        res = simulate(args, on)
        print(
            name,
            {k: round(v, 3) if isinstance(v, float) else v for k, v in res.items()},
        )


if __name__ == "__main__":
    main()
