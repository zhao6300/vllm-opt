# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Cost-based prefill hold: run prefills in fewer, fuller, aligned steps.

A step that carries prefill is slower than a decode-only step for every
decoding request in it, and with DP attention + EP every rank waits for the
slowest one, so a prefill on any rank slows the decodes of all ranks. The hold
defers prefills while that slowdown would be wasted, and releases them on every
rank in the same step.

The decision combines what other systems do with fixed rules:

- Like TensorRT-LLM's ADP balance (`timeout_iters`, `batching_wait_iters`) and
  SGLang's PrefillDelayer, ranks wait for each other so that they prefill in
  the same steps, and a rank with little queued waits for more. Here the wait
  ends on price, not on a step count: Online Ski-Rental compares the rent of
  waiting (queued requests x time) against the amortizable waste of releasing
  now (vllm#66927): the per-mixed-step overhead a partly filled release pays,
  and the busiest rank's lead over the group's mean.
- Like vllm#64927, a single engine (DP=1, or a dense model's independent DP
  ranks) also holds new arrivals so nearby ones prefill together; with one
  rank the imbalance term is 0 and only the fill term remains.
- SGLang's coalesce bounds (a TTFT cap, a stall release) map onto the rent,
  which grows with every second each queued request waits whether or not more
  work arrives, and onto `max_wait`: no hold outlasts it.

The step costs come from the scheduler's one online cost fit
(`cost_fit.StepCostSolver.step_cost`), which this module feeds every step with
the DP group's merged steps carried on the same all-reduce as the hold's rows,
so the FILL_TARGET / TPOT chunk sizing and the hold read the same coefficients.

Pipeline parallelism: the fitted periods are output-to-output intervals, which
in a full pipeline are the per-microbatch stage time, so the same pricing holds
with every decoding request on the rank counted as stalled (a request's token
interval spans one period of each microbatch). The prefill a release would run
is sized by the decodes eligible in the next microbatch and by the PP
microbatch cap, and a microbatch with no eligible decode on any rank (e.g. a
packed-mode free step) always releases.
"""

import heapq
import itertools
import math
import statistics
import time
from collections import deque
from collections.abc import Iterator, Mapping, Sequence
from typing import TYPE_CHECKING, NamedTuple

from vllm.logger import init_logger
from vllm.v1.core.sched.cost_fit import StepCost, StepSample
from vllm.v1.core.sched.request_queue import SchedulingPolicy
from vllm.v1.request import RequestStatus

if TYPE_CHECKING:
    from vllm.v1.core.sched.cost_fit import StepCostFitter
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.request import Request

logger = init_logger(__name__)

# Upper bound on waiting requests inspected per step; those behind are not seen.
_MAX_QUEUE_SCAN = 256
# Periodic summary log interval on DP rank 0, in seconds.
_LOG_INTERVAL_S = 30.0
# Weight of a new release in the typical released prefill of the idle rule.
_RELEASE_EWMA_ALPHA = 0.1


class _RankRow(NamedTuple):
    """Per-rank state all-gathered each step in `sync_dp_state`."""

    # 1 if a step of this rank finished since its previous row, else 0.
    done: float
    # Seconds since this rank's previous row.
    period: float
    # Prefill tokens that finished step ran, full prefix hits excluded.
    done_tokens: float
    # 1 if the rank has prefill to run (an in-flight prefill, or one of its
    # first `_MAX_QUEUE_SCAN` waiting requests can start), else 0. Full prefix
    # hits alone don't count.
    work: float
    # Prefill tokens the rank would run next step if released; 0 with `work`
    # set means it has prefill but no room to run it.
    x: float
    # Running requests that are decoding, in any microbatch.
    decodes: float
    # Requests with prefill left that could run now: in-flight prefills and
    # waiting requests within the free slots, whether or not `x` fits them.
    queued: float
    # Decoding requests eligible in the next step (its PP microbatch); equal
    # to `decodes` without PP.
    step_decodes: float = 0.0
    # This rank's own time-budget prefill cap, or -1 without one; the group
    # agrees on the smallest.
    cap: float = -1.0
    # The oldest step of this rank not yet in the cost fit: its DP step id
    # (-1 for none), output-to-output period, tokens, attention work and
    # prefill tokens.
    s_key: float = -1.0
    s_period_ms: float = 0.0
    s_tokens: float = 0.0
    s_attn: float = 0.0
    s_prefill: float = 0.0


ROW_SIZE = len(_RankRow._fields)


class PrefillHoldPolicy:
    """Decides from every rank's `_RankRow` whether all ranks hold their
    prefills on the next step.

    Its state advances only from the rows and the cost fit, both identical on
    every rank, so every rank reaches the same decision.

    Args:
        max_wait: Longest hold `T` in seconds.
        ttft_weight: Weight of waiting requests' TTFT against running decodes'
            stall time.
        token_budget: Max scheduled tokens per step per rank.
        input_budget: Max model-input tokens per step per rank.
        decode_tokens_per_req: Scheduled tokens a running decode request uses.
        draft_slots_per_req: Extra input-budget slots a request reserves for
            drafting.
        log_stats: Whether to log a periodic summary.

    """

    def __init__(
        self,
        max_wait: float,
        ttft_weight: float,
        token_budget: int,
        input_budget: int,
        decode_tokens_per_req: int = 1,
        draft_slots_per_req: int = 0,
        log_stats: bool = False,
    ) -> None:
        self.max_wait = max_wait
        self.ttft_weight = ttft_weight
        self.token_budget = token_budget
        self.input_budget = input_budget
        self.decode_tokens_per_req = decode_tokens_per_req
        self.draft_slots_per_req = draft_slots_per_req
        self.log_stats = log_stats
        self.hold = False

        self._num_ranks: int | None = None
        self._clock = 0.0
        # How long the current hold has lasted, or None when not holding. A
        # period that ran prefill on any rank is not part of it.
        self._held: float | None = None
        self._rent = 0.0
        self._prev_queued = 0.0
        # Typical busiest-rank prefill of a release, for the idle rule.
        self._typical_m: float | None = None
        self._reasons: dict[str, int] = {}
        self._logged_at = 0.0
        self.last_cost: StepCost | None = None

    def _clear_hold(self) -> None:
        self.hold = False
        self._held = None
        self._rent = 0.0
        self._prev_queued = 0.0

    def reset(self) -> None:
        """Called when all ranks go idle."""
        self._clear_hold()

    def prefill_budget(self, decodes: float) -> int:
        """Token budget left for prefill after `decodes` running decode requests."""
        d = int(decodes)
        tok_left = self.token_budget - d * self.decode_tokens_per_req
        inp_left = (
            self.input_budget
            - d * (self.decode_tokens_per_req + self.draft_slots_per_req)
            - self.draft_slots_per_req
        )
        return max(0, min(tok_left, inp_left))

    def resized(self, num_ranks: int) -> bool:
        """Whether `num_ranks` differs from the last update's (Elastic EP)."""
        return self._num_ranks is not None and num_ranks != self._num_ranks

    def update(
        self, rows: Sequence[Sequence[float]], cost: StepCost | None = None
    ) -> str:
        """Advance global state with all ranks' rows and set `hold`.

        Returns:
            Reason string (`wait` or `idle` hold; all other reasons release).

        """
        if not rows or any(
            len(r) != ROW_SIZE or any(not math.isfinite(v) for v in r) for r in rows
        ):
            self._clear_hold()
            self._count("invalid")
            return "invalid"

        num_ranks = len(rows)
        if self.resized(num_ranks):
            self._clear_hold()
            self._typical_m = None
        self._num_ranks = num_ranks
        self.last_cost = cost

        parsed = [_RankRow(*r) for r in rows]
        period = sum(r.period for r in parsed) / num_ranks
        self._clock += period

        released_tokens = [r.done_tokens for r in parsed]
        if max(released_tokens) > 0.0:
            m = max(released_tokens)
            self._typical_m = (
                m
                if self._typical_m is None
                else self._typical_m + _RELEASE_EWMA_ALPHA * (m - self._typical_m)
            )

        # With async scheduling a released step runs after the next hold has
        # started; a period that ran prefill on any rank is not time held.
        if self._held is not None and not any(t > 0.0 for t in released_tokens):
            self._held += period
            self._rent += self.ttft_weight * self._prev_queued * period

        reason = self._decide(parsed, cost)
        self.hold = reason in ("wait", "idle")
        if reason == "wait":
            if self._held is None:
                self._held = 0.0
            self._prev_queued = sum(r.queued for r in parsed)
        else:
            self._held = None
            self._rent = 0.0
            self._prev_queued = 0.0
        self._count(reason)
        if self.log_stats:
            self._log()
        return reason

    def _count(self, reason: str) -> None:
        self._reasons[reason] = self._reasons.get(reason, 0) + 1

    def _decide(self, rows: list[_RankRow], cost: StepCost | None) -> str:
        decodes = sum(r.decodes for r in rows)
        if decodes == 0.0:
            return "no_decode"
        # A microbatch no rank decodes in delays no token of its own: under PP
        # (e.g. a packed-mode free step) it is where prefill should run.
        if sum(r.step_decodes for r in rows) == 0.0:
            return "free_step"
        if cost is None or not cost.mixed_ready:
            return "cold"
        # Mirror scheduler.py's per-rank no-decode exemption: if any rank will
        # run a prefill anyway, release all ranks to piggyback on the step.
        if any(r.step_decodes == 0.0 and r.x > 0.0 for r in rows):
            return "no_local_decode"

        avail = [r for r in rows if not (r.work > 0.0 and r.x == 0.0)]
        n_avail = len(avail)
        if n_avail == 0:
            return "blocked"

        dec_tokens = [r.step_decodes * self.decode_tokens_per_req for r in rows]
        m_dec, s_dec = max(dec_tokens), sum(dec_tokens)
        t_dec = cost.decode_ms(m_dec) / 1e3
        # Paid once per mixed step whatever it carries: what a fuller, aligned
        # release amortizes.
        f = cost.mixed_overhead_ms(m_dec, s_dec)
        # Paid per token of the busiest rank; its lead over the mean is waste.
        a = cost.ms_per_token
        if t_dec <= 0.0:
            return "cold"

        if not any(r.work for r in rows):
            m_typ = self._typical_m or 0.0
            amort_ms = (f + a * m_typ) * (1.0 - 1.0 / n_avail) if n_avail > 1 else f
            if 0.5 * decodes * (amort_ms / 1e3) > self.ttft_weight * t_dec:
                return "idle"
            return "nothing"

        s_x = sum(r.x for r in rows)
        if s_x == 0.0:
            return "blocked"

        m_x = max(r.x for r in rows)
        h = self.max_wait - (self._held or 0.0)
        if h <= 0.0:
            return "deadline"

        queued = sum(r.queued for r in rows)
        avail_budget = sum(self.prefill_budget(r.step_decodes) for r in avail)
        f_waste = f * max(0.0, 1.0 - s_x / avail_budget) if avail_budget > 0 else 0.0
        a_waste = a * max(0.0, m_x - s_x / n_avail)
        # Factor 0.5 aligns default ttft_weight=1.0 with the E2E optimum.
        buy_cost = 0.5 * decodes * (f_waste + a_waste) / 1e3
        wait = min(t_dec, h)
        if self._rent + self.ttft_weight * queued * wait < buy_cost:
            return "wait"
        return "cost"

    def _log(self) -> None:
        if self._clock - self._logged_at < _LOG_INTERVAL_S:
            return
        self._logged_at = self._clock
        c = self.last_cost
        logger.info(
            "Prefill hold: %s | decode %.1f ms + %.3g ms/tok, mixed %.1f ms + "
            "%.3g ms/tok(max) + %.3g ms/tok(sum) + %.3g ms/attn",
            " ".join(f"{k}={v}" for k, v in sorted(self._reasons.items())),
            c.decode_fixed_ms if c else 0.0,
            c.decode_ms_per_token if c else 0.0,
            c.fixed_ms if c else 0.0,
            c.ms_per_token if c else 0.0,
            c.ms_per_token_sum if c else 0.0,
            c.ms_per_token_context if c else 0.0,
        )
        self._reasons = {}


class PrefillHold:
    """Holds a scheduler's prefills as `PrefillHoldPolicy` decides.

    With a lockstep DP group (`synced`), the DP engine core all-gathers every
    rank's `local_row` each step and hands the rows back to `on_dp_sync`.
    Otherwise the scheduler calls `step_local` before each step and the policy
    runs on this rank's row alone.

    Args:
        scheduler: The scheduler whose queues and configuration the hold reads.
        fitter: The scheduler's cost fit; the hold feeds it the merged steps.
        synced: Whether the DP engine core drives the hold.

    """

    def __init__(
        self, scheduler: "Scheduler", fitter: "StepCostFitter", synced: bool
    ) -> None:
        config = scheduler.scheduler_config
        spec = scheduler.vllm_config.speculative_config
        self._scheduler = scheduler
        self.fitter = fitter
        self.synced = synced
        fitter.use_external_exchange()
        self.policy = PrefillHoldPolicy(
            max_wait=config.prefill_hold_max_wait,
            ttft_weight=config.prefill_hold_ttft_weight,
            token_budget=scheduler.max_num_scheduled_tokens,
            input_budget=config.max_num_batched_tokens,
            decode_tokens_per_req=1 + scheduler.num_spec_tokens,
            draft_slots_per_req=(
                spec.max_num_new_slots_for_drafting if spec is not None else 0
            ),
            log_stats=scheduler.parallel_config.data_parallel_rank == 0,
        )
        self.hold = False

        self._last_sync: float | None = None
        # `(output, prefill_tokens)` of scheduled steps awaiting their output,
        # and the prefill tokens of the last finished step not yet reported.
        self._pending: deque[tuple[SchedulerOutput, int]] = deque()
        self._done_tokens: int | None = None
        # Per-rank parts of merged steps whose ranks have not all reported:
        # DP step id -> rank -> (period, tokens, attention work, prefill).
        self._partial: dict[int, dict[int, tuple[float, float, float, float]]] = {}
        # A step whose part a rank still has not sent this many syncs after a
        # later step's is merged without it (that rank ran a dummy batch).
        pp_size = scheduler.parallel_config.pipeline_parallel_size
        self._merge_lag = 2 * pp_size + 2

    def on_scheduled(
        self, output: "SchedulerOutput", requests: Mapping[str, "Request"]
    ) -> None:
        """Records a scheduled step's prefill tokens.

        Must run before the scheduler advances `num_computed_tokens`, so that
        `is_prefill_chunk` reflects the pre-step state.
        """
        if output.total_num_scheduled_tokens == 0:
            return
        num_scheduled = output.num_scheduled_tokens
        tokens = 0
        for new in output.scheduled_new_reqs:
            request = requests[new.req_id]
            # A full prefix hit has 1 token left and is never held; spec
            # decode may pad the step it runs in.
            if request.num_tokens - request.num_computed_tokens > 1:
                tokens += num_scheduled[new.req_id]
        for req_id in output.scheduled_cached_reqs.req_ids:
            if requests[req_id].is_prefill_chunk:
                tokens += num_scheduled[req_id]
        self._pending.append((output, tokens))

    def on_step_finished(self, output: "SchedulerOutput") -> None:
        """Marks a step recorded by `on_scheduled` as finished, to time it."""
        for i, (pending, tokens) in enumerate(self._pending):
            if pending is output:
                for _ in range(i + 1):
                    self._pending.popleft()
                self._done_tokens = tokens
                return

    def local_row(self) -> _RankRow:
        """This rank's row for the next all-gather."""
        sched = self._scheduler
        now = time.monotonic()
        period = 0.0 if self._last_sync is None else now - self._last_sync
        self._last_sync = now

        done = 0.0
        done_tokens = 0.0
        if self._done_tokens is not None:
            done = 1.0
            done_tokens = float(self._done_tokens)
            self._done_tokens = None

        sample = self.fitter.take_unsent()
        sample_fields = (
            (
                float(sample.key),
                sample.period_ms,
                float(sample.tokens),
                sample.attn_work,
                float(sample.prefill_tokens),
            )
            if sample is not None
            else (-1.0, 0.0, 0.0, 0.0, 0.0)
        )
        local_cap = sched.time_budget_prefill_cap() if self.synced else None
        cap = -1.0 if local_cap is None else float(local_cap)

        # HiSparse also tracks async KV loads parked in kv_holding_waiting.
        chunks = [
            r for r in sched._inflight_prefills if r.status == RequestStatus.RUNNING
        ]
        num_running, num_waiting = sched.get_request_counts()
        decodes = float(max(0, len(sched.running) - len(chunks)))
        next_step = sched.current_step + 1
        step_decodes = float(
            sum(
                1
                for r in sched.running
                if sched._request_is_runnable_decode(r, scheduling_step=next_step)
                and not sched._needs_no_more_steps(r)
            )
        )

        def row(work: float, x: float, queued: float) -> _RankRow:
            return _RankRow(
                done,
                period,
                done_tokens,
                work,
                x,
                decodes,
                queued,
                step_decodes,
                cap,
                *sample_fields,
            )

        if not chunks and next(self._startable_waiting(), None) is None:
            return row(0.0, 0.0, 0.0)

        budget = self._step_prefill_budget(step_decodes)
        if budget <= 0:
            return row(1.0, 0.0, 0.0)

        # Per-request prefill token cap for the next step (0 = uncapped).
        long_cap = sched._effective_long_prefill_threshold(num_running + num_waiting)
        x = queued = 0
        work = 0.0
        for remaining in self._prefill_queue(chunks):
            work = 1.0
            if remaining is None:
                break
            if x < budget:
                step_cap = min(remaining, long_cap) if long_cap > 0 else remaining
                x += min(step_cap, budget - x)
            queued += 1
        return row(work, float(x), float(queued))

    def _step_prefill_budget(self, step_decodes: float) -> int:
        """Prefill tokens the next step could carry: the token budget left by
        its decodes, within the PP microbatch cap and the time-budget cap."""
        sched = self._scheduler
        budget = self.policy.prefill_budget(step_decodes)
        decode_tokens = int(step_decodes) * self.policy.decode_tokens_per_req
        if sched.pp_microbatch_cap is not None:
            capped = sched.pp_microbatch_cap.apply(sched.max_num_scheduled_tokens)
            budget = min(budget, max(0, capped - decode_tokens))
        time_cap = sched._prefill_token_cap()
        if time_cap is not None:
            budget = min(budget, time_cap)
        return budget

    def _prefill_queue(self, chunks: list["Request"]) -> Iterator[int | None]:
        """Yield queued requests' tokens left to prefill in admission order,
        then `None` if slots or KV blocks run out."""
        for req in sorted(chunks, key=lambda r: r.arrival_time):
            remaining = req.num_tokens - req.num_computed_tokens
            if remaining > 0:
                yield remaining
        sched = self._scheduler
        num_prefill_tokens = sched.prefill_estimator.num_prefill_tokens
        # Free KV blocks if the last release stopped for lack of them.
        free = (
            sched.kv_cache_manager.get_num_free_blocks()
            - sched._inflight_prefill_reserved_blocks()
            if sched.prefill_kv_stopped
            else None
        )
        # Sessions waiting for their next streaming input keep their slots.
        slots = sched.max_num_active_reqs - sched.num_waiting_for_streaming_input
        slots -= len(sched.running)
        for req in self._startable_waiting():
            if slots <= 0:
                break
            slots -= 1
            remaining = num_prefill_tokens(req)
            if free is not None:
                free -= self._num_blocks_to_admit(req, req.num_tokens - remaining)
                if free < 0:
                    break
            # Full prefix hits leave 1 token, which the scheduler never defers.
            if remaining > 1:
                yield remaining
        else:
            return
        yield None

    def _startable_waiting(self) -> Iterator["Request"]:
        """Those of the first `_MAX_QUEUE_SCAN` waiting requests that can start
        now, in the order `schedule` admits them: `kv_holding_waiting` first,
        then `waiting` and `async_kv_waiting` merged as `_next_waiting_queue`
        picks."""
        sched = self._scheduler
        merged = heapq.merge(
            sched.waiting,
            sched.async_kv_waiting,
            key=None
            if sched.policy == SchedulingPolicy.PRIORITY
            else lambda r: r.arrival_time,
        )
        head = itertools.islice(
            itertools.chain(sched.kv_holding_waiting, merged), _MAX_QUEUE_SCAN
        )
        return filter(sched._can_start_waiting, head)

    def _num_blocks_to_admit(self, request: "Request", cached_tokens: int) -> int:
        """Roughly the KV blocks a waiting request needs to be admitted: those
        of its full sequence it lacks, less its prefix hit's share."""
        blocks = self._scheduler._request_remaining_blocks(request)
        if request.num_computed_tokens or not cached_tokens:
            return blocks
        return blocks - blocks * cached_tokens // max(request.num_tokens, 1)

    def _merge_steps(self, rows: Sequence[Sequence[float]]) -> list[StepSample]:
        """Merge the ranks' parts of their DP steps into the samples the cost
        fit takes: the busiest rank's tokens, attention work and prefill, the
        group's total tokens, and the ranks' median period. Identical on every
        rank, since every rank merges the same rows."""
        newest = -1
        for rank, r in enumerate(rows):
            key = int(r[_S_KEY])
            if key < 0:
                continue
            newest = max(newest, key)
            self._partial.setdefault(key, {})[rank] = (
                r[_S_KEY + 1],
                r[_S_KEY + 2],
                r[_S_KEY + 3],
                r[_S_KEY + 4],
            )
        num_ranks = len(rows)
        ready = sorted(
            key
            for key, parts in self._partial.items()
            if len(parts) == num_ranks or key < newest - self._merge_lag
        )
        merged = []
        for key in ready:
            parts = list(self._partial.pop(key).values())
            merged.append(
                StepSample(
                    key,
                    statistics.median(p[0] for p in parts),
                    int(max(p[1] for p in parts)),
                    max(p[2] for p in parts),
                    int(max(p[3] for p in parts)),
                    int(sum(p[1] for p in parts)),
                )
            )
        return merged

    def _apply(self, rows: Sequence[Sequence[float]]) -> None:
        if self.policy.resized(len(rows)):
            self.fitter.reset()
            self._partial.clear()
        valid = all(
            len(r) == ROW_SIZE and all(math.isfinite(v) for v in r) for r in rows
        )
        if valid:
            self.fitter.ingest(self._merge_steps(rows))
        self.policy.update(rows, self.fitter.solver.step_cost())
        self.hold = self.policy.hold
        if valid and self.synced:
            caps = [r[_CAP] for r in rows if r[_CAP] >= 0]
            # The group's smallest time-budget cap, every step instead of every
            # DP sync interval (`DPEngineCoreProc._align_prefill_cap_over_dp`).
            if caps and self._scheduler.prefill_target is None:
                self._scheduler.set_prefill_cap_override(int(min(caps)))

    def on_dp_sync(self, rows: Sequence[Sequence[float]], idle: bool) -> None:
        """Apply all ranks' rows from a DP state sync, resetting if all idle."""
        self._apply(rows)
        if idle:
            self.policy.reset()
            self._pending.clear()
            self._done_tokens = None
            self.fitter.reset_clock()
            self.hold = self.policy.hold

    def step_local(self) -> None:
        """Decide the next step from this rank alone (no lockstep DP group)."""
        self._apply([self.local_row()])
        if not self._scheduler.has_requests():
            self.policy.reset()
            self.fitter.reset_clock()
            self.hold = False


_S_KEY = _RankRow._fields.index("s_key")
_CAP = _RankRow._fields.index("cap")
