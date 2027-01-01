# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The cost-based prefill hold and the step cost fit it shares."""

import math
import random

import numpy as np
import pytest

from tests.v1.core.utils import create_requests, create_scheduler
from tests.v1.kv_connector.unit.utils import MockKVConfig
from vllm.config import ModelConfig
from vllm.v1.core.sched import dp_prefill_hold as dph
from vllm.v1.core.sched.cost_fit import (
    StepCost,
    StepCostFitter,
    StepCostSolver,
    StepSample,
)
from vllm.v1.core.sched.dp_prefill_hold import PrefillHoldPolicy, _RankRow
from vllm.v1.outputs import KVConnectorOutput, ModelRunnerOutput
from vllm.v1.request import RequestStatus

pytestmark = pytest.mark.cpu_test

T = 15.0
T_DEC_MS = 25.0
RANKS = 8
DECODES = 16
# A mixed step: fixed, per busiest-rank token, per token over all ranks (ms).
MIXED = (T_DEC_MS + 15.0, 12e-3, 3e-3)


def _cost(
    fixed: float = MIXED[0],
    per_max: float = MIXED[1],
    per_sum: float = MIXED[2],
    decode_ms: float = T_DEC_MS,
) -> StepCost:
    return StepCost(
        decode_fixed_ms=decode_ms,
        decode_ms_per_token=0.0,
        fixed_ms=fixed,
        ms_per_token=per_max,
        ms_per_token_sum=per_sum,
        ms_per_token_context=0.0,
        mixed_ready=True,
    )


COST = _cost()


@pytest.fixture(autouse=True)
def _moe_model(monkeypatch):
    """The synced hold needs DP on a MoE model; the dense test model stands in."""
    monkeypatch.setattr(ModelConfig, "is_moe", property(lambda self: True))


def _row(
    *,
    done: float = 0.0,
    period: float = 0.0,
    done_tokens: float = 0.0,
    work: float = 0.0,
    x: float = 0.0,
    decodes: float = 0.0,
    queued: float = 0.0,
    step_decodes: float | None = None,
) -> _RankRow:
    return _RankRow(
        done,
        period,
        done_tokens,
        work,
        x,
        decodes,
        queued,
        decodes if step_decodes is None else step_decodes,
    )


def _policy(max_wait: float = T, weight: float = 1.0) -> PrefillHoldPolicy:
    return PrefillHoldPolicy(
        max_wait, ttft_weight=weight, token_budget=8192, input_budget=8192
    )


def _one_rank_queued(
    period: float = T_DEC_MS / 1e3,
    x: float = 2048,
    decodes: float = DECODES,
    ranks: int = RANKS,
) -> list[_RankRow]:
    """2K tokens queued on one rank, `decodes` decodes on every rank."""
    busy = _row(period=period, decodes=decodes, work=1, x=x, queued=1)
    return [busy] + [_row(period=period, decodes=decodes)] * (ranks - 1)


# --- The decision --------------------------------------------------------------


def test_ski_rental_holds_then_releases_and_ignores_non_amortizable_cost():
    """The hold waits while the rent of the queued requests is below the
    amortizable waste of releasing now, then releases on cost; a cost paid
    per token over all ranks (`b * S`) is not amortizable and never holds."""
    hold = _policy()
    assert hold.update(_one_rank_queued(), COST) == "wait"
    assert hold.hold
    reason = ""
    for _ in range(400):
        reason = hold.update(_one_rank_queued(), COST)
        if reason != "wait":
            break
    assert reason == "cost"
    assert not hold.hold

    # A high weight releases at once.
    hold.ttft_weight = 1e4
    assert hold.update(_one_rank_queued(), COST) == "cost"

    # No mixed-step overhead and no per busiest-rank cost: nothing to amortize.
    # (The decode-only step of the same tokens pays the same `b * S`.)
    b_only = _policy()
    s_dec = DECODES * RANKS
    cost = _cost(
        fixed=T_DEC_MS, per_max=0.0, per_sum=10e-3, decode_ms=T_DEC_MS + 10e-3 * s_dec
    )
    assert cost.mixed_overhead_ms(DECODES, s_dec) == pytest.approx(0.0)
    assert b_only.update(_one_rank_queued(), cost) == "cost"


def test_without_a_fit_the_hold_fails_open():
    hold = _policy()
    assert hold.update(_one_rank_queued(), None) == "cold"
    unready = StepCost(T_DEC_MS, 0.0, *MIXED, 0.0, mixed_ready=False)
    assert hold.update(_one_rank_queued(), unready) == "cold"
    assert not hold.hold


@pytest.mark.parametrize("bad_val", [math.nan, math.inf, -math.inf])
def test_non_finite_row_fails_open(bad_val: float):
    hold = _policy()
    assert hold.update(_one_rank_queued(), COST) == "wait"
    bad_rows = _one_rank_queued()
    bad_rows[0] = bad_rows[0]._replace(period=bad_val)
    assert hold.update(bad_rows, COST) == "invalid"
    assert not hold.hold


def test_max_wait_bounds_each_hold():
    hold = _policy(1.0, weight=1e-9)
    assert hold.update(_one_rank_queued(), COST) == "wait"
    assert hold.update(_one_rank_queued(period=0.5), COST) == "wait"
    assert hold.update(_one_rank_queued(period=0.46), COST) == "wait"
    assert hold.update(_one_rank_queued(period=0.04), COST) == "deadline"
    assert not hold.hold
    assert hold.update(_one_rank_queued(period=5.0), COST) == "wait"


def test_async_released_step_is_not_time_held():
    """A released prefill step finishing while the next hold is on is neither
    time held nor rent."""
    hold = _policy(1.0, weight=1e-9)
    assert hold.update(_one_rank_queued(), COST) == "wait"
    mixed = [
        r._replace(done=1.0, done_tokens=r.x) for r in _one_rank_queued(period=0.6)
    ]
    assert hold.update(mixed, COST) == "wait"
    assert hold.update(mixed, COST) == "wait"
    assert hold._rent == 0.0
    assert hold.update(_one_rank_queued(period=0.6), COST) == "wait"
    assert hold._rent > 0.0
    assert hold.update(_one_rank_queued(period=0.6), COST) == "deadline"


def test_idle_blocked_and_no_local_decode_boundaries():
    hold = _policy()
    period = T_DEC_MS / 1e3
    all_blocked = [_row(period=period, decodes=DECODES, work=1, x=0)] * RANKS
    assert hold.update(all_blocked, COST) == "blocked"

    idle = [_row(period=period, decodes=DECODES)] * RANKS
    assert hold.update(idle, COST) == "idle"
    assert hold.hold
    hold.ttft_weight = 1e4
    assert hold.update(idle, COST) == "nothing"
    assert not hold.hold

    hold.ttft_weight = 1.0
    rows = [_row(period=period, decodes=0, work=1, x=2048, queued=1)] + [
        _row(period=period, decodes=DECODES)
    ] * (RANKS - 1)
    assert hold.update(rows, COST) == "no_local_decode"
    assert not hold.hold


def test_pp_microbatch_without_decodes_releases():
    """Under PP a rank's decodes run in their own microbatches. A step no rank
    decodes in (a packed-mode free step) releases, and a rank whose next
    microbatch has no decode runs its prefill anyway, so all ranks join it."""
    hold = _policy()
    period = T_DEC_MS / 1e3
    free = [
        _row(period=period, decodes=DECODES, step_decodes=0, work=1, x=2048, queued=1)
    ] + [_row(period=period, decodes=DECODES, step_decodes=0)] * (RANKS - 1)
    assert hold.update(free, COST) == "free_step"
    assert not hold.hold

    one_free = [
        _row(period=period, decodes=DECODES, step_decodes=0, work=1, x=2048, queued=1)
    ] + [_row(period=period, decodes=DECODES, step_decodes=8)] * (RANKS - 1)
    assert hold.update(one_free, COST) == "no_local_decode"


def test_pp_stall_counts_every_microbatch_decode():
    """Under PP a mixed microbatch stalls every decoding request on the rank,
    not only those of its own microbatch, so with 4 microbatches of 4 decodes
    the hold weighs 16 stalled requests, not 4."""

    def hold_steps(decodes: float, step_decodes: float) -> int:
        hold = _policy()
        rows = [
            r._replace(step_decodes=step_decodes)
            for r in _one_rank_queued(decodes=decodes)
        ]
        steps = 0
        while hold.update(rows, COST) == "wait":
            steps += 1
        return steps

    assert hold_steps(DECODES, DECODES / 4) > 2 * hold_steps(DECODES / 4, DECODES / 4)


def test_a_hold_without_new_work_still_ends_on_its_rent():
    """A queue that stops growing keeps paying rent, so the hold ends on cost
    without a separate stall rule."""
    hold = _policy()
    reasons = []
    for _ in range(1000):
        reasons.append(hold.update(_one_rank_queued(), COST))
        if reasons[-1] != "wait":
            break
    assert reasons[-1] == "cost"
    assert hold._held is None


def test_a_single_engine_holds_until_the_step_is_full():
    """With one rank (DP=1 or a dense model's independent ranks) only the fill
    term is left: a light arrival waits for company, a full step releases."""
    hold = _policy()
    light = _one_rank_queued(x=512, ranks=1)
    assert hold.update(light, COST) == "wait"
    full = _one_rank_queued(x=8192 - DECODES, ranks=1)
    assert hold.update(full, COST) == "cost"


def test_a_balanced_full_release_is_never_held():
    hold = _policy()
    budget = 8192 - DECODES
    rows = [
        _row(period=T_DEC_MS / 1e3, decodes=DECODES, work=1, x=budget, queued=2)
    ] * RANKS
    assert hold.update(rows, COST) == "cost"


def test_resize_clears_the_hold():
    hold = _policy()
    assert hold.update(_one_rank_queued(), COST) == "wait"
    assert hold.resized(4)
    hold.update(_one_rank_queued(ranks=4), None)
    assert not hold.hold


# --- The shared cost fit ------------------------------------------------------


def _dp_steps(count: int, ranks: int, seed: int = 0, decode_every: int = 2):
    """Merged lockstep steps: decode-only steps at `d0 + d1 * M`, and mixed steps
    at `F + a * M + b * S + c * W` over random per-rank prefill."""
    rng = np.random.default_rng(seed)
    d0, d1 = 25.0, 2e-3
    f, a, b, c = 40.0, 12e-3, 3e-3, 1e-6
    steps = []
    for key in range(count):
        dec = rng.integers(8, 64, size=ranks)
        if key % decode_every == 0:
            m = int(dec.max())
            steps.append(StepSample(key, d0 + d1 * m, m, 0.0, 0, int(dec.sum())))
            continue
        working = rng.integers(1, ranks + 1)
        pre = np.where(
            np.arange(ranks) < working, rng.integers(256, 8192, size=ranks), 0
        )
        tok = dec + pre
        attn = float(rng.uniform(1e6, 1e8))
        period = f + a * tok.max() + b * tok.sum() + c * attn
        steps.append(
            StepSample(
                key, float(period), int(tok.max()), attn, int(pre.max()), int(tok.sum())
            )
        )
    return steps


def test_the_fit_separates_the_two_regimes_and_the_group_total():
    solver = StepCostSolver((0.0, 0.0, 0.0))
    for step in _dp_steps(400, RANKS):
        solver.add(step)
    cost = solver.step_cost(fresh=True)
    assert cost is not None and cost.mixed_ready
    assert cost.decode_fixed_ms == pytest.approx(25.0, rel=0.05)
    assert cost.decode_ms_per_token == pytest.approx(2e-3, rel=0.2)
    assert cost.ms_per_token == pytest.approx(12e-3, rel=0.1)
    assert cost.ms_per_token_sum == pytest.approx(3e-3, rel=0.1)
    assert cost.ms_per_token_context == pytest.approx(1e-6, rel=0.1)
    assert cost.fixed_ms == pytest.approx(40.0, abs=5.0)
    # The 3-term fit the chunk sizing installs is the same window's.
    assert len(solver.fit()) == 3


def test_with_one_rank_the_group_total_is_not_a_term():
    solver = StepCostSolver((0.0, 0.0, 0.0))
    for step in _dp_steps(300, 1):
        solver.add(step)
    cost = solver.step_cost(fresh=True)
    assert cost is not None
    assert cost.ms_per_token_sum == 0.0
    # The busiest rank's term then carries both.
    assert cost.ms_per_token == pytest.approx(15e-3, rel=0.1)


def test_the_decode_regime_starts_from_a_median():
    """The first decode-only periods include a capture or compile spike; until
    enough are in, the decode regime is their median."""
    solver = StepCostSolver((0.0, 0.0, 0.0))
    for key, period in enumerate((500.0, 25.0)):
        solver.add(StepSample(key, period, 16, 0.0, 0))
    assert solver.step_cost(fresh=True) is None
    solver.add(StepSample(2, 25.0, 16, 0.0, 0))
    cost = solver.step_cost(fresh=True)
    assert cost is not None and not cost.mixed_ready
    assert cost.decode_ms(16) == pytest.approx(25.0)


def _fitter(fits: list | None = None) -> StepCostFitter:
    fitter = StepCostFitter(
        StepCostSolver((0.0, 0.0, 0.0)),
        interval=16,
        max_period_ms=60_000.0,
        on_fit=lambda theta, samples: (fits if fits is not None else []).append(
            (theta, samples)
        ),
    )
    fitter.use_external_exchange()
    return fitter


def test_external_exchange_queues_local_steps_and_fits_per_interval():
    fits: list = []
    fitter = _fitter(fits)
    fitter.record(0.0, 7, 0, 0.0, 0)
    fitter.record(0.025, 8, 32, 0.0, 0)
    sample = fitter.take_unsent()
    assert sample is not None and sample.key == 8
    assert sample.period_ms == pytest.approx(25.0)
    assert fitter.take_unsent() is None
    # tick never starts an exchange of its own.
    fitter.tick(None, 16)
    assert fits == []
    fitter.ingest(_dp_steps(16, RANKS))
    assert len(fits) == 1 and len(fits[0][1]) == 16


def test_a_stall_is_dropped_and_a_shift_is_learned():
    fitter = _fitter()
    fitter.ingest(_dp_steps(200, RANKS))
    solver = fitter.solver
    before = len(solver)
    fitter.ingest([StepSample(10_000, 5_000.0, 32, 0.0, 0, 256)])
    assert len(solver) == before
    shift = [
        StepSample(10_001 + i, 200.0, 32, 0.0, 0, 256)
        for i in range(StepCostFitter.MAX_STALL_REJECTS)
    ]
    fitter.ingest(shift)
    assert len(solver) == before + 1


# --- The scheduler's hold -----------------------------------------------------


def _finish_step(scheduler, output, finished_recving: set[str] | None = None) -> None:
    """Complete a step, sampling a token for every request done prefilling."""
    req_ids = list(output.num_scheduled_tokens)
    scheduler.update_from_output(
        output,
        ModelRunnerOutput(
            req_ids=req_ids,
            sampled_token_ids=[
                [] if scheduler.requests[r].is_prefill_chunk else [0] for r in req_ids
            ],
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=[],
            kv_connector_output=KVConnectorOutput(finished_recving=finished_recving)
            if finished_recving
            else None,
        ),
    )


def _hold_scheduler(max_wait: float = T, data_parallel_size: int = 2, **kwargs):
    """A scheduler with the hold enabled, and its hold."""
    scheduler = create_scheduler(
        enable_prefill_hold=True,
        prefill_hold_max_wait=max_wait,
        data_parallel_size=data_parallel_size,
        **kwargs,
    )
    hold = scheduler.prefill_hold
    assert hold is not None
    return scheduler, hold


def _warm_fit(fitter: StepCostFitter, ranks: int = RANKS) -> None:
    for step in _dp_steps(200, ranks):
        fitter.solver.add(step)
    assert fitter.solver.step_cost(fresh=True).mixed_ready


@pytest.mark.parametrize(
    ("dp_size", "is_moe", "synced"),
    [(2, True, True), (1, True, False), (2, False, False)],
)
def test_only_a_lockstep_dp_group_syncs(monkeypatch, dp_size, is_moe, synced):
    """A MoE DP group decides together; a single engine and a dense model's
    independent DP ranks decide alone."""
    monkeypatch.setattr(ModelConfig, "is_moe", property(lambda self: is_moe))
    scheduler, hold = _hold_scheduler(data_parallel_size=dp_size)
    assert hold.synced is synced
    assert (scheduler.collect_dp_state() is not None) is synced


@pytest.mark.parametrize("pp_size", [2, 4])
def test_pipeline_parallelism_is_supported(pp_size):
    scheduler, hold = _hold_scheduler(
        pipeline_parallel_size=pp_size, async_scheduling=True
    )
    assert hold._merge_lag == 2 * pp_size + 2


def test_rejects_the_prefill_cadence():
    with pytest.raises(ValueError, match="prefill_schedule_interval"):
        from vllm.config import SchedulerConfig

        SchedulerConfig(
            max_model_len=1024,
            is_encoder_decoder=False,
            enable_prefill_hold=True,
            prefill_schedule_interval=4,
        )


def test_rejects_compute_share():
    from vllm.config import SchedulerConfig

    with pytest.raises(ValueError, match="prefill_compute_share"):
        SchedulerConfig(
            max_model_len=1024,
            is_encoder_decoder=False,
            enable_prefill_hold=True,
            prefill_compute_share=0.4,
        )


def test_a_single_engine_holds_on_its_own_row():
    """Without a lockstep DP group the scheduler runs the policy on its own
    row before each step: an arrival that would fill a fraction of the step
    waits while requests decode."""
    scheduler, hold = _hold_scheduler(data_parallel_size=1, max_num_seqs=32)
    _warm_fit(hold.fitter, ranks=1)
    decs = create_requests(
        num_requests=16, num_tokens=8, req_ids=[f"d{i}" for i in range(16)]
    )
    for req in decs:
        scheduler.add_request(req)
    _finish_step(scheduler, scheduler.schedule())

    (req,) = create_requests(num_requests=1, num_tokens=64, req_ids=["r"])
    scheduler.add_request(req)
    output = scheduler.schedule()
    assert hold.hold
    assert "r" not in output.num_scheduled_tokens
    assert all(f"d{i}" in output.num_scheduled_tokens for i in range(16))


def test_merged_steps_take_the_busiest_rank_and_the_group_total():
    _, hold = _hold_scheduler()
    rows = [
        _RankRow(0, 0.01, 0, 0, 0, 1, 0, 1, -1, 5, 30.0, 100, 1e6, 64),
        _RankRow(0, 0.01, 0, 0, 0, 1, 0, 1, -1, 5, 32.0, 300, 2e6, 0),
    ]
    (merged,) = hold._merge_steps(rows)
    assert (merged.key, merged.tokens, merged.total_tokens) == (5, 300, 400)
    assert merged.attn_work == 2e6 and merged.prefill_tokens == 64
    assert merged.period_ms == pytest.approx(31.0)


def test_a_step_a_rank_ran_as_a_dummy_is_merged_without_it():
    _, hold = _hold_scheduler()
    lag = hold._merge_lag
    part = _RankRow(0, 0.01, 0, 0, 0, 1, 0, 1, -1, 5, 30.0, 100, 0.0, 0)
    none = _RankRow(0, 0.01, 0, 0, 0, 1, 0, 1)
    assert hold._merge_steps([part, none]) == []
    later = part._replace(s_key=6 + lag)
    merged = hold._merge_steps([later, none])
    assert [s.key for s in merged] == [5]


def test_local_row_effective_budget_and_long_prefill_threshold():
    scheduler, hold = _hold_scheduler(
        10.0,
        max_num_batched_tokens=500,
        max_model_len=2048,
        long_prefill_token_threshold=200,
        enable_chunked_prefill=True,
    )
    (dec,) = create_requests(num_requests=1, num_tokens=16, req_ids=["d"])
    scheduler.add_request(dec)
    _finish_step(scheduler, scheduler.schedule())

    (req,) = create_requests(num_requests=1, num_tokens=1000, req_ids=["r"])
    scheduler.add_request(req)
    row = hold.local_row()
    assert row.decodes == 1 and row.step_decodes == 1
    assert row.x == 200
    assert row.queued == 1


def test_local_row_carries_the_finished_step_for_the_fit():
    scheduler, hold = _hold_scheduler()
    (dec,) = create_requests(num_requests=1, num_tokens=16, req_ids=["d"])
    scheduler.add_request(dec)
    scheduler.dp_step = 41
    _finish_step(scheduler, scheduler.schedule())
    scheduler.dp_step = 42
    _finish_step(scheduler, scheduler.schedule())
    row = hold.local_row()
    assert row.s_key == 42 and row.s_tokens == 1 and row.s_prefill == 0
    assert hold.local_row().s_key == -1


@pytest.mark.parametrize("num_spec_tokens", [None, 3])
def test_full_prefix_hit_excluded(num_spec_tokens: int | None):
    scheduler, hold = _hold_scheduler(
        num_blocks=40,
        block_size=16,
        max_model_len=512,
        enable_prefix_caching=True,
        num_speculative_tokens=num_spec_tokens,
    )
    first, dup = create_requests(
        num_requests=2, num_tokens=33, req_ids=["r0", "r1"], same_prompt=True
    )
    scheduler.add_request(first)
    _finish_step(scheduler, scheduler.schedule())

    scheduler.add_request(dup)
    row = hold.local_row()
    assert row.work == 0 and row.queued == 0 and row.x == 0

    hold.hold = True
    output = scheduler.schedule()
    assert output.num_scheduled_tokens["r1"] == 1 + (num_spec_tokens or 0)
    _finish_step(scheduler, output)
    row = hold.local_row()
    assert row.done == 1 and row.done_tokens == 0


def test_finished_step_reports_prefill_chunks_only():
    scheduler, hold = _hold_scheduler(
        max_num_seqs=16, max_num_batched_tokens=50, enable_chunked_prefill=True
    )

    def done() -> tuple[float, float]:
        row = hold.local_row()
        return row.done, row.done_tokens

    (dec,) = create_requests(num_requests=1, num_tokens=4, req_ids=["dec0"])
    scheduler.add_request(dec)
    output = scheduler.schedule()
    assert done() == (0, 0)
    _finish_step(scheduler, output)
    assert done() == (1, 4)
    assert done() == (0, 0)

    (chunk,) = create_requests(num_requests=1, num_tokens=80, req_ids=["chk0"])
    scheduler.add_request(chunk)
    first = scheduler.schedule()
    n = first.num_scheduled_tokens["chk0"]
    _finish_step(scheduler, first)
    assert done() == (1, n)
    second = scheduler.schedule()
    m = second.num_scheduled_tokens["chk0"]
    assert "dec0" in second.num_scheduled_tokens
    _finish_step(scheduler, second)
    assert done() == (1, m)


def test_queue_scan_stops_at_kv_without_double_probe(monkeypatch):
    scheduler, hold = _hold_scheduler(num_blocks=30, block_size=16, max_model_len=1024)
    (dec,) = create_requests(num_requests=1, num_tokens=200, req_ids=["d"])
    scheduler.add_request(dec)
    _finish_step(scheduler, scheduler.schedule())

    (big,) = create_requests(num_requests=1, num_tokens=300, req_ids=["b"])
    (small,) = create_requests(num_requests=1, num_tokens=16, req_ids=["s"])
    scheduler.add_request(big)
    scheduler.add_request(small)

    calls = 0
    orig_probe = scheduler.kv_cache_manager.get_num_cached_tokens

    def counted_probe(req):
        nonlocal calls
        calls += 1
        return orig_probe(req)

    monkeypatch.setattr(
        scheduler.kv_cache_manager, "get_num_cached_tokens", counted_probe
    )

    assert hold.local_row().queued == 2
    assert calls == 2

    output = scheduler.schedule()
    assert output.num_scheduled_tokens.keys() == {"d"}
    assert scheduler.prefill_kv_stopped
    row = hold.local_row()
    assert row.work == 1 and row.x == 0 and row.queued == 0
    assert calls == 2

    scheduler.finish_requests(dec.request_id, RequestStatus.FINISHED_ABORTED)
    row = hold.local_row()
    assert row.x == 316 and row.queued == 2


def test_queue_scan_stops_at_free_slots():
    scheduler, hold = _hold_scheduler(max_num_seqs=2)
    reqs = create_requests(num_requests=4, num_tokens=8)
    scheduler.add_request(reqs[0])
    _finish_step(scheduler, scheduler.schedule())
    for req in reqs[1:]:
        scheduler.add_request(req)
    row = hold.local_row()
    assert row.x == 8 and row.queued == 1

    _finish_step(scheduler, scheduler.schedule())
    row = hold.local_row()
    assert row.decodes == 2
    assert row.work == 1 and row.x == 0 and row.queued == 0


def test_queue_scan_inspects_a_bounded_head(monkeypatch):
    monkeypatch.setattr(dph, "_MAX_QUEUE_SCAN", 2)
    scheduler, hold = _hold_scheduler()
    dec, *blocked, ready = create_requests(num_requests=4, num_tokens=8)
    scheduler.add_request(dec)
    _finish_step(scheduler, scheduler.schedule())
    for req in blocked:
        req.status = RequestStatus.WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR
        scheduler.add_request(req)
    scheduler.add_request(ready)
    assert hold.local_row().work == 0

    scheduler.finish_requests(blocked[0].request_id, RequestStatus.FINISHED_ABORTED)
    row = hold.local_row()
    assert row.work == 1 and row.x == 8 and row.queued == 1


def test_finished_kv_load_is_queued_work():
    scheduler, hold = _hold_scheduler(
        use_kv_connector=MockKVConfig(matched_tokens=64, is_async=True)
    )
    dec, req = create_requests(num_requests=2, num_tokens=200, req_ids=["d", "r"])
    scheduler.add_request(dec)
    _finish_step(scheduler, scheduler.schedule(), finished_recving={"d"})
    _finish_step(scheduler, scheduler.schedule())

    scheduler.add_request(req)
    hold.hold = True
    output = scheduler.schedule()
    assert req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert hold.local_row().work == 0
    _finish_step(scheduler, output, finished_recving={"r"})
    for _ in range(2):
        row = hold.local_row()
        assert row.work == 1 and row.queued == 1
        assert row.x == 200 - 64
        output = scheduler.schedule()
        assert set(output.num_scheduled_tokens) == {"d"}
        _finish_step(scheduler, output)

    hold.hold = False
    assert scheduler.schedule().num_scheduled_tokens["r"] == 200 - 64


def test_paused_streaming_and_stale_output_not_work():
    scheduler, hold = _hold_scheduler()
    dec, session = create_requests(
        num_requests=2, num_tokens=8, stop_token_ids=[7], req_ids=["d", "s"]
    )
    session.resumable = True
    scheduler.add_request(dec)
    scheduler.add_request(session)
    scheduler.update_from_output(
        scheduler.schedule(),
        ModelRunnerOutput(req_ids=["d", "s"], sampled_token_ids=[[0], [7]]),
    )
    assert session.status == RequestStatus.WAITING_FOR_STREAMING_REQ
    row = hold.local_row()
    assert row.work == 0 and row.decodes == 1

    (stale,) = create_requests(num_requests=1, num_tokens=16, req_ids=["stale"])
    stale.num_stale_output_tokens = 1
    scheduler.add_request(stale)
    assert hold.local_row().work == 0


@pytest.mark.parametrize("policy", ["fcfs", "priority"])
def test_scans_waiting_queues_in_admission_order(policy):
    scheduler, hold = _hold_scheduler(
        use_kv_connector=MockKVConfig(), scheduling_policy=policy
    )
    scheduler.scheduler_config.max_num_inflight_kv_loads = 8
    scheduler.connector.may_load_async = lambda r: int(r.request_id) % 2 == 0
    reqs = create_requests(num_requests=6, num_tokens=8)
    for i, (req, priority) in enumerate(zip(reqs, (2, 0, 1, 0, 2, 1))):
        req.arrival_time, req.priority = float(i), priority
        scheduler.add_request(req)
    assert len(scheduler.async_kv_waiting) == len(scheduler.waiting) == 3

    scanned = [r.request_id for r in hold._startable_waiting()]
    admitted = [r.req_id for r in scheduler.schedule().scheduled_new_reqs]
    assert scanned == admitted


def test_sync_that_finds_every_rank_idle_releases():
    assert create_scheduler().collect_dp_state() is None
    scheduler, hold = _hold_scheduler()
    _warm_fit(hold.fitter)
    scheduler.update_dp_state(_one_rank_queued(), all_idle=False)
    assert hold.hold
    scheduler.update_dp_state(_one_rank_queued(), all_idle=True)
    assert not hold.hold


def test_rank_count_change_resets_the_fit():
    scheduler, hold = _hold_scheduler()
    _warm_fit(hold.fitter)
    scheduler.update_dp_state(_one_rank_queued(), all_idle=False)
    scheduler.update_dp_state(_one_rank_queued(ranks=4), all_idle=False)
    assert len(hold.fitter.solver) == 0
    assert not hold.hold


def test_the_group_agrees_on_the_smallest_time_budget_cap(monkeypatch):
    scheduler, hold = _hold_scheduler()
    _warm_fit(hold.fitter)
    rows = [
        r._replace(cap=c) for r, c in zip(_one_rank_queued(ranks=3), (512, -1, 256))
    ]
    scheduler.update_dp_state(rows, all_idle=False)
    assert scheduler.prefill_cap_override == 256


def test_seeded_policy_is_deterministic():
    """Every rank feeds the same rows and fit, so every rank decides alike."""
    rng = random.Random(3)
    seqs = []
    for _ in range(2):
        hold = _policy(weight=0.5)
        r = random.Random(7)
        out = []
        for _ in range(200):
            rows = _one_rank_queued(period=r.uniform(0.01, 0.05), x=r.randint(64, 4096))
            out.append(hold.update(rows, COST))
        seqs.append(out)
    assert seqs[0] == seqs[1]
    del rng
