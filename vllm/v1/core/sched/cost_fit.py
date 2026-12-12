# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Online fit of the prefill step cost model.

A data-parallel MoE step ends with its slowest rank, so the period a rank
measures is explained by the largest token count and the largest attention work
across the ranks, not by its own. `StepCostFitter` records each step's local
figures, exchanges them with the DP group over an asynchronous CPU collective
on a fixed schedule, and fits `fixed + a * tokens + c * attention work` to the
merged steps. Every rank receives the same samples at the same step and so
installs the same coefficients.

The same solver also prices steps for the cross-DP prefill hold
(`dp_prefill_hold.py`): `StepCostSolver.step_cost` fits decode-only steps and
steps that carry prefill as two regimes of one window, with the total tokens of
the DP group as an extra term of the second, so the hold can tell the part of a
mixed step that releasing prefills together amortizes from the part every token
pays anyway. With the hold on, merged steps arrive every step on the hold's DP
sync instead of over this module's own exchange (`StepCostFitter.ingest`), so
there is one fit and one window for every consumer.
"""

import math
import statistics
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch
import torch.distributed as dist

import vllm.envs as envs
from vllm.logger import init_logger

logger = init_logger(__name__)

# Columns of one step's row in the exchanged payload.
_KEY, _PERIOD_MS, _TOKENS, _ATTN, _PREFILL = range(5)
_COLUMNS = 5


@dataclass(frozen=True)
class StepSample:
    """A step as the DP group saw it.

    Attributes:
        key: Step identifier, equal on every rank for the same step.
        period_ms: Time since the previous step's output.
        tokens: Tokens the step carried, on the rank that carried most.
        attn_work: `sum(q * (context + q / 2))` over a rank's prefill chunks,
            on the rank with the most.
        prefill_tokens: Prefill tokens, on the rank with the most.
        total_tokens: Tokens the step carried summed over the ranks, or -1 when
            unknown (then taken as `tokens`).

    """

    key: int
    period_ms: float
    tokens: int
    attn_work: float
    prefill_tokens: int
    total_tokens: int = -1


@dataclass(frozen=True)
class StepCost:
    """Step periods in milliseconds, fitted separately for the two kinds of
    step a lockstep DP group runs.

    A decode-only step with `M` tokens on its busiest rank takes::

        decode_fixed_ms + decode_ms_per_token * M

    and a step that carries prefill, with `M` tokens on its busiest rank, `S`
    tokens over all ranks and attention work `W` on the rank with the most::

        fixed_ms + ms_per_token * M + ms_per_token_sum * S
        +ms_per_token_context * W

    Attributes:
        mixed_ready: Whether enough steps with prefill were seen to fit the
            second regime; until then its terms are the configured prior.

    """

    decode_fixed_ms: float
    decode_ms_per_token: float
    fixed_ms: float
    ms_per_token: float
    ms_per_token_sum: float
    ms_per_token_context: float
    mixed_ready: bool

    def decode_ms(self, max_tokens: float) -> float:
        return self.decode_fixed_ms + self.decode_ms_per_token * max_tokens

    def mixed_ms(self, max_tokens: float, sum_tokens: float, attn_work: float) -> float:
        return (
            self.fixed_ms
            + self.ms_per_token * max_tokens
            + self.ms_per_token_sum * sum_tokens
            + self.ms_per_token_context * attn_work
        )

    def predict_ms(self, sample: "StepSample") -> float:
        """Modelled period of `sample` in its regime."""
        if sample.prefill_tokens <= 0:
            return self.decode_ms(sample.tokens)
        total = sample.total_tokens if sample.total_tokens >= 0 else sample.tokens
        return self.mixed_ms(sample.tokens, total, sample.attn_work)

    def mixed_overhead_ms(self, max_tokens: float, sum_tokens: float) -> float:
        """What turning a decode-only step of these tokens into a mixed one
        costs before any prefill token: the part of a mixed step that releasing
        the ranks' prefills together pays once instead of once per rank."""
        return max(
            0.0,
            self.mixed_ms(max_tokens, sum_tokens, 0.0) - self.decode_ms(max_tokens),
        )


def _ridge_nonneg(
    y: np.ndarray,
    z: np.ndarray,
    w: np.ndarray,
    prior: np.ndarray,
    scale: np.ndarray,
    lower: np.ndarray,
    prior_samples: float,
) -> np.ndarray:
    """Weighted ridge fit of `y ~ z @ theta` toward `prior`, with each
    coefficient kept at or above `lower`.

    The columns are scaled by `scale` so the ridge, one `prior_samples`-sized
    observation of typical size per term, weighs every term alike. A term that
    falls below its bound is pinned there and the rest are refitted, which is
    the active-set solution when at most a few terms bind.
    """
    zs = z * scale
    prior_u = prior / scale
    lower_u = lower / scale
    gram = (zs * w[:, None]).T @ zs
    typical = (w[:, None] * zs**2).sum(axis=0) / max(w.sum(), 1e-12)
    ridge = np.diag(np.maximum(prior_samples * typical, 1e-9 * np.diag(gram).max()))
    rhs = (zs * w[:, None]).T @ y + ridge @ prior_u
    a = gram + ridge
    free = np.ones(len(prior), dtype=bool)
    u = lower_u.copy()
    for _ in range(len(prior)):
        u = lower_u.copy()
        idx = np.flatnonzero(free)
        if len(idx):
            # Move the pinned terms' contribution to the right-hand side.
            rhs_free = rhs[idx] - a[np.ix_(idx, ~free)] @ lower_u[~free]
            u[idx] = np.linalg.solve(a[np.ix_(idx, idx)], rhs_free)
        below = free & (u < lower_u)
        if not below.any():
            break
        free &= ~below
    return np.maximum(u, lower_u) * scale


@dataclass(frozen=True)
class FitDiagnostics:
    """The window a fit used.

    Attributes:
        steps: Steps in the window.
        prefill_steps: How many carried prefill.
        tokens_std: Weighted standard deviation of the token counts; a
            coefficient on a figure that barely varies is not determined.
        attn_work_std: The same for the attention work.
        residual_ms: Weighted RMS of what the fit leaves unexplained.
        median_period_ms: Median step period.

    """

    steps: int
    prefill_steps: int
    tokens_std: float
    attn_work_std: float
    residual_ms: float
    median_period_ms: float


class StepCostSolver:
    """Ridge fit of `fixed_ms + ms_per_token * tokens + ms_per_token_context *
    attn_work` toward configured coefficients.

    The prior counts as `prior_samples` observations of typical size, enough to
    keep a term the data does not vary at its prior. A fitted term is only kept
    valid, so a cost model can be built from it: fixed and per-context time not
    below 0, per-token time above 0. Recent steps weigh more: a step's weight
    halves every `half_life` steps.
    """

    # Size of a parameter whose prior is 0, which only fixes the units.
    _FLOOR = (1.0, 1e-3, 1e-7)
    # What a coefficient may not fall below: the per-token time must stay positive.
    _LOWER = (0.0, 1e-9, 0.0)

    def __init__(
        self,
        prior: tuple[float, float, float],
        window: int = 512,
        half_life: float = 256.0,
        prior_samples: float = 1.0,
        min_samples: int = 16,
    ) -> None:
        self.prior = prior
        self.min_samples = min_samples
        self._scale = np.array([max(p, f) for p, f in zip(prior, self._FLOOR)])
        self._prior_u = np.array(prior) / self._scale
        self.prior_samples = prior_samples
        self.half_life = half_life
        # period, 1, tokens, attention work, whether the step carried prefill,
        # tokens summed over the ranks (-1 when unknown). `_rows` is the recent
        # window of both kinds; each regime also keeps its own last `window`
        # steps, so steps with prefill made rare by long decode stretches (or by
        # the prefill hold batching them) do not age out of the fit.
        self._rows: deque[tuple[float, float, float, float, float, float]] = deque(
            maxlen=window
        )
        self._mixed_rows: deque[tuple[float, float, float, float, float, float]] = (
            deque(maxlen=window)
        )
        self._decode_rows: deque[tuple[float, float, float, float, float, float]] = (
            deque(maxlen=window)
        )
        # `step_cost` refits at most once per `refit_every` new steps.
        self.refit_every = 8
        self._version = 0
        self._cost_version = -1
        self._cost: StepCost | None = None

    def add(self, sample: StepSample) -> None:
        """Add a step; one with a figure that is not a finite number is ignored."""
        if not all(
            math.isfinite(v)
            for v in (
                sample.period_ms,
                sample.tokens,
                sample.attn_work,
                sample.total_tokens,
            )
        ):
            return
        row = (
            sample.period_ms,
            1.0,
            float(sample.tokens),
            float(sample.attn_work),
            float(sample.prefill_tokens > 0),
            float(sample.total_tokens),
        )
        self._rows.append(row)
        (self._mixed_rows if row[4] else self._decode_rows).append(row)
        self._version += 1

    def __len__(self) -> int:
        return len(self._rows)

    def reset(self) -> None:
        """Forget every step, e.g. when the DP group changes size."""
        self._rows.clear()
        self._mixed_rows.clear()
        self._decode_rows.clear()
        self._version += 1
        self._cost = None
        self._cost_version = -1

    # Decode-only steps needed before the decode regime is priced; until 16
    # are in it is their median, which drops a compile or capture spike.
    _MIN_DECODE_SAMPLES = 3
    _DECODE_MEDIAN_SAMPLES = 16

    def step_cost(self, fresh: bool = False) -> StepCost | None:
        """Both regimes fitted to the window, or None before any decode-only
        step period is known. Refitted once per `refit_every` new steps unless
        `fresh`."""
        if self._cost_version == self._version or (
            not fresh
            and self._cost is not None
            and self._version - self._cost_version < self.refit_every
        ):
            return self._cost
        self._cost_version = self._version
        self._cost = self._fit_step_cost()
        return self._cost

    def _weights(self, n: int) -> np.ndarray:
        age = np.arange(n - 1, -1, -1)
        return 0.5 ** (age / self.half_life)

    def _fit_step_cost(self) -> StepCost | None:
        if len(self._decode_rows) < self._MIN_DECODE_SAMPLES:
            return None
        decode = np.array(self._decode_rows)
        if len(decode) < self._DECODE_MEDIAN_SAMPLES:
            d0, d1 = float(np.median(decode[:, 0])), 0.0
        else:
            d0, d1 = _ridge_nonneg(
                decode[:, 0],
                decode[:, 1:3],
                self._weights(len(decode)),
                prior=np.array([float(np.median(decode[:, 0])), 0.0]),
                scale=np.array([max(float(np.median(decode[:, 0])), 1.0), 1e-3]),
                lower=np.zeros(2),
                # Decode steps are most of the window; the ridge only keeps a
                # batch size that never varies solvable, so it stays weak: the
                # per-token term is small next to the fixed one and a stronger
                # pull would shift it into the intercept.
                prior_samples=1e-3,
            ).tolist()

        mixed = np.array(self._mixed_rows) if self._mixed_rows else np.empty((0, 6))
        fixed, per_token, per_context = self.prior
        per_sum = 0.0
        ready = len(mixed) >= self.min_samples
        if ready:
            total = np.where(mixed[:, 5] >= 0, mixed[:, 5], mixed[:, 2])
            w = self._weights(len(mixed))
            # The sum over ranks is a term of its own only where it varies apart
            # from the busiest rank's tokens; with one rank they are the same.
            spread = total - mixed[:, 2]
            mean_m = max(float((w * mixed[:, 2]).sum() / w.sum()), 1.0)
            separable = (
                float(
                    np.sqrt(
                        (w * (spread - (w * spread).sum() / w.sum()) ** 2).sum()
                        / w.sum()
                    )
                )
                > 1e-3 * mean_m
            )
            if separable:
                z = np.column_stack((mixed[:, 1], mixed[:, 2], total, mixed[:, 3]))
                prior = np.array([fixed, per_token, 0.0, per_context])
                lower = np.array([0.0, 0.0, 0.0, 0.0])
            else:
                z = mixed[:, 1:4]
                prior = np.array(self.prior)
                lower = np.array([0.0, 0.0, 0.0])
            floors = (
                self._FLOOR[:2] + (self._FLOOR[1],) + self._FLOOR[2:]
                if separable
                else self._FLOOR
            )
            theta = _ridge_nonneg(
                mixed[:, 0],
                z,
                w,
                prior=prior,
                scale=np.array([max(p, f) for p, f in zip(prior, floors)]),
                lower=lower,
                prior_samples=self.prior_samples,
            ).tolist()
            if separable:
                fixed, per_token, per_sum, per_context = theta
            else:
                fixed, per_token, per_context = theta
        return StepCost(
            decode_fixed_ms=d0,
            decode_ms_per_token=d1,
            fixed_ms=fixed,
            ms_per_token=per_token,
            ms_per_token_sum=per_sum,
            ms_per_token_context=per_context,
            mixed_ready=ready,
        )

    def diagnostics(self, theta: tuple[float, float, float]) -> "FitDiagnostics":
        """What the window holds and how well `theta` explains it, to tell a fit
        the data determines from one it does not."""
        rows = np.array(self._rows)
        if not len(rows):
            return FitDiagnostics(0, 0, 0.0, 0.0, 0.0, 0.0)
        age = np.arange(len(rows) - 1, -1, -1)
        w = 0.5 ** (age / self.half_life)
        w = w / w.sum()

        def spread(x: np.ndarray) -> float:
            return float(np.sqrt((w * (x - (w * x).sum()) ** 2).sum()))

        residual = rows[:, 0] - rows[:, 1:4] @ np.array(theta)
        return FitDiagnostics(
            steps=len(rows),
            prefill_steps=int(rows[:, 4].sum()),
            tokens_std=spread(rows[:, 2]),
            attn_work_std=spread(rows[:, 3]),
            residual_ms=float(np.sqrt((w * residual**2).sum())),
            median_period_ms=float(np.median(rows[:, 0])),
        )

    def fit(self) -> tuple[float, float, float]:
        """The coefficients, the prior until `min_samples` steps that carried
        prefill are in: the prefill terms are what this prices, and a window of
        decode-only steps would fit them to the decode step's own overhead.
        Uses the same last `window` steps with prefill as `step_cost`."""
        rows = np.array(self._mixed_rows)
        if len(rows) < self.min_samples:
            return self.prior
        y = rows[:, 0]
        z = rows[:, 1:4] * self._scale
        age = np.arange(len(rows) - 1, -1, -1)
        w = 0.5 ** (age / self.half_life)
        gram = (z * w[:, None]).T @ z
        typical = (w[:, None] * z**2).sum(axis=0) / w.sum()
        # The floor keeps a term the data never varies solvable: it then stays put.
        ridge = np.diag(
            np.maximum(self.prior_samples * typical, 1e-9 * np.diag(gram).max())
        )
        rhs = (z * w[:, None]).T @ y + ridge @ self._prior_u
        u = np.linalg.solve(gram + ridge, rhs)
        theta = np.maximum(u * self._scale, self._LOWER)
        return float(theta[0]), float(theta[1]), float(theta[2])


class StepCostFitter:
    """Records steps, shares them over the DP group and fits the cost model.

    The scheduler calls `record` for each step's output. With a DP group the
    engine core calls `tick` once per loop pass with its step counter, which is
    equal on every rank. Every `interval` steps `tick` finishes the exchange
    started at the previous interval, fits, and calls `on_fit`, then starts the
    next exchange, so the collective has a whole interval to complete. Without a
    group `tick` fits at once.
    """

    def __init__(
        self,
        solver: StepCostSolver,
        interval: int,
        max_period_ms: float,
        on_fit: Callable[[tuple[float, float, float], list[StepSample]], None],
    ) -> None:
        if interval < 1:
            raise ValueError(f"The fit interval must be >= 1 step: {interval}")
        self.solver = solver
        self.interval = interval
        self.max_period_ms = max_period_ms
        self.on_fit = on_fit
        self._max_rows = interval + 8
        self._local: deque[StepSample] = deque(maxlen=4 * self._max_rows)
        self._last_output: float | None = None
        self._local_key = 0
        self._unsent = 0
        self._sent_key = -1
        self._last_step = 0
        self._pending: tuple[dist.Work, list[torch.Tensor]] | None = None
        self.exchanging = False
        # With an external exchange (the prefill hold's per-step DP sync) the
        # local steps wait here for it instead of going out every interval.
        self.external = False
        self._outbox: deque[StepSample] = deque(maxlen=8)
        self._batch: list[StepSample] = []
        # Consecutive merged steps rejected as stalls, per regime.
        self._stall_rejects = [0, 0]

    # A merged step longer than this many times its modelled period is a stall
    # (e.g. a host hiccup) unless this many arrive in a row: a regime shift.
    STALL_FACTOR = 3.0
    MAX_STALL_REJECTS = 5

    def use_external_exchange(self) -> None:
        """Leave the exchange to the caller: `record` queues the local steps
        for `take_unsent`, `tick` does nothing, and the caller feeds the merged
        steps back with `ingest`."""
        self.external = True
        self.exchanging = True

    def take_unsent(self) -> StepSample | None:
        """The oldest local step not yet handed to the external exchange."""
        return self._outbox.popleft() if self._outbox else None

    def reset_clock(self) -> None:
        """Forget the last output time, so an idle gap is not a step."""
        self._last_output = None

    def reset(self) -> None:
        """Forget every step, e.g. when the DP group changes size."""
        self.solver.reset()
        self._outbox.clear()
        self._batch.clear()
        self._local.clear()
        self._stall_rejects = [0, 0]
        self._last_output = None

    def ingest(self, samples: list[StepSample]) -> None:
        """Add merged steps from an external exchange, identical on every rank
        in the same order, and call `on_fit` once per `interval` of them.

        A step far longer than the fit predicts is dropped as a stall unless
        `MAX_STALL_REJECTS` arrive in a row, which marks a real shift.
        """
        for sample in samples:
            if self._is_stall(sample):
                continue
            self.solver.add(sample)
            self._batch.append(sample)
        if len(self._batch) >= self.interval:
            batch, self._batch = self._batch, []
            self.on_fit(self.solver.fit(), batch)

    def _is_stall(self, sample: StepSample) -> bool:
        cost = self.solver.step_cost()
        regime = int(sample.prefill_tokens > 0)
        if cost is None or (regime and not cost.mixed_ready):
            return False
        if sample.period_ms <= self.STALL_FACTOR * cost.predict_ms(sample):
            self._stall_rejects[regime] = 0
            return False
        self._stall_rejects[regime] += 1
        if self._stall_rejects[regime] >= self.MAX_STALL_REJECTS:
            self._stall_rejects[regime] = 0
            return False
        return True

    @classmethod
    def from_env(
        cls,
        prior: tuple[float, float, float],
        budget_ms: float,
        on_fit: Callable[[tuple[float, float, float], list[StepSample]], None],
    ) -> "StepCostFitter":
        return cls(
            StepCostSolver(prior),
            envs.VLLM_PREFILL_COST_FIT_INTERVAL,
            4 * budget_ms,
            on_fit,
        )

    def record(
        self,
        now: float,
        key: int,
        tokens: int,
        attn_work: float,
        prefill_tokens: int,
    ) -> None:
        """Note a step's output. O(1).

        A gap longer than `max_period_ms` is an idle engine, not a step, and is
        left out.

        Args:
            now: Monotonic time of the output, in seconds.
            key: The step's id, equal on every DP rank for the same step; negative
                when the engine has no DP peers to match it with.
            tokens: Tokens the step carried on this rank.
            attn_work: `sum(q * (context + q / 2))` over this rank's prefill chunks.
            prefill_tokens: Prefill tokens on this rank.

        """
        last, self._last_output = self._last_output, now
        if last is None:
            return
        period_ms = (now - last) * 1000
        if period_ms > self.max_period_ms:
            return
        if key < 0:
            key, self._local_key = self._local_key, self._local_key + 1
        sample = StepSample(key, period_ms, tokens, attn_work, prefill_tokens)
        if self.external:
            self._outbox.append(sample)
            return
        self._local.append(sample)
        self._unsent += 1
        if not self.exchanging and self._unsent >= self.interval:
            self.tick(None, self._last_step + self.interval)

    def tick(self, group: dist.ProcessGroup | None, step: int) -> None:
        """Advance the schedule; call on every rank at the same `step`.

        Args:
            group: The DP group, or None when this rank is alone.
            step: The engine core's step counter; a smaller value than the last
                call starts a new wave.

        """
        if self.external:
            return
        if group is not None and group.size() > 1:
            self.exchanging = True
        if step < self._last_step:
            self._complete_pending()
        self._last_step = step
        if step % self.interval != 0:
            return
        if group is None or group.size() == 1:
            self._finish([self._payload()])
            return
        self._complete_pending()
        payload = self._payload()
        gathered = [torch.empty_like(payload) for _ in range(group.size())]
        self._pending = (
            dist.all_gather(gathered, payload, group, async_op=True),
            gathered,
        )

    def _complete_pending(self) -> None:
        pending, self._pending = self._pending, None
        if pending is not None:
            work, gathered = pending
            work.wait()
            self._finish(gathered)

    def _payload(self) -> torch.Tensor:
        fresh = [s for s in self._local if s.key > self._sent_key]
        fresh = fresh[-self._max_rows :]
        self._unsent = 0
        payload = np.full((self._max_rows, _COLUMNS), -1.0)
        if fresh:
            payload[: len(fresh)] = [
                (s.key, s.period_ms, s.tokens, s.attn_work, s.prefill_tokens)
                for s in fresh
            ]
            self._sent_key = fresh[-1].key
        return torch.from_numpy(payload)

    def _finish(self, gathered: list[torch.Tensor]) -> None:
        rows = np.concatenate([g.numpy() for g in gathered])
        rows = rows[rows[:, _KEY] >= 0]
        rows = rows[np.argsort(rows[:, _KEY], kind="stable")]
        if not len(rows):
            self.on_fit(self.solver.fit(), [])
            return
        keys, starts = np.unique(rows[:, _KEY], return_index=True)
        tokens = np.maximum.reduceat(rows[:, _TOKENS], starts)
        total = np.add.reduceat(rows[:, _TOKENS], starts)
        attn = np.maximum.reduceat(rows[:, _ATTN], starts)
        prefill = np.maximum.reduceat(rows[:, _PREFILL], starts)
        periods = np.split(rows[:, _PERIOD_MS], starts[1:])
        merged = [
            StepSample(
                int(key),
                statistics.median(period.tolist()),
                int(tokens[i]),
                float(attn[i]),
                int(prefill[i]),
                int(total[i]),
            )
            for i, (key, period) in enumerate(zip(keys, periods, strict=True))
        ]
        for sample in merged:
            self.solver.add(sample)
        self.on_fit(self.solver.fit(), merged)
