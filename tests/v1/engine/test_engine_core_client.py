# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import asyncio
import importlib
import inspect
import multiprocessing
import os
import signal
import time
import uuid
from collections import Counter
from concurrent.futures import Future
from dataclasses import dataclass
from threading import Thread
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest
import torch
from transformers import AutoTokenizer

from tests.utils import multi_gpu_test
from vllm import SamplingParams
from vllm.distributed.kv_events import BlockStored, KVEventBatch, ZmqEventPublisher
from vllm.engine.arg_utils import EngineArgs
from vllm.platforms import current_platform
from vllm.pooling_params import LateInteractionParams, PoolingParams
from vllm.usage.usage_lib import UsageContext
from vllm.utils.torch_utils import set_default_torch_num_threads
from vllm.v1.engine import (
    EngineCoreOutput,
    EngineCoreOutputs,
    EngineCoreReadyResponse,
    EngineCoreRequest,
    KVCacheGroupMetadata,
)
from vllm.v1.engine.core import EngineCore
from vllm.v1.engine.core_client import (
    AsyncMPClient,
    DPLBAsyncMPClient,
    EngineCoreClient,
    MPClient,
    SyncMPClient,
)
from vllm.v1.engine.dp_lb_shared import SharedDPLoadStats
from vllm.v1.engine.utils import CoreEngineProcManager
from vllm.v1.executor.abstract import Executor
from vllm.v1.pool.late_interaction import (
    LATE_INTERACTION_MODE_CACHE_QUERY,
    LATE_INTERACTION_MODE_SCORE_DOC,
)

from ...distributed.conftest import MockSubscriber
from ...utils import create_new_process_for_each_test

if not (current_platform.is_cuda_alike() or current_platform.is_xpu()):
    pytest.skip(
        reason="V1 currently only supported on CUDA-alike and XPU platforms",
        allow_module_level=True,
    )

MODEL_NAME = "meta-llama/Llama-3.2-1B-Instruct"
TOKENIZER = AutoTokenizer.from_pretrained(MODEL_NAME)
PROMPT = "Hello my name is Robert and I love quantization kernels"
PROMPT_TOKENS = TOKENIZER(PROMPT).input_ids
TEST_MODULE = "tests.v1.engine.test_engine_core_client"

_REQUEST_COUNTER = 0


def make_request(
    params: SamplingParams, prompt_tokens_ids: list[int] | None = None
) -> EngineCoreRequest:
    if not prompt_tokens_ids:
        prompt_tokens_ids = PROMPT_TOKENS

    global _REQUEST_COUNTER
    _REQUEST_COUNTER += 1
    request_id = f"request-{_REQUEST_COUNTER}"
    return EngineCoreRequest(
        request_id=request_id,
        external_req_id=f"{request_id}-{uuid.uuid4()}",
        prompt_token_ids=prompt_tokens_ids,
        mm_features=None,
        sampling_params=params,
        pooling_params=None,
        arrival_time=time.time(),
        lora_request=None,
        cache_salt=None,
        data_parallel_rank=None,
    )


def _reload_envs_module():
    import vllm.envs as envs_mod

    cache_clear = getattr(getattr(envs_mod, "__getattr__", None), "cache_clear", None)
    if cache_clear is not None:
        cache_clear()
    return importlib.reload(envs_mod)


def _reload_core_client_module():
    module = importlib.import_module("vllm.v1.engine.core_client")
    return importlib.reload(module)


# The launcher aborts startup if an engine exits, so engine startup has no
# deadline unless VLLM_ENGINE_READY_TIMEOUT_S is set.
@pytest.mark.parametrize(
    ("timeout_value", "expected_poll_timeout"), [(654, 654_000), (None, None)]
)
def test_mp_client_uses_env_timeout(
    monkeypatch: pytest.MonkeyPatch, timeout_value, expected_poll_timeout
):
    if timeout_value is None:
        monkeypatch.delenv("VLLM_ENGINE_READY_TIMEOUT_S", raising=False)
    else:
        monkeypatch.setenv("VLLM_ENGINE_READY_TIMEOUT_S", str(timeout_value))

    # Ensure that the environment variable is loaded if caching is enabled
    _reload_envs_module()
    core_client_mod = _reload_core_client_module()

    poll_timeouts: list[int | None] = []

    class ShadowSocket:
        def poll(self, timeout: int | None) -> int:
            # Capture the timeout value for each poll call
            poll_timeouts.append(timeout)
            return 1

        def recv_multipart(self):
            return (b"\x00\x00", b"")

    class DummySocket:
        def send_multipart(self, _msg, *, copy: bool = False, track: bool = False):
            if track:
                return SimpleNamespace(done=True)

        def recv_multipart(self, *, copy: bool = False):
            return (b"", b"")

        def close(self, *, linger: int = 0):
            pass

        def bind(self, _address):
            pass

        def connect(self, _address):
            pass

        def setsockopt(self, *_args, **_kwargs):
            pass

        def getsockopt_string(self, _option):
            return "inproc://dummy"

    monkeypatch.setattr(core_client_mod.zmq.Socket, "shadow", lambda *_: ShadowSocket())
    monkeypatch.setattr(
        core_client_mod, "make_zmq_socket", lambda *_, **__: DummySocket()
    )

    parallel_config = SimpleNamespace(
        data_parallel_size=1,
        data_parallel_rank=0,
        data_parallel_index=0,
        data_parallel_size_local=1,
        data_parallel_rank_local=None,
        data_parallel_hybrid_lb=False,
        data_parallel_external_lb=False,
        local_engines_only=False,
        enable_elastic_ep=False,
    )
    vllm_config = SimpleNamespace(
        parallel_config=parallel_config,
        cache_config=SimpleNamespace(effective_attention_block_size=None),
    )

    client = core_client_mod.MPClient(
        asyncio_mode=False,
        vllm_config=vllm_config,
        executor_class=object,
        collect_stats=False,
        client_addresses={
            "input_address": "inproc://input",
            "output_address": "inproc://output",
        },
    )
    try:
        assert poll_timeouts == [expected_poll_timeout]
    finally:
        client.shutdown()


def _make_pooling_request(
    request_id: str, *, mode: str | None = None, query_key: str | None = None
) -> EngineCoreRequest:
    late_interaction_params = None
    if mode is not None and query_key is not None:
        late_interaction_params = LateInteractionParams(
            mode=mode,
            query_key=query_key,
        )

    return EngineCoreRequest(
        request_id=request_id,
        prompt_token_ids=[1, 2, 3],
        mm_features=None,
        sampling_params=None,
        pooling_params=PoolingParams(
            task="token_embed",
            late_interaction_params=late_interaction_params,
        ),
        arrival_time=time.time(),
        lora_request=None,
        cache_salt=None,
        data_parallel_rank=None,
    )


def _make_dplb_client(
    num_engines: int = 3,
    client_count: int = 1,
    token_aware: bool = False,
    prefill_tokens_per_request: int = 1000,
) -> DPLBAsyncMPClient:
    client = object.__new__(DPLBAsyncMPClient)
    client.client_count = client_count
    client.reqs_in_flight = {}
    client.streaming_reqs = set()
    client.engine_inflight = Counter()
    client.token_aware_lb = token_aware
    client.lb_prefill_tokens_per_request = prefill_tokens_per_request
    client.lb_max_pending_requests = 4.0
    client.lb_step_budget_ms = 0.0
    client.req_pending_prefill = {}
    client.lb_snapshot_seq = 0
    client.shared_load = None
    client.engine_pending_tokens = Counter()
    client.engine_pending_ms = Counter()
    client.core_engines = [bytes([i, 0]) for i in range(num_engines)]
    # [waiting, running, kv_cache_usage, pending_prefill_tokens]
    client.lb_engines = [[0, 0, 0.0, 0] for _ in range(num_engines)]
    client.eng_start_index = 0
    client._kv_event_sources = {}
    client.vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(all2all_backend="allgather_reducescatter"),
    )
    return client


def test_dplb_weight_checksums_gather_every_engine():
    """call_utility_async on a DPLB client would keep only the first engine."""
    client = _make_dplb_client(num_engines=2)

    async def call_utility(method, *args, engine):
        assert (method, args) == ("compute_weight_checksums", ("both",))
        return [{f"dp{engine[0]}:tp{tp}:w": "x"} for tp in (0, 1)]

    client._call_utility_async = call_utility  # type: ignore[method-assign]
    workers = asyncio.run(client.compute_weight_checksums_async("both"))
    assert [key for worker in workers for key in worker] == [
        "dp0:tp0:w",
        "dp0:tp1:w",
        "dp1:tp0:w",
        "dp1:tp1:w",
    ]


def test_dplb_collective_rpc_gathers_every_engine():
    client = _make_dplb_client(num_engines=2)

    async def call_utility(method, *args, engine):
        assert (method, args) == (
            "collective_rpc",
            ("weight_checker_conflict", None, ("both", True), None),
        )
        return [None] if engine == client.core_engines[0] else ["conflict"]

    client._call_utility_async = call_utility  # type: ignore[method-assign]
    results = asyncio.run(
        client.collective_rpc_async("weight_checker_conflict", args=("both", True))
    )
    assert results == [None, "conflict"]


def test_dplb_late_interaction_sticky_routing():
    client = _make_dplb_client()

    query_key = "rerank-abc-query-0"
    query_request = _make_pooling_request(
        "query-req", mode=LATE_INTERACTION_MODE_CACHE_QUERY, query_key=query_key
    )
    doc_request = _make_pooling_request(
        "doc-req", mode=LATE_INTERACTION_MODE_SCORE_DOC, query_key=query_key
    )

    query_engine = client.get_core_engine_for_request(query_request)
    doc_engine = client.get_core_engine_for_request(doc_request)

    assert query_engine == doc_engine
    assert client.reqs_in_flight["query-req"] == query_engine
    assert client.reqs_in_flight["doc-req"] == doc_engine


def test_dplb_non_late_interaction_still_uses_lb():
    client = _make_dplb_client()
    client.lb_engines = [[2, 1, 0.0], [0, 0, 0.0], [1, 0, 0.0]]

    request = make_request(SamplingParams(max_tokens=1))
    chosen_engine = client.get_core_engine_for_request(request)

    assert chosen_engine == client.core_engines[1]
    assert client.lb_engines[1][0] == 1


def test_dplb_in_flight_request_stays_on_same_engine():
    client = _make_dplb_client()
    request = make_request(SamplingParams(max_tokens=1))
    engine = client.core_engines[2]
    client.reqs_in_flight[request.request_id] = engine
    client.engine_inflight[engine] = 1

    chosen_engine = client.get_core_engine_for_request(request)

    assert chosen_engine == engine
    assert client.engine_inflight[engine] == 1


def test_dplb_burst_round_robins_despite_snapshot_rebinds():
    """A stats snapshot rebind wipes the optimistic lb_engines increments;
    the exact in-flight floor must keep a burst spreading round-robin."""
    client = _make_dplb_client(num_engines=4)

    for _ in range(4):
        client.get_core_engine_for_request(make_request(SamplingParams(max_tokens=1)))
    # Coordinator snapshot arrives, not yet reflecting the 4 routed requests.
    client.lb_engines = [[0, 0, 0.0] for _ in range(4)]
    for _ in range(4):
        client.get_core_engine_for_request(make_request(SamplingParams(max_tokens=1)))

    assert sorted(client.engine_inflight.values()) == [2, 2, 2, 2]


@pytest.mark.asyncio
async def test_dplb_scale_down_routes_after_stale_stats_snapshot():
    """A coordinator snapshot during scale-down must only route to survivors."""
    import msgspec
    import zmq.asyncio

    client = _make_dplb_client(num_engines=4)
    client.engine_ranks_managed = list(range(4))
    client.engines_running = True
    client.current_wave = 0
    client.resources = SimpleNamespace(stats_update_task=None)
    client.stats_update_address = "inproc://scale-down-stats"
    client.scale_sock_addr = "inproc://scale-down-notify"
    pause_started = asyncio.Event()

    async def pause_scheduler(*args, **kwargs):
        pause_started.set()
        await asyncio.Future()

    client._call_utility_async = pause_scheduler  # type: ignore[method-assign]

    with (
        zmq.asyncio.Context() as ctx,
        ctx.socket(zmq.XPUB) as coordinator,
        ctx.socket(zmq.PAIR) as scale_socket,
    ):
        client.ctx = ctx
        coordinator.bind(client.stats_update_address)
        scale_socket.bind(client.scale_sock_addr)
        client._ensure_stats_update_task()
        scale_task = None
        try:
            # Wait for subscription so the snapshot cannot be dropped.
            await asyncio.wait_for(coordinator.recv(), timeout=5)
            scale_task = asyncio.create_task(client._commit_scale_down_elastic_ep(2))
            await asyncio.wait_for(pause_started.wait(), timeout=5)

            # The coordinator still knows about all four engines while the
            # client has already stopped routing to the two removed engines.
            counts = [[0, 0, 0.0], [0, 0, 0.0], [1, 0, 0.0], [1, 0, 0.0]]
            await coordinator.send(msgspec.msgpack.encode((counts, 1, True)))

            async def wait_for_snapshot():
                while client.current_wave != 1:
                    await asyncio.sleep(0)

            await asyncio.wait_for(wait_for_snapshot(), timeout=5)
            chosen = client.get_core_engine_for_request(
                _make_pooling_request("scale-down-request")
            )
            assert chosen == client.core_engines[0]
        finally:
            stats_update_task = client.resources.stats_update_task
            assert stats_update_task is not None
            tasks = [stats_update_task]
            if scale_task is not None:
                tasks.append(scale_task)
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)


def test_dplb_snapshot_backpressure_overrides_inflight():
    """An engine reported heavily loaded by the coordinator is avoided even
    when this client has routed nothing to it."""
    client = _make_dplb_client(num_engines=2)
    client.lb_engines = [[5, 10, 0.0], [0, 0, 0.0]]

    chosen = client.get_core_engine_for_request(
        make_request(SamplingParams(max_tokens=1))
    )

    assert chosen == client.core_engines[1]


def test_dplb_kv_pressure_amplifies_waiting_penalty():
    """A waiting queue on a KV-bound engine (slow drain) is penalized, while
    the same queue with low KV usage is not (e.g. transient burst)."""
    client = _make_dplb_client(num_engines=2)
    # Engine 0 has a smaller total but is KV-bound with a queue.
    client.lb_engines = [[5, 10, 1.0], [0, 20, 0.2]]

    chosen = client.get_core_engine_for_request(
        make_request(SamplingParams(max_tokens=1))
    )
    assert chosen == client.core_engines[1]

    # Same counts without KV pressure: the smaller total wins.
    client = _make_dplb_client(num_engines=2)
    client.lb_engines = [[5, 10, 0.2], [0, 20, 0.2]]

    chosen = client.get_core_engine_for_request(
        make_request(SamplingParams(max_tokens=1))
    )
    assert chosen == client.core_engines[0]


def test_dplb_finished_requests_release_inflight():
    client = _make_dplb_client(num_engines=2)

    req = make_request(SamplingParams(max_tokens=1))
    engine = client.get_core_engine_for_request(req)
    assert client.engine_inflight[engine] == 1

    outputs = EngineCoreOutputs(finished_requests={req.request_id})
    asyncio.run(DPLBAsyncMPClient.process_engine_outputs(client, outputs))

    assert client.engine_inflight[engine] == 0
    assert req.request_id not in client.reqs_in_flight


@pytest.mark.parametrize(("token_aware", "expected"), [(False, 0), (True, 1)])
def test_dplb_token_aware_routing_avoids_an_engine_busy_prefilling(
    token_aware: bool, expected: int
):
    """Both engines run one request, but engine 0 reports 4000 tokens of
    unfinished prefill. Without them the scores tie and engine 0 wins the scan;
    with them the request goes to engine 1."""
    client = _make_dplb_client(num_engines=2, token_aware=token_aware)
    client.lb_engines = [[0, 1, 0.0, 4000], [0, 1, 0.0, 0]]

    chosen = client.get_core_engine_for_request(
        make_request(SamplingParams(max_tokens=1), [7] * 500)
    )

    assert chosen == client.core_engines[expected]


def test_dplb_token_aware_weighs_tokens_against_requests():
    """Reported prefill tokens trade off against the request count at
    `lb_prefill_tokens_per_request` tokens per request."""
    client = _make_dplb_client(
        num_engines=2, token_aware=True, prefill_tokens_per_request=1000
    )
    # Engine 0 runs three requests; engine 1 runs one with 5000 tokens pending.
    # Scores: engine 0 = 3, engine 1 = 1 + 5.
    client.lb_engines = [[0, 3, 0.0, 0], [0, 1, 0.0, 5000]]
    chosen = client.get_core_engine_for_request(make_request(SamplingParams()))
    assert chosen == client.core_engines[0]

    # Fewer pending tokens make engine 1 cheaper again: 1 + 1 < 3.
    client.lb_engines = [[0, 3, 0.0, 0], [0, 1, 0.0, 1000]]
    chosen = client.get_core_engine_for_request(make_request(SamplingParams()))
    assert chosen == client.core_engines[1]


def test_dplb_token_aware_caps_the_pending_prefill_weight():
    """An engine already prefilling several requests' worth of tokens is just
    busy: weighing its whole backlog would leave it unroutable for the length
    of that prefill while the other engines pile up."""
    client = _make_dplb_client(
        num_engines=2, token_aware=True, prefill_tokens_per_request=1000
    )
    # Engine 0 runs one request with a 100-request backlog, engine 1 six
    # requests with none. The backlog counts as four requests, so 1 + 4 < 6
    # and engine 0 wins; uncapped it would score 101 and lose.
    client.lb_engines = [[0, 1, 0.0, 100_000], [0, 6, 0.0, 0]]
    chosen = client.get_core_engine_for_request(make_request(SamplingParams()))
    assert chosen == client.core_engines[0]

    # Past the cap the backlog stops mattering: equal scores again.
    client.lb_engines = [[0, 4, 0.0, 100_000], [0, 8, 0.0, 0]]
    client.eng_start_index = 0
    assert (
        client.get_core_engine_for_request(make_request(SamplingParams()))
        == client.core_engines[0]
    )


def test_dplb_token_aware_max_pending_requests_is_configurable():
    """The pending cap is a knob: raising it lets a long backlog weigh more,
    and 0 removes it. With 1000 tokens per request, engine 0 runs one request
    with a 100-request backlog and engine 1 runs ten requests."""

    def choose(cap: float):
        client = _make_dplb_client(
            num_engines=2, token_aware=True, prefill_tokens_per_request=1000
        )
        client.lb_max_pending_requests = cap
        client.lb_engines = [[0, 1, 0.0, 100_000], [0, 10, 0.0, 0]]
        return client.get_core_engine_for_request(make_request(SamplingParams()))

    # Capped at four: 1 + 4 < 10, engine 0 wins.
    assert choose(4.0) == bytes([0, 0])
    # Capped at sixteen: 1 + 16 > 10, engine 1 wins.
    assert choose(16.0) == bytes([1, 0])
    # Uncapped: 1 + 100 > 10, engine 1 wins.
    assert choose(0.0) == bytes([1, 0])


def test_dplb_token_aware_uses_the_engine_reported_remainder():
    """The engine reports the prefill tokens it still has to compute, so a
    request served from cache does not count against the engine it lands on;
    the client keeps no bookkeeping of its own to fall out of sync."""
    client = _make_dplb_client(num_engines=2, token_aware=True)
    # Engine 0 reports no unfinished prefill: it prefilled from cache.
    client.lb_engines = [[0, 1, 0.0, 0], [0, 1, 0.0, 0]]
    request = make_request(SamplingParams(max_tokens=4), [1] * 3000)
    chosen = client.get_core_engine_for_request(request)
    # Equal scores: the scan start decides, and nothing about this request's
    # own length is charged to either engine.
    assert chosen == client.core_engines[0]
    assert not hasattr(client, "engine_pending_prefill_tokens")

    # A snapshot from before the stat existed still routes.
    client.lb_engines = [[0, 1, 0.0], [0, 0, 0.0]]
    assert (
        client.get_core_engine_for_request(
            make_request(SamplingParams(max_tokens=4), [1] * 10)
        )
        == client.core_engines[1]
    )


def test_dplb_token_aware_prices_the_backlog_in_budget_steps():
    """With a prefill step time budget, the engine reports its backlog in
    modelled ms and it is measured in steps of that budget: ten tokens left of
    a long-context prompt can cost a whole step, while the token count reads as
    nearly free."""
    client = _make_dplb_client(num_engines=2, token_aware=True)
    client.lb_step_budget_ms = 600.0
    # Engine 0 needs one more step of prefill (600 ms) and runs three
    # requests; engine 1 runs four requests with nothing pending. Priced in
    # steps: 3 + 1 == 4 ties with 4, and the rotating scan start decides.
    client.lb_engines = [[0, 3, 0.0, 10, 600.0], [0, 4, 0.0, 0, 0.0]]
    client.eng_start_index = 1
    chosen = client.get_core_engine_for_request(make_request(SamplingParams()))
    assert chosen == client.core_engines[1]

    # The same snapshot without a budget prices the ten tokens as nothing:
    # engine 0 scores 3 against 4 and wins.
    client.lb_step_budget_ms = 0.0
    client.req_pending_prefill = {}
    client.lb_snapshot_seq = 0
    client.engine_pending_tokens = Counter()
    client.engine_pending_ms = Counter()
    client.lb_engines = [[0, 3, 0.0, 10, 600.0], [0, 4, 0.0, 0, 0.0]]
    client.eng_start_index = 1
    chosen = client.get_core_engine_for_request(make_request(SamplingParams()))
    assert chosen == client.core_engines[0]

    # Three steps of pending work behind a single request lose to two requests.
    client.lb_step_budget_ms = 600.0
    client.lb_engines = [[0, 1, 0.0, 10, 1800.0], [0, 2, 0.0, 0, 0.0]]
    client.eng_start_index = 0
    chosen = client.get_core_engine_for_request(make_request(SamplingParams()))
    assert chosen == client.core_engines[1]


def test_dplb_without_token_aware_ignores_the_remainder():
    client = _make_dplb_client(num_engines=2, token_aware=False)
    client.lb_engines = [[0, 1, 0.0, 8000], [0, 1, 0.0, 0]]
    chosen = client.get_core_engine_for_request(
        make_request(SamplingParams(max_tokens=4), [1] * 300)
    )
    # Ties break on the rotating scan start, whatever the prefills hold.
    assert chosen == client.core_engines[0]


@pytest.mark.parametrize("final_sent", [False, True])
def test_dplb_streaming_session_abort_goes_to_all_engines(final_sent: bool):
    """A streaming-input chunk in flight when its session finished may
    re-create it on any engine, so an open session's abort reaches every
    engine. Other aborts go only to the routed engine."""
    client = _make_dplb_client(num_engines=3)
    client.resources = SimpleNamespace(engine_dead=False)
    sent: dict[bytes, list[str]] = {}

    async def abort_requests(request_ids, engine):
        sent[engine] = request_ids

    client._abort_requests = abort_requests  # type: ignore[method-assign]

    chunk = make_request(SamplingParams(max_tokens=1))
    chunk.resumable = True
    client.get_core_engine_for_request(chunk)
    if final_sent:
        chunk.resumable = False
        client.get_core_engine_for_request(chunk)
    # The engine finished the session, dropping its routing entry.
    outputs = EngineCoreOutputs(finished_requests={chunk.request_id})
    asyncio.run(DPLBAsyncMPClient.process_engine_outputs(client, outputs))
    client.reqs_in_flight["live"] = client.core_engines[1]

    asyncio.run(client.abort_requests_async([chunk.request_id, "live"]))

    if final_sent:
        expected = {client.core_engines[1]: ["live"]}
    else:
        expected = {engine: [chunk.request_id] for engine in client.core_engines}
        expected[client.core_engines[1]].append("live")
    assert sent == expected
    assert not client.streaming_reqs


@pytest.mark.parametrize(
    ("effective_size", "other_size"),
    [(None, None), (4224, 4224), (4224, 1056), (4224, None)],
)
def test_apply_ready_response_syncs_engine_metadata(effective_size, other_size):
    import msgspec

    client = object.__new__(MPClient)
    client._effective_attention_block_sizes = set()
    client._kv_cache_groups = []
    client.vllm_config = SimpleNamespace(
        cache_config=SimpleNamespace(block_size=16, num_gpu_blocks=0),
        model_config=SimpleNamespace(max_model_len=8192),
        parallel_config=SimpleNamespace(_coord_store_port=0),
    )
    client.stats_update_address = None
    client.coordinator_input_address = None
    client.coordinator_output_address = None
    groups = [
        KVCacheGroupMetadata(group_idx=0, kind="full_attention", block_size=4224),
        KVCacheGroupMetadata(
            group_idx=1, kind="sliding_window", block_size=1056, sliding_window=4096
        ),
    ]

    payload = msgspec.msgpack.encode(
        EngineCoreReadyResponse(
            max_model_len=8192,
            num_gpu_blocks=100,
            block_size=1056,
            dp_stats_address=None,
            dtype="bfloat16",
            vllm_version="test",
            world_size=1,
            data_parallel_size=1,
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            decode_context_parallel_size=1,
            data_parallel_rank=0,
            max_num_seqs=256,
            max_num_batched_tokens=8192,
            instance_id="test-instance",
            supports_lora=False,
            max_loras=0,
            coord_store_port=1234,
            coordinator_input_address="tcp://127.0.0.1:1235",
            coordinator_output_address="tcp://127.0.0.1:1236",
            kv_cache_groups=groups,
        )
    )
    fields = msgspec.msgpack.decode(payload)
    if effective_size is None:
        del fields["effective_attention_block_size"]
    else:
        fields["effective_attention_block_size"] = effective_size
    client._apply_ready_response(msgspec.msgpack.encode(fields))
    assert client.vllm_config.cache_config.block_size == 1056
    assert client.get_kv_cache_group_metadata() == groups
    cache_config = client.vllm_config.cache_config
    assert cache_config.effective_attention_block_size == effective_size

    fields["effective_attention_block_size"] = other_size
    client._apply_ready_response(msgspec.msgpack.encode(fields))
    assert cache_config.effective_attention_block_size == (
        effective_size if effective_size == other_size else None
    )

    client._apply_ready_response(b"")
    assert cache_config.effective_attention_block_size is None
    assert client.vllm_config.parallel_config._coord_store_port == 1234
    assert client.coordinator_input_address == "tcp://127.0.0.1:1235"
    assert client.coordinator_output_address == "tcp://127.0.0.1:1236"

    # DP engines must agree on the group layout.
    fields["kv_cache_groups"] = fields["kv_cache_groups"][:1]
    with pytest.raises(AssertionError, match="different KV cache groups"):
        client._apply_ready_response(msgspec.msgpack.encode(fields))


def test_apply_ready_response_syncs_mamba_block_size():
    import msgspec

    client = object.__new__(MPClient)
    client._effective_attention_block_sizes = set()
    client.vllm_config = SimpleNamespace(
        cache_config=SimpleNamespace(block_size=16, num_gpu_blocks=0),
        model_config=SimpleNamespace(max_model_len=8192),
        parallel_config=SimpleNamespace(_coord_store_port=0),
    )
    client.stats_update_address = None

    payload = msgspec.msgpack.encode(
        EngineCoreReadyResponse(
            max_model_len=8192,
            num_gpu_blocks=100,
            block_size=1056,
            dp_stats_address=None,
            dtype="bfloat16",
            vllm_version="test",
            world_size=1,
            data_parallel_size=1,
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            decode_context_parallel_size=1,
            data_parallel_rank=0,
            max_num_seqs=256,
            max_num_batched_tokens=8192,
            instance_id="test-instance",
            supports_lora=False,
            max_loras=0,
            mamba_block_size=1056,
        )
    )
    client._apply_ready_response(payload)
    assert client.vllm_config.cache_config.mamba_block_size == 1056


def loop_until_done(client: EngineCoreClient, outputs: dict):
    while True:
        engine_core_outputs = client.get_output().outputs

        if len(engine_core_outputs) == 0:
            continue

        all_finished = True
        for out in engine_core_outputs:
            outputs[out.request_id].append(out)
            if not out.finished:
                all_finished = False

        if all_finished:
            break


async def loop_until_done_async(client: EngineCoreClient, outputs: dict):
    while True:
        engine_core_outputs = (await client.get_output_async()).outputs

        if len(engine_core_outputs) == 0:
            continue

        all_finished = True
        for out in engine_core_outputs:
            outputs[out.request_id].append(out)
            if not out.finished:
                all_finished = False

        if all_finished:
            break


async def loop_until_fully_done_async(client: EngineCoreClient, outputs: dict):
    while True:
        engine_core_outputs = (await client.get_output_async()).outputs

        if len(engine_core_outputs) == 0:
            continue

        # Add outputs to the dict
        for out in engine_core_outputs:
            outputs[out.request_id].append(out)

        # Check if all request IDs in outputs have finished
        if all(outs and outs[-1].finished for outs in outputs.values()):
            break

        await asyncio.sleep(0.1)


# Dummy utility function to monkey-patch into engine core.
def echo(self, msg: str, err_msg: str | None = None, sleep: float | None = None) -> str:
    print(f"echo util function called: {msg}, {err_msg}")
    if sleep is not None:
        time.sleep(sleep)
    if err_msg is not None:
        raise ValueError(err_msg)
    return msg


@dataclass(slots=True)
class TestMessage:
    """Test dataclass for verifying custom type serialization."""

    message: str


# Dummy utility function to monkey-patch into engine core.
def echo_dc(
    self,
    msg: str,
    return_list: bool = False,
) -> TestMessage | list[TestMessage]:
    print(f"echo dc util function called: {msg}")
    val = None if msg is None else TestMessage(msg)
    # Return dataclass to verify support for returning custom types
    # (for which there is special handling to make it work with msgspec).
    return [val for _ in range(3)] if return_list else val


# Dummy utility function to test dict serialization with custom types.
def echo_dc_dict(
    self,
    msg: str,
    return_dict: bool = False,
) -> TestMessage | dict[str, TestMessage]:
    print(f"echo dc dict util function called: {msg}")
    val = None if msg is None else TestMessage(msg)
    # Return dict of dataclasses to verify support for returning dicts
    # with custom value types.
    if return_dict:
        return {"key1": val, "key2": val, "key3": val}
    else:
        return val


# Dummy utility function to test nested structures with custom types.
def echo_dc_nested(
    self,
    msg: str,
    structure_type: str = "list_of_dicts",
) -> Any:
    print(f"echo dc nested util function called: {msg}, structure: {structure_type}")
    val = None if msg is None else TestMessage(msg)

    structures = {
        "list_of_dicts": [{"a": val, "b": val}, {"c": val, "d": val}],
        "dict_of_lists": {"list1": [val, val], "list2": [val, val]},
        "deep_nested": {"outer": [{"inner": [val, val]}, {"inner": [val]}]},
    }
    return structures.get(structure_type, val)


def future_echo(self, value: Any, num_wait_loops: int = 2) -> Future:
    """Utility that returns a Future completed once the engine is idle
    (tests deferred utility path).
    """
    future: Future = Future()

    def idle(engine: EngineCore):
        future.set_result(value)

    self._idle_state_callbacks.append(idle)
    return future


# --- Fixtures for subprocess patching ---
# These create sitecustomize.py files that patch EngineCore in spawned
# subprocesses. This is necessary because ROCm requires 'spawn' multiprocessing
# start method, which creates fresh Python interpreters that don't inherit
# monkey-patches from the parent process.


@pytest.fixture
def subprocess_echo_patch(monkeypatch, tmp_path):
    """Create sitecustomize.py so spawned subprocesses have echo method.

    This is needed because ROCm uses 'spawn' multiprocessing start method,
    which creates a fresh Python interpreter that doesn't inherit monkey-patches.
    By using sitecustomize.py, we ensure the patch is applied when Python starts.
    """
    sc = tmp_path / "sitecustomize.py"
    sc.write_text(
        "\n".join(
            [
                "import time",
                "from vllm.v1.engine.core import EngineCore",
                inspect.getsource(echo),
                "EngineCore.echo = echo",
            ]
        )
    )
    monkeypatch.setenv(
        "PYTHONPATH",
        os.pathsep.join(filter(None, [str(tmp_path), os.getenv("PYTHONPATH")])),
    )


@pytest.fixture
def subprocess_echo_dc_patch(monkeypatch, tmp_path):
    """Create sitecustomize.py so spawned subprocesses have echo_dc method."""
    sc = tmp_path / "sitecustomize.py"
    sc.write_text(
        "\n".join(
            [
                "from dataclasses import dataclass",
                "",
                inspect.getsource(TestMessage),
                f"TestMessage.__module__ = '{TEST_MODULE}'",
                "",
                "from vllm.v1.engine.core import EngineCore",
                inspect.getsource(echo_dc),
                "EngineCore.echo_dc = echo_dc",
            ]
        )
    )
    monkeypatch.setenv(
        "PYTHONPATH",
        os.pathsep.join(filter(None, [str(tmp_path), os.getenv("PYTHONPATH")])),
    )


@pytest.fixture
def subprocess_echo_dc_dict_patch(monkeypatch, tmp_path):
    """Create sitecustomize.py so spawned subprocesses have echo_dc_dict method."""
    sc = tmp_path / "sitecustomize.py"
    sc.write_text(
        "\n".join(
            [
                "from dataclasses import dataclass",
                "",
                inspect.getsource(TestMessage),
                f"TestMessage.__module__ = '{TEST_MODULE}'",
                "",
                "from vllm.v1.engine.core import EngineCore",
                inspect.getsource(echo_dc_dict),
                "EngineCore.echo_dc_dict = echo_dc_dict",
            ]
        )
    )
    monkeypatch.setenv(
        "PYTHONPATH",
        os.pathsep.join(filter(None, [str(tmp_path), os.getenv("PYTHONPATH")])),
    )


@pytest.fixture
def subprocess_echo_dc_nested_patch(monkeypatch, tmp_path):
    """Create sitecustomize.py so spawned subprocesses have echo_dc_nested method."""
    sc = tmp_path / "sitecustomize.py"
    sc.write_text(
        "\n".join(
            [
                "from dataclasses import dataclass",
                "from typing import Any",
                "",
                inspect.getsource(TestMessage),
                f"TestMessage.__module__ = '{TEST_MODULE}'",
                "",
                "from vllm.v1.engine.core import EngineCore",
                inspect.getsource(echo_dc_nested),
                "EngineCore.echo_dc_nested = echo_dc_nested",
            ]
        )
    )
    monkeypatch.setenv(
        "PYTHONPATH",
        os.pathsep.join(filter(None, [str(tmp_path), os.getenv("PYTHONPATH")])),
    )


@pytest.fixture
def subprocess_future_echo_patch(monkeypatch, tmp_path):
    """Create sitecustomize.py so spawned subprocesses have future_echo method."""
    sc = tmp_path / "sitecustomize.py"
    sc.write_text(
        "\n".join(
            [
                "from concurrent.futures import Future",
                "from typing import Any",
                "",
                "from vllm.v1.engine.core import EngineCore",
                inspect.getsource(future_echo),
                "EngineCore.future_echo = future_echo",
            ]
        )
    )
    monkeypatch.setenv(
        "PYTHONPATH",
        os.pathsep.join(filter(None, [str(tmp_path), os.getenv("PYTHONPATH")])),
    )


@create_new_process_for_each_test()
@pytest.mark.parametrize("multiprocessing_mode", [True, False])
def test_engine_core_client(
    monkeypatch: pytest.MonkeyPatch,
    multiprocessing_mode: bool,
    subprocess_echo_patch,
):
    with monkeypatch.context() as m:
        # Monkey-patch core engine utility function to test.
        m.setattr(EngineCore, "echo", echo, raising=False)

        engine_args = EngineArgs(model=MODEL_NAME, enforce_eager=True)
        vllm_config = engine_args.create_engine_config(UsageContext.UNKNOWN_CONTEXT)
        executor_class = Executor.get_class(vllm_config)

        with set_default_torch_num_threads(1):
            client = EngineCoreClient.make_client(
                multiprocess_mode=multiprocessing_mode,
                asyncio_mode=False,
                vllm_config=vllm_config,
                executor_class=executor_class,
                collect_stats=False,
            )

        MAX_TOKENS = 20
        params = SamplingParams(max_tokens=MAX_TOKENS)
        """Normal Request Cycle."""
        requests = [make_request(params) for _ in range(10)]
        request_ids = [req.request_id for req in requests]

        # Add requests to the engine.
        for request in requests:
            client.add_request(request)
            time.sleep(0.01)

        outputs: dict[str, list] = {req_id: [] for req_id in request_ids}
        loop_until_done(client, outputs)

        for req_id in request_ids:
            assert len(outputs[req_id]) == MAX_TOKENS, (
                f"{outputs[req_id]=}, {MAX_TOKENS=}"
            )
        """Abort Request Cycle."""

        # Note: this code pathway will only work for multiprocessing
        # since we have to call get_output() explicitly

        # Add requests to the engine.
        for idx, request in enumerate(requests):
            client.add_request(request)
            time.sleep(0.01)
            if idx % 2 == 0:
                client.abort_requests([request.request_id])

        outputs = {req_id: [] for req_id in request_ids}
        loop_until_done(client, outputs)

        for idx, req_id in enumerate(request_ids):
            if idx % 2 == 0:
                assert len(outputs[req_id]) < MAX_TOKENS, (
                    f"{len(outputs[req_id])=}, {MAX_TOKENS=}"
                )
            else:
                assert len(outputs[req_id]) == MAX_TOKENS, (
                    f"{len(outputs[req_id])=}, {MAX_TOKENS=}"
                )
        """Abort after request is finished."""

        # Note: this code pathway will only work for multiprocessing
        # since we have to call get_output() explicitly

        request = requests[0]
        client.add_request(request)
        time.sleep(10.0)

        client.abort_requests([request.request_id])

        if multiprocessing_mode:
            """Utility method invocation"""

            core_client: SyncMPClient = client

            result = core_client.call_utility("echo", "testarg")
            assert result == "testarg"

            with pytest.raises(Exception) as e_info:
                core_client.call_utility("echo", None, "help!")

            assert str(e_info.value) == "Call to echo method failed: help!"


@pytest.mark.asyncio(loop_scope="function")
async def test_engine_core_client_asyncio(
    monkeypatch: pytest.MonkeyPatch,
    subprocess_echo_patch,
):
    with monkeypatch.context() as m:
        # Monkey-patch core engine utility function to test.
        m.setattr(EngineCore, "echo", echo, raising=False)

        engine_args = EngineArgs(model=MODEL_NAME, enforce_eager=True)
        vllm_config = engine_args.create_engine_config(
            usage_context=UsageContext.UNKNOWN_CONTEXT
        )
        executor_class = Executor.get_class(vllm_config)

        with set_default_torch_num_threads(1):
            client = EngineCoreClient.make_client(
                multiprocess_mode=True,
                asyncio_mode=True,
                vllm_config=vllm_config,
                executor_class=executor_class,
                collect_stats=True,
            )

        try:
            MAX_TOKENS = 20
            params = SamplingParams(max_tokens=MAX_TOKENS)
            """Normal Request Cycle."""

            requests = [make_request(params) for _ in range(10)]
            request_ids = [req.request_id for req in requests]

            # Add requests to the engine.
            for request in requests:
                await client.add_request_async(request)
                await asyncio.sleep(0.01)

            outputs: dict[str, list] = {req_id: [] for req_id in request_ids}
            await loop_until_done_async(client, outputs)

            for req_id in request_ids:
                assert len(outputs[req_id]) == MAX_TOKENS, (
                    f"{outputs[req_id]=}, {MAX_TOKENS=}"
                )
            """Abort Request Cycle."""

            # Add requests to the engine.
            for idx, request in enumerate(requests):
                await client.add_request_async(request)
                await asyncio.sleep(0.01)
                if idx % 2 == 0:
                    await client.abort_requests_async([request.request_id])

            outputs = {req_id: [] for req_id in request_ids}
            await loop_until_done_async(client, outputs)

            for idx, req_id in enumerate(request_ids):
                if idx % 2 == 0:
                    assert len(outputs[req_id]) < MAX_TOKENS, (
                        f"{len(outputs[req_id])=}, {MAX_TOKENS=}"
                    )
                else:
                    assert len(outputs[req_id]) == MAX_TOKENS, (
                        f"{len(outputs[req_id])=}, {MAX_TOKENS=}"
                    )
            """Utility method invocation"""

            core_client: AsyncMPClient = client

            result = await core_client.call_utility_async("echo", "testarg")
            assert result == "testarg"

            with pytest.raises(Exception) as e_info:
                await core_client.call_utility_async("echo", None, "help!")

            assert str(e_info.value) == "Call to echo method failed: help!"

            # Test that cancelling the utility call doesn't destabilize the
            # engine.
            util_task = asyncio.create_task(
                core_client.call_utility_async("echo", "testarg2", None, 0.5)
            )  # sleep for 0.5 sec
            await asyncio.sleep(0.05)
            cancelled = util_task.cancel()
            assert cancelled

            # Ensure client is still functional. The engine runs utility
            # methods in a single thread so this request won't be processed
            # until the cancelled sleeping one is complete.
            result = await asyncio.wait_for(
                core_client.call_utility_async("echo", "testarg3"), timeout=1.0
            )
            assert result == "testarg3"
        finally:
            client.shutdown()


@pytest.mark.asyncio(loop_scope="function")
async def test_engine_core_client_util_method_custom_return(
    monkeypatch: pytest.MonkeyPatch,
    subprocess_echo_dc_patch,
):
    with monkeypatch.context() as m:
        # Must set insecure serialization to allow returning custom types.
        m.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")

        # Monkey-patch core engine utility function to test.
        m.setattr(EngineCore, "echo_dc", echo_dc, raising=False)

        engine_args = EngineArgs(model=MODEL_NAME, enforce_eager=True)
        vllm_config = engine_args.create_engine_config(
            usage_context=UsageContext.UNKNOWN_CONTEXT
        )
        executor_class = Executor.get_class(vllm_config)

        with set_default_torch_num_threads(1):
            client = EngineCoreClient.make_client(
                multiprocess_mode=True,
                asyncio_mode=True,
                vllm_config=vllm_config,
                executor_class=executor_class,
                collect_stats=True,
            )

        try:
            # Test utility method returning custom / non-native data type.
            core_client: AsyncMPClient = client

            result = await core_client.call_utility_async("echo_dc", "testarg2", False)
            assert isinstance(result, TestMessage) and result.message == "testarg2"
            result = await core_client.call_utility_async("echo_dc", "testarg2", True)
            assert isinstance(result, list) and all(
                isinstance(r, TestMessage) and r.message == "testarg2" for r in result
            )

            # Test returning None and list of Nones
            result = await core_client.call_utility_async("echo_dc", None, False)
            assert result is None
            result = await core_client.call_utility_async("echo_dc", None, True)
            assert isinstance(result, list) and all(r is None for r in result)

        finally:
            client.shutdown()


@pytest.mark.asyncio(loop_scope="function")
async def test_engine_core_client_util_method_custom_dict_return(
    monkeypatch: pytest.MonkeyPatch,
    subprocess_echo_dc_dict_patch,
):
    with monkeypatch.context() as m:
        # Must set insecure serialization to allow returning custom types.
        m.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")

        # Monkey-patch core engine utility function to test.
        m.setattr(EngineCore, "echo_dc_dict", echo_dc_dict, raising=False)

        engine_args = EngineArgs(model=MODEL_NAME, enforce_eager=True)
        vllm_config = engine_args.create_engine_config(
            usage_context=UsageContext.UNKNOWN_CONTEXT
        )
        executor_class = Executor.get_class(vllm_config)

        with set_default_torch_num_threads(1):
            client = EngineCoreClient.make_client(
                multiprocess_mode=True,
                asyncio_mode=True,
                vllm_config=vllm_config,
                executor_class=executor_class,
                collect_stats=True,
            )

        try:
            # Test utility method returning custom / non-native data type.
            core_client: AsyncMPClient = client

            # Test single object return
            result = await core_client.call_utility_async(
                "echo_dc_dict", "testarg3", False
            )
            assert isinstance(result, TestMessage) and result.message == "testarg3"

            # Test dict return with custom value types
            result = await core_client.call_utility_async(
                "echo_dc_dict", "testarg3", True
            )
            assert isinstance(result, dict) and len(result) == 3
            for key, val in result.items():
                assert key in ["key1", "key2", "key3"]
                assert isinstance(val, TestMessage) and val.message == "testarg3"

            # Test returning dict with None values
            result = await core_client.call_utility_async("echo_dc_dict", None, True)
            assert isinstance(result, dict) and len(result) == 3
            for key, val in result.items():
                assert key in ["key1", "key2", "key3"]
                assert val is None

        finally:
            client.shutdown()


@pytest.mark.asyncio(loop_scope="function")
async def test_engine_core_client_util_method_nested_structures(
    monkeypatch: pytest.MonkeyPatch,
    subprocess_echo_dc_nested_patch,
):
    with monkeypatch.context() as m:
        # Must set insecure serialization to allow returning custom types.
        m.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")

        # Monkey-patch core engine utility function to test.
        m.setattr(EngineCore, "echo_dc_nested", echo_dc_nested, raising=False)

        engine_args = EngineArgs(model=MODEL_NAME, enforce_eager=True)
        vllm_config = engine_args.create_engine_config(
            usage_context=UsageContext.UNKNOWN_CONTEXT
        )
        executor_class = Executor.get_class(vllm_config)

        with set_default_torch_num_threads(1):
            client = EngineCoreClient.make_client(
                multiprocess_mode=True,
                asyncio_mode=True,
                vllm_config=vllm_config,
                executor_class=executor_class,
                collect_stats=True,
            )

        try:
            core_client: AsyncMPClient = client

            # Test list of dicts: [{"a": val, "b": val}, {"c": val, "d": val}]
            result = await core_client.call_utility_async(
                "echo_dc_nested", "nested1", "list_of_dicts"
            )
            assert isinstance(result, list) and len(result) == 2
            for i, item in enumerate(result):
                assert isinstance(item, dict)
                if i == 0:
                    assert "a" in item and "b" in item
                    assert (
                        isinstance(item["a"], TestMessage)
                        and item["a"].message == "nested1"
                    )
                    assert (
                        isinstance(item["b"], TestMessage)
                        and item["b"].message == "nested1"
                    )
                else:
                    assert "c" in item and "d" in item
                    assert (
                        isinstance(item["c"], TestMessage)
                        and item["c"].message == "nested1"
                    )
                    assert (
                        isinstance(item["d"], TestMessage)
                        and item["d"].message == "nested1"
                    )

            # Test dict of lists: {"list1": [val, val], "list2": [val, val]}
            result = await core_client.call_utility_async(
                "echo_dc_nested", "nested2", "dict_of_lists"
            )
            assert isinstance(result, dict) and len(result) == 2
            assert "list1" in result and "list2" in result
            for lst in result.values():
                assert isinstance(lst, list) and len(lst) == 2
                for item in lst:
                    assert isinstance(item, TestMessage) and item.message == "nested2"

            # Test deeply nested: {"outer": [{"inner": [val, val]},
            # {"inner": [val]}]}
            result = await core_client.call_utility_async(
                "echo_dc_nested", "nested3", "deep_nested"
            )
            assert isinstance(result, dict) and "outer" in result
            outer_list = result["outer"]
            assert isinstance(outer_list, list) and len(outer_list) == 2

            # First dict in outer list should have "inner" with 2 items
            inner_dict1 = outer_list[0]
            assert isinstance(inner_dict1, dict) and "inner" in inner_dict1
            inner_list1 = inner_dict1["inner"]
            assert isinstance(inner_list1, list) and len(inner_list1) == 2
            for item in inner_list1:
                assert isinstance(item, TestMessage) and item.message == "nested3"

            # Second dict in outer list should have "inner" with 1 item
            inner_dict2 = outer_list[1]
            assert isinstance(inner_dict2, dict) and "inner" in inner_dict2
            inner_list2 = inner_dict2["inner"]
            assert isinstance(inner_list2, list) and len(inner_list2) == 1
            assert (
                isinstance(inner_list2[0], TestMessage)
                and inner_list2[0].message == "nested3"
            )

            # Test with None values in nested structures
            result = await core_client.call_utility_async(
                "echo_dc_nested", None, "list_of_dicts"
            )
            assert isinstance(result, list) and len(result) == 2
            for item in result:
                assert isinstance(item, dict)
                for val in item.values():
                    assert val is None

        finally:
            client.shutdown()


@pytest.mark.asyncio(loop_scope="function")
async def test_engine_core_client_future_utility_async(
    monkeypatch: pytest.MonkeyPatch,
    subprocess_future_echo_patch,
):
    """Test that a utility returning a Future completes when the future is done
    (engine uses add_done_callback).
    """
    with monkeypatch.context() as m:
        m.setattr(EngineCore, "future_echo", future_echo, raising=False)

        engine_args = EngineArgs(model=MODEL_NAME, enforce_eager=True)
        vllm_config = engine_args.create_engine_config(
            usage_context=UsageContext.UNKNOWN_CONTEXT
        )
        executor_class = Executor.get_class(vllm_config)

        with set_default_torch_num_threads(1):
            client = EngineCoreClient.make_client(
                multiprocess_mode=True,
                asyncio_mode=True,
                vllm_config=vllm_config,
                executor_class=executor_class,
                collect_stats=True,
            )

        try:
            core_client: AsyncMPClient = client

            # Completes after 2 engine steps (num_wait_loops=2)
            result = await core_client.call_utility_async(
                "future_echo", "future_result", 2
            )
            assert result == "future_result"

            # None is a valid result (num_wait_loops=0 → completes on first step)
            result = await core_client.call_utility_async("future_echo", None, 0)
            assert result is None
        finally:
            client.shutdown()


@pytest.mark.parametrize(
    "model_name,num_groups",
    [
        ("meta-llama/Llama-3.2-1B-Instruct", 1),
        ("google/gemma-3-1b-it", 7),
    ],
)
@pytest.mark.parametrize(
    "multiprocessing_mode,publisher_config",
    [(True, "tcp"), (False, "inproc")],
    indirect=["publisher_config"],
)
def test_kv_cache_events(
    multiprocessing_mode: bool,
    publisher_config,
    model_name: str,
    num_groups: int,
):
    block_size = 16
    num_blocks = 2

    engine_args = EngineArgs(
        model=model_name,
        enforce_eager=True,
        enable_prefix_caching=True,
        prefix_cache_retention_interval=None,
        block_size=block_size,
    )
    engine_args.kv_events_config = publisher_config

    vllm_config = engine_args.create_engine_config(UsageContext.UNKNOWN_CONTEXT)

    executor_class = Executor.get_class(vllm_config)
    with set_default_torch_num_threads(1):
        client = EngineCoreClient.make_client(
            multiprocess_mode=multiprocessing_mode,
            asyncio_mode=False,
            vllm_config=vllm_config,
            executor_class=executor_class,
            collect_stats=False,
        )
    endpoint = publisher_config.endpoint.replace("*", "127.0.0.1")
    subscriber = MockSubscriber(
        endpoint, topic=publisher_config.topic, decode_type=KVEventBatch
    )

    try:
        custom_tokens = list(range(num_blocks * block_size))
        sampling_params = SamplingParams(max_tokens=1)
        request = make_request(sampling_params, custom_tokens)
        client.add_request(request)

        outputs: dict[str, list] = {request.request_id: []}
        loop_until_done(client, outputs)

        result = subscriber.receive_one(timeout=1000)
        assert result is not None, "No message received"

        seq, received = result
        assert seq == 0, "Sequence number mismatch"
        assert len(received.events) == num_groups, (
            f"Expected {num_groups} BlockStored event(s), got {len(received.events)}"
        )

        for index, event in enumerate(received.events):
            assert isinstance(event, BlockStored), "We should have a BlockStored event"
            assert len(event.block_hashes) == num_blocks, (
                "We should have a BlockStored event with 2 block_hashes"
            )
            assert event.block_size == block_size, (
                "Block size should be the same as the block size"
            )
            assert event.parent_block_hash is None, "Parent block hash should be None"
            assert event.lora_id is None, "Lora id should be None"
            assert event.lora_name is None, "Lora name should be None"
            assert len(event.token_ids) == num_blocks * block_size, (
                "Token ids should be the same as the custom tokens"
            )
            assert event.token_ids == custom_tokens, (
                "Token ids should be the same as the custom tokens"
            )
            assert event.group_idx == index
    finally:
        client.shutdown()
        subscriber.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "multiprocessing_mode,publisher_config",
    [(True, "tcp")],
    indirect=["publisher_config"],
)
@multi_gpu_test(num_gpus=4)
async def test_kv_cache_events_dp(
    multiprocessing_mode: bool,
    publisher_config,
):
    block_size = 16
    num_blocks = 2
    dp_size = 2
    tp_size = 2

    engine_args = EngineArgs(
        model=MODEL_NAME,
        enforce_eager=True,
        enable_prefix_caching=True,
        data_parallel_size=dp_size,
        tensor_parallel_size=tp_size,
        block_size=block_size,
    )
    engine_args.kv_events_config = publisher_config

    vllm_config = engine_args.create_engine_config(UsageContext.UNKNOWN_CONTEXT)

    executor_class = Executor.get_class(vllm_config)
    with set_default_torch_num_threads(1):
        client = EngineCoreClient.make_client(
            multiprocess_mode=multiprocessing_mode,
            asyncio_mode=True,
            vllm_config=vllm_config,
            executor_class=executor_class,
            collect_stats=False,
        )
    await asyncio.sleep(1)

    # Build endpoints for all DP ranks
    base_endpoint = publisher_config.endpoint.replace("*", "127.0.0.1")
    endpoints = []
    for i in range(dp_size):
        offset_endpoint = ZmqEventPublisher.offset_endpoint_port(base_endpoint, i)
        endpoints.append(offset_endpoint)

    subscriber = MockSubscriber(
        endpoints, topic=publisher_config.topic, decode_type=KVEventBatch
    )

    try:
        custom_tokens = list(range(num_blocks * block_size))
        sampling_params = SamplingParams(max_tokens=1)
        all_request_ids = []

        # Create and add 25 requests
        # NOTE: attempts to force routing to both dp groups but can be flaky
        for _ in range(25):
            await asyncio.sleep(0.01)
            request = make_request(sampling_params, custom_tokens)
            await client.add_request_async(request)
            all_request_ids.append(request.request_id)

        await asyncio.sleep(0.1)

        # Initialize outputs dict for all requests
        outputs: dict[str, list] = {req_id: [] for req_id in all_request_ids}

        print("processing requests...")
        await asyncio.wait_for(
            loop_until_fully_done_async(client, outputs), timeout=20.0
        )

        # Receive from subscriber until no more messages
        print("collecting results...")
        results = []
        while True:
            result = subscriber.receive_one(timeout=1)
            print(result)
            if result is None:
                break
            results.append(result)

        # Collect all events and data_parallel_ranks from all results
        all_dp_ranks = [received.data_parallel_rank for (_, received) in results]
        unique_dps = set(all_dp_ranks)
        assert len(unique_dps) == 2, (
            f"Expected 2 unique data_parallel_ranks, got {len(unique_dps)}"
        )

    finally:
        client.shutdown()
        subscriber.close()


@pytest.mark.timeout(20)
def test_startup_failure(monkeypatch: pytest.MonkeyPatch):
    with monkeypatch.context() as m, pytest.raises(Exception) as e_info:
        # Monkey-patch to extract core process pid while it's starting.
        core_proc_pid = [None]
        cepm_ctor = CoreEngineProcManager.__init__

        def patched_cepm_ctor(self: CoreEngineProcManager, *args, **kwargs):
            cepm_ctor(self, *args, **kwargs)
            core_proc_pid[0] = self.processes[0].pid

        m.setattr(CoreEngineProcManager, "__init__", patched_cepm_ctor)

        t = time.time()
        engine_args = EngineArgs(model=MODEL_NAME)
        vllm_config = engine_args.create_engine_config(
            usage_context=UsageContext.UNKNOWN_CONTEXT
        )
        executor_class = Executor.get_class(vllm_config)
        print(f"VllmConfig creation took {time.time() - t:.2f} seconds.")

        # Start another thread to wait for engine core process to start
        # and kill it - simulate fatal uncaught process exit.

        def kill_first_child():
            while (child_pid := core_proc_pid[0]) is None:
                time.sleep(0.5)
            print(f"Killing child core process {child_pid}")
            assert isinstance(child_pid, int)
            os.kill(child_pid, signal.SIGKILL)

        Thread(target=kill_first_child, daemon=True).start()

        _core_client = EngineCoreClient.make_client(
            multiprocess_mode=True,
            asyncio_mode=True,
            vllm_config=vllm_config,
            executor_class=executor_class,
            collect_stats=True,
        )

    assert "Engine core initialization failed" in str(e_info.value)


@create_new_process_for_each_test()
def test_engine_core_proc_instantiation_cuda_empty(monkeypatch: pytest.MonkeyPatch):
    """Test that EngineCoreProc can be instantiated when CUDA_VISIBLE_DEVICES
    is empty. This ensures the engine frontend does not need access to GPUs.
    """
    from vllm.v1.engine.core import EngineCoreProc
    from vllm.v1.executor.abstract import Executor

    # Create a simple mock executor instead of a complex custom class
    mock_executor_class = MagicMock(spec=Executor)

    def create_mock_executor(vllm_config):
        mock_executor = MagicMock()

        # Only implement the methods that are actually called during init
        from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
        from vllm.v1.kv_cache_interface import AttentionSpec

        mock_layer = FullAttentionManager.layer_config(
            AttentionSpec(
                block_size=16, num_kv_heads=1, head_size=64, dtype=torch.float16
            )
        )

        mock_executor.get_kv_cache_layer_configs.return_value = [
            {"default": mock_layer}
        ]
        mock_executor.get_supported_kv_cache_layouts.return_value = [["LBNHC"]]
        mock_executor.determine_available_memory.return_value = [1024 * 1024 * 1024]
        mock_executor.initialize_from_config.return_value = None
        mock_executor.supports_draft_weight_updates.return_value = False
        mock_executor.supported_tasks = ("generate",)

        return mock_executor

    mock_executor_class.side_effect = create_mock_executor

    with monkeypatch.context() as m:
        m.setenv(current_platform.device_control_env_var, "")  # No CUDA devices

        from vllm.v1.engine.utils import EngineZmqAddresses

        def mock_startup_handshake(
            self, handshake_socket, local_client, headless, parallel_config
        ):
            return EngineZmqAddresses(
                inputs=["tcp://127.0.0.1:5555"],
                outputs=["tcp://127.0.0.1:5556"],
                coordinator_input=None,
                coordinator_output=None,
            )

        # Background processes are not important here
        m.setattr(EngineCoreProc, "startup_handshake", mock_startup_handshake)

        vllm_config = EngineArgs(
            model="deepseek-ai/DeepSeek-V2-Lite"
        ).create_engine_config()
        engine_core_proc = EngineCoreProc(
            vllm_config=vllm_config,
            local_client=True,
            handshake_address="tcp://127.0.0.1:12345",
            executor_class=mock_executor_class,
            collect_stats=False,
            engine_index=0,
        )

        engine_core_proc.shutdown()


def _ready_response_with_weight_transfer(weight_transfer_config):
    """Build a ready response against a mock executor."""
    from vllm.v1.engine.core import EngineCoreProc

    executor = MagicMock()
    executor.supports_draft_weight_updates.return_value = True

    proc = MagicMock()
    proc.model_executor = executor
    proc.vllm_config = MagicMock()
    proc.vllm_config.weight_transfer_config = weight_transfer_config
    proc.vllm_config.lora_config = None
    proc.vllm_config.model_config.enable_sleep_mode = False
    proc.scheduler = MagicMock()

    response = EngineCoreProc._make_ready_response(proc)
    return response, executor


def test_ready_response_skips_draft_rpc_without_weight_transfer():
    """No weight-transfer config: the executor must not be consulted."""
    response, executor = _ready_response_with_weight_transfer(None)

    executor.supports_draft_weight_updates.assert_not_called()
    assert response.supports_draft_weight_updates is False


def test_ready_response_queries_executor_with_weight_transfer():
    """Weight transfer configured: the executor is still consulted."""
    weight_transfer_config = MagicMock()
    weight_transfer_config.backend = "nixl"

    response, executor = _ready_response_with_weight_transfer(weight_transfer_config)

    executor.supports_draft_weight_updates.assert_called_once()
    assert response.supports_draft_weight_updates is True


def test_apply_ready_response_retains_kv_event_sources():
    """Each engine's resolved publisher config is kept by DP rank; engines
    without KV events contribute nothing."""
    import msgspec

    from vllm.config.kv_events import KVEventsConfig

    client = object.__new__(MPClient)
    client._effective_attention_block_sizes = set()
    client._kv_event_sources = {}
    client.vllm_config = SimpleNamespace(
        cache_config=SimpleNamespace(block_size=16, num_gpu_blocks=0),
        model_config=SimpleNamespace(max_model_len=8192),
        parallel_config=SimpleNamespace(_coord_store_port=0),
    )

    def ready(rank: int, config: KVEventsConfig | None) -> bytes:
        return msgspec.msgpack.encode(
            EngineCoreReadyResponse(
                max_model_len=8192,
                num_gpu_blocks=100,
                block_size=16,
                dp_stats_address=None,
                dtype="bfloat16",
                vllm_version="test",
                world_size=2,
                data_parallel_size=2,
                tensor_parallel_size=1,
                pipeline_parallel_size=1,
                decode_context_parallel_size=1,
                data_parallel_rank=rank,
                max_num_seqs=256,
                max_num_batched_tokens=8192,
                instance_id="test-instance",
                supports_lora=False,
                max_loras=0,
                kv_events_config=config,
            )
        )

    rank1 = KVEventsConfig(
        enable_kv_cache_events=True, publisher="zmq", endpoint="tcp://10.0.0.2:41233"
    )
    client._apply_ready_response(ready(1, rank1))
    client._apply_ready_response(ready(0, None))
    assert client.get_kv_event_sources() == {1: rank1}

    # A rank that comes back (elastic re-add) reports its new port.
    rank1_again = KVEventsConfig(
        enable_kv_cache_events=True, publisher="zmq", endpoint="tcp://10.0.0.2:47001"
    )
    client._apply_ready_response(ready(1, rank1_again))
    assert client.get_kv_event_sources() == {1: rank1_again}


@pytest.mark.parametrize("lockstep", [False, True])
def test_dp_lb_publish_carries_the_pending_prefill_tokens(lockstep: bool):
    """The per-step load snapshot feeds internal DP balancing, so the reported
    prefill tokens must land in their own field, not in another stat's slot."""
    import queue

    from vllm.v1.engine.core import DPEngineCoreProc, EngineCoreProc

    core = object.__new__(DPEngineCoreProc if lockstep else EngineCoreProc)
    core.publish_dp_lb_stats = True
    core.last_counts = (0, 0, 0)
    core.step_counter = 7
    core.current_wave = 3
    core.output_queue = queue.Queue()
    core.scheduler = SimpleNamespace(
        get_request_counts=lambda: (2, 3),
        get_pending_prefill_tokens=lambda: 4096,
        get_pending_prefill_ms=lambda max_age_s=0.0: 1200.0,
        get_prefill_ms_per_token=lambda: 0.75,
        get_kv_cache_usage=lambda: 0.5,
    )

    core._maybe_publish_request_counts()

    _, outputs = core.output_queue.get_nowait()
    stats = outputs.scheduler_stats
    assert stats.pending_prefill_tokens == 4096
    assert stats.pending_prefill_ms == 1200.0
    assert stats.prefill_ms_per_token == 0.75
    assert stats.num_running_reqs == 2
    assert stats.num_waiting_reqs == 3
    assert stats.num_skipped_waiting_reqs == 0
    assert stats.kv_cache_usage == 0.5
    if lockstep:
        assert (stats.step_counter, stats.current_wave) == (7, 3)
    # The pending tokens alone make the snapshot new, so a chunked prefill
    # advancing between steps is still published.
    assert core.last_counts == (2, 3, 4096, 1200)


def test_dp_prefill_cap_is_agreed_over_the_group(monkeypatch):
    """Each DP rank takes the group's smallest time-budget prefill chunk before
    stepping, so no rank idles waiting for another's longer chunk."""
    from vllm.v1.engine.core import DPEngineCoreProc

    core = object.__new__(DPEngineCoreProc)
    core.dp_group = object()  # any non-None group
    calls = []

    def fake_all_reduce_int(group, value, op=None):
        calls.append((group, value))
        return 64  # the group's MIN

    monkeypatch.setattr("vllm.distributed.utils.all_reduce_int", fake_all_reduce_int)
    core.scheduler = SimpleNamespace(
        prefill_cost_model=object(),
        prefill_target=None,
        time_budget_prefill_cap=lambda: 112,
        set_prefill_cap_override=lambda cap: calls.append(("override", cap)),
    )
    core._align_prefill_cap_over_dp()
    assert calls == [(core.dp_group, 112), ("override", 64)]

    # A shared token target already equalizes the ranks: no collective.
    calls.clear()
    core.scheduler.prefill_target = object()
    core._align_prefill_cap_over_dp()
    assert calls == []
    core.scheduler.prefill_target = None

    # No budget configured: no collective, no override.
    calls.clear()
    core.scheduler.prefill_cost_model = None
    core._align_prefill_cap_over_dp()
    assert calls == []


def test_dplb_uses_its_own_dispatches_as_a_pending_floor():
    """A burst routes before any engine snapshot lands, so the size of what
    this client just sent is the only load signal it has: it must floor the
    reported backlog, or every engine simply takes every fourth request and
    mixed sizes land wherever."""
    client = _make_dplb_client(num_engines=2, token_aware=True)
    # Tokens per request-equivalent is 1000; a 8000-token prompt is 8 of them,
    # above the 4 the term counts.
    client.lb_prefill_tokens_per_request = 1000

    # First request: nothing known, the scan start decides.
    client.lb_engines = [[0, 0, 0.0, 0, 0.0], [0, 0, 0.0, 0, 0.0]]
    first = make_request(SamplingParams(max_tokens=4), [1] * 8000)
    assert client.get_core_engine_for_request(first) == client.core_engines[0]
    assert client.engine_pending_tokens[client.core_engines[0]] == 8000

    # Second request sees no snapshot change, but the local floor now makes
    # engine 0 look busy, so it goes elsewhere.
    client.lb_engines = [[0, 0, 0.0, 0, 0.0], [0, 0, 0.0, 0, 0.0]]
    second = make_request(SamplingParams(max_tokens=4), [1] * 8000)
    assert client.get_core_engine_for_request(second) == client.core_engines[1]

    # The first output ends the pending prefill and drops the floor.
    outputs = EngineCoreOutputs(
        outputs=[EngineCoreOutput(request_id=first.request_id, new_token_ids=[5])]
    )
    asyncio.run(DPLBAsyncMPClient.process_engine_outputs(client, outputs))
    assert client.engine_pending_tokens[client.core_engines[0]] == 0
    assert first.request_id not in client.req_pending_prefill

    # Finishing without an output (an abort) releases it too, and only once.
    outputs = EngineCoreOutputs(finished_requests={second.request_id})
    asyncio.run(DPLBAsyncMPClient.process_engine_outputs(client, outputs))
    asyncio.run(DPLBAsyncMPClient.process_engine_outputs(client, outputs))
    assert sum(client.engine_pending_tokens.values()) == 0
    assert not client.req_pending_prefill


def _deliver_snapshot(client, counts):
    """What the stats task does when a load snapshot arrives."""
    client.lb_engines = counts
    client._on_lb_snapshot()


def test_dplb_pending_floor_waits_for_a_snapshot_that_has_seen_the_dispatch():
    """The first snapshot after a dispatch may have been computed before the
    engine received the request, so it cannot replace the floor; the second
    one can."""
    client = _make_dplb_client(num_engines=2, token_aware=True)
    request = make_request(SamplingParams(max_tokens=4), [1] * 8000)
    engine = client.get_core_engine_for_request(request)
    idle = [[0, 0, 0.0, 0, 0.0], [0, 0, 0.0, 0, 0.0]]

    _deliver_snapshot(client, idle)
    assert client.engine_pending_tokens[engine] == 8000
    assert request.request_id in client.req_pending_prefill

    _deliver_snapshot(client, idle)
    assert client.engine_pending_tokens[engine] == 0
    assert client.engine_pending_ms[engine] == 0
    assert not client.req_pending_prefill


def test_dplb_engine_report_decides_once_it_has_seen_the_dispatch():
    """A prompt that is a prefix-cache hit has nothing left to prefill, which
    the engine reports. Once a snapshot has seen it, the full prompt size this
    client dispatched must no longer weigh the engine down."""
    client = _make_dplb_client(num_engines=2, token_aware=True)
    client.lb_prefill_tokens_per_request = 1000
    cached = make_request(SamplingParams(max_tokens=4), [1] * 3000)
    assert client.get_core_engine_for_request(cached) == client.core_engines[0]
    # Engine 1 runs two small requests, engine 0 only the cached one.
    client.engine_inflight[client.core_engines[1]] += 2
    report = [[0, 1, 0.0, 0, 0.0], [0, 2, 0.0, 0, 0.0]]

    # One snapshot is not enough: the floor still keeps new work off engine 0.
    _deliver_snapshot(client, report)
    client.eng_start_index = 0
    probe = make_request(SamplingParams(max_tokens=4), [1] * 10)
    assert client.get_core_engine_for_request(probe) == client.core_engines[1]
    # Undo that dispatch so the next probe sees the same load.
    client.engine_inflight[client.core_engines[1]] -= 1
    client.reqs_in_flight.pop(probe.request_id)
    client._release_pending_prefill(probe.request_id)

    # The second one has seen it: engine 0 reports nothing to prefill and has
    # fewer requests, so it wins.
    _deliver_snapshot(client, report)
    client.eng_start_index = 0
    probe = make_request(SamplingParams(max_tokens=4), [1] * 10)
    assert client.get_core_engine_for_request(probe) == client.core_engines[0]


def test_dplb_pending_floor_expires_in_dispatch_order():
    """Each dispatch is released by the snapshot that follows its own second
    one, not by one that arrived before it was sent, and a later first output
    does not release it twice."""
    client = _make_dplb_client(num_engines=2, token_aware=True)
    idle = [[0, 0, 0.0, 0, 0.0], [0, 0, 0.0, 0, 0.0]]
    first = make_request(SamplingParams(max_tokens=4), [1] * 5000)
    client.get_core_engine_for_request(first)
    _deliver_snapshot(client, idle)
    second = make_request(SamplingParams(max_tokens=4), [1] * 2000)
    client.get_core_engine_for_request(second)

    _deliver_snapshot(client, idle)
    assert first.request_id not in client.req_pending_prefill
    assert second.request_id in client.req_pending_prefill
    assert sum(client.engine_pending_tokens.values()) == 2000

    _deliver_snapshot(client, idle)
    assert not client.req_pending_prefill
    assert sum(client.engine_pending_tokens.values()) == 0

    outputs = EngineCoreOutputs(
        outputs=[EngineCoreOutput(request_id=first.request_id, new_token_ids=[5])],
        finished_requests={second.request_id},
    )
    asyncio.run(DPLBAsyncMPClient.process_engine_outputs(client, outputs))
    assert sum(client.engine_pending_tokens.values()) == 0
    assert sum(client.engine_pending_ms.values()) == 0


def _make_shared_dplb_clients(num_engines=2, client_count=2, capacity=None):
    """DPLB clients, like API server processes, over one shared load array."""
    capacity = capacity or num_engines
    counters = multiprocessing.RawArray(
        "q", SharedDPLoadStats.num_counters(client_count, capacity)
    )
    clients = []
    for index in range(client_count):
        client = _make_dplb_client(
            num_engines=num_engines, client_count=client_count, token_aware=True
        )
        client.shared_load = SharedDPLoadStats(counters, client_count, index, capacity)
        clients.append(client)
    return clients


def test_shared_dp_load_sums_the_other_live_servers(monkeypatch):
    counters = multiprocessing.RawArray("q", SharedDPLoadStats.num_counters(3, 2))
    servers = [SharedDPLoadStats(counters, 3, i, 2) for i in range(3)]
    now = 10_000_000_000
    monkeypatch.setattr("vllm.v1.engine.dp_lb_shared.time.monotonic_ns", lambda: now)
    servers[0].publish(0, 1, 100, 2.5)
    servers[1].publish(0, 2, 300, 1.0)
    servers[1].publish(1, 4, 0, 0.0)

    # Server 2 never wrote, so it is not counted; a server never counts itself.
    assert servers[0].others(2) == [(2, 300, 1.0), (4, 0, 0.0)]
    assert servers[2].others(2) == [(3, 400, 3.5), (4, 0, 0.0)]

    # A server that stops beating is a dead one, and its load is dropped.
    monkeypatch.setattr(
        "vllm.v1.engine.dp_lb_shared.time.monotonic_ns", lambda: now + 3_000_000_000
    )
    servers[0].heartbeat()
    assert servers[0].others(2) == [(0, 0, 0.0), (0, 0, 0.0)]
    assert servers[2].others(2) == [(1, 100, 2.5), (0, 0, 0.0)]


def test_shared_dp_load_ignores_engines_past_its_capacity():
    counters = multiprocessing.RawArray("q", SharedDPLoadStats.num_counters(2, 2))
    first, second = (SharedDPLoadStats(counters, 2, i, 2) for i in range(2))
    first.publish(1, 5, 50, 1.0)
    first.publish(2, 9, 90, 9.0)  # no such slot: ignored, not written over a neighbour
    assert second.others(3) == [(0, 0, 0.0), (5, 50, 1.0), (0, 0, 0.0)]
    assert SharedDPLoadStats.slot_counters(2) % SharedDPLoadStats.COUNTERS_PER_LINE == 0


def test_dplb_routes_around_another_servers_dispatches():
    """Server B has dispatched nothing, but sees A's long prompt through the
    shared slots at once, so a burst split over two servers is still spread."""
    a, b = _make_shared_dplb_clients()
    for client in (a, b):
        client.lb_prefill_tokens_per_request = 1000
    first = make_request(SamplingParams(max_tokens=4), [1] * 8000)
    assert a.get_core_engine_for_request(first) == a.core_engines[0]

    # B's own request count matches A's, so only the prompt A sent tells them apart.
    b.engine_inflight[b.core_engines[1]] += 1
    b.eng_start_index = 0
    probe = make_request(SamplingParams(max_tokens=4), [1] * 100)
    assert b.get_core_engine_for_request(probe) == b.core_engines[1]

    # Without the shared slots B has no way to know and takes engine 0.
    b.shared_load = None
    b.eng_start_index = 0
    alone = make_request(SamplingParams(max_tokens=4), [1] * 100)
    assert b.get_core_engine_for_request(alone) == b.core_engines[0]


def test_dplb_shared_load_follows_a_finished_request():
    a, b = _make_shared_dplb_clients()
    request = make_request(SamplingParams(max_tokens=4), [1] * 8000)
    a.get_core_engine_for_request(request)
    assert b.shared_load.others(2)[0][:2] == (1, 8000)

    a_outputs = EngineCoreOutputs(finished_requests={request.request_id})
    asyncio.run(DPLBAsyncMPClient.process_engine_outputs(a, a_outputs))
    assert b.shared_load.others(2)[0] == (0, 0, 0.0)


def test_dplb_shared_load_is_not_scaled_by_the_server_count():
    """With the other servers' load exact, one request in flight on engine 0
    weighs one request, not four: engine 1, already running two, is busier."""
    a, b, *_ = _make_shared_dplb_clients(client_count=4)
    a.get_core_engine_for_request(make_request(SamplingParams(max_tokens=4), [1] * 10))
    snapshot = [[0, 0, 0.0, 0, 0.0], [0, 2, 0.0, 0, 0.0]]

    b.lb_engines = [list(counts) for counts in snapshot]
    b.eng_start_index = 0
    assert (
        b.get_core_engine_for_request(make_request(SamplingParams()))
        == (b.core_engines[0])
    )

    # The estimate it replaces: scaled by four, engine 0 looks busier.
    b.shared_load = None
    b.lb_engines = [list(counts) for counts in snapshot]
    b.eng_start_index = 0
    b.engine_inflight.clear()
    b.engine_inflight[b.core_engines[0]] = 1
    assert (
        b.get_core_engine_for_request(make_request(SamplingParams()))
        == (b.core_engines[1])
    )


def test_dplb_stats_poll_keeps_the_server_alive_to_the_others():
    a, b = _make_shared_dplb_clients()
    assert b.shared_load.others(2) == [(0, 0, 0.0), (0, 0, 0.0)]
    a.shared_load._counters[0 + 1] = 3  # engine 0 in flight, written before any beat
    assert b.shared_load.others(2)[0] == (0, 0, 0.0)  # never beat: not counted
    a._on_stats_poll()
    assert b.shared_load.others(2)[0] == (3, 0, 0.0)


def test_dplb_counts_the_other_servers_in_flight_requests():
    """Without token-aware routing, only the request counts of the other servers
    tell B that engine 0 is already taken."""
    a, b = _make_shared_dplb_clients()
    for client in (a, b):
        client.token_aware_lb = False
    a.get_core_engine_for_request(make_request(SamplingParams(max_tokens=4)))

    b.eng_start_index = 0
    assert (
        b.get_core_engine_for_request(make_request(SamplingParams()))
        == (b.core_engines[1])
    )


def test_dplb_prices_a_dispatch_as_its_engine_prices_its_backlog():
    """The floor a router puts on an engine until its report catches up is in
    the same units as that report: the engine says what a prefill token costs
    it, and the configured cost is only the fallback."""
    client = _make_dplb_client(num_engines=2, token_aware=True)
    client.lb_engines = [[0, 0, 0.0, 0, 0.0, 0.5], [0, 0, 0.0, 0, 0.0, 0.0]]
    first = make_request(SamplingParams(max_tokens=4), [1] * 1000)
    assert client.get_core_engine_for_request(first) == client.core_engines[0]
    assert client.engine_pending_ms[client.core_engines[0]] == pytest.approx(500.0)

    # An engine that reports no price, or an older snapshot without the field.
    client.lb_engines = [[0, 0, 0.0, 0, 0.0], [0, 0, 0.0, 0, 0.0, 0.0]]
    client.eng_start_index = 1
    second = make_request(SamplingParams(max_tokens=4), [1] * 1000)
    assert client.get_core_engine_for_request(second) == client.core_engines[1]
    assert client.engine_pending_ms[client.core_engines[1]] == 0.0
