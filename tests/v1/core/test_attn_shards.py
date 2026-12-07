# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Request shards of the KV block pool (attention DP, `attention_dp_pp_ranks`).

Shard r owns block ids [r * n, (r + 1) * n); a worker of an attention-DP stage
keeps only its TP rank's shard and maps the range's first block to its local
null block, so that block is never handed out. Every request takes all of its
blocks from one shard, picked while it holds none (the one with its longest
prefix-cache hit, then the most free blocks), hits only blocks of that shard,
and only a request on the same shard can be preempted to make room for it.
"""

from types import SimpleNamespace

import pytest
import torch

from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_planning import _attn_shard_layout
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    generate_scheduler_kv_cache_config,
    make_block_hash_with_group_id,
)
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig

from .utils import create_requests, create_scheduler, full_layer, new_kv_cache_group

pytestmark = pytest.mark.cpu_test

BLOCK_SIZE = 16


def _pool(num_blocks: int = 16, num_shards: int = 4) -> BlockPool:
    return BlockPool(
        num_gpu_blocks=num_blocks,
        enable_caching=False,
        hash_block_size=BLOCK_SIZE,
        num_shards=num_shards,
    )


def test_pool_allocates_and_frees_within_a_shard():
    pool = _pool()
    # Each shard's first block is held back as its null block.
    assert pool.get_num_free_blocks() == 12
    with pool.attn_shard(2):
        assert pool.get_num_free_blocks() == 3
        blocks = pool.get_new_blocks(3)
        assert sorted(b.block_id for b in blocks) == [9, 10, 11]
        assert pool.get_num_free_blocks() == 0
        with pytest.raises(ValueError):
            pool.get_new_blocks(1)
    assert pool.get_num_free_blocks() == 9
    pool.free_blocks(blocks)
    with pool.attn_shard(2):
        assert pool.get_num_free_blocks() == 3
    with pool.attn_shard(0):
        assert all(b.block_id < 4 for b in pool.get_new_blocks(3))


def test_pool_allocates_only_inside_a_shard():
    with pytest.raises(AssertionError, match="attn_shard"):
        _pool().get_new_blocks(1)


def test_unsharded_pool_is_unchanged():
    pool = _pool(num_shards=1)
    assert pool.get_num_free_blocks() == 15
    with pool.attn_shard(0):
        pass
    assert len(pool.get_new_blocks(15)) == 15


def _shard_range(scheduler, shard: int) -> range:
    size = scheduler.kv_cache_manager.block_pool.shard_size
    return range(shard * size + 1, (shard + 1) * size)


def test_scheduler_spreads_requests_and_keeps_their_blocks_in_one_shard():
    scheduler = create_scheduler(
        num_blocks=4 * 32, block_size=BLOCK_SIZE, attn_shards=4
    )
    requests = create_requests(num_requests=8, num_tokens=40, block_size=BLOCK_SIZE)
    for request in requests:
        scheduler.add_request(request)
    output = scheduler.schedule()

    shards = [req.attn_shard for req in output.scheduled_new_reqs]
    # Each request takes the shard with the most free blocks.
    assert sorted(shards) == [0, 0, 1, 1, 2, 2, 3, 3]
    for req in output.scheduled_new_reqs:
        assert req.attn_shard == scheduler.requests[req.req_id].attn_shard
        owned = _shard_range(scheduler, req.attn_shard)
        assert all(b in owned for group in req.block_ids for b in group)


def test_preemption_stays_on_the_request_shard():
    scheduler = create_scheduler(num_blocks=8, block_size=BLOCK_SIZE, attn_shards=4)
    requests = create_requests(num_requests=4, num_tokens=1, block_size=BLOCK_SIZE)
    for shard, request in zip((0, 1, 1, 0), requests):
        request.attn_shard = shard
    scheduler.running = list(requests)
    candidates = scheduler._preemption_candidates(requests[1])
    assert candidates == [requests[1], requests[2]]


def test_unsharded_scheduler_preempts_from_all_running():
    scheduler = create_scheduler(num_blocks=64, block_size=BLOCK_SIZE)
    requests = create_requests(num_requests=3, num_tokens=1, block_size=BLOCK_SIZE)
    scheduler.running = list(requests)
    assert scheduler._preemption_candidates(requests[0]) is scheduler.running


def _config(num_blocks: int, holds_one: bool) -> KVCacheConfig:
    spec = AttentionSpec(
        block_size=BLOCK_SIZE, num_kv_heads=1, head_size=1, dtype=torch.float32
    )
    return KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=[new_kv_cache_group(["layer"], full_layer(spec))],
        attn_shards=4,
        holds_one_attn_shard=holds_one,
    )


def test_scheduler_config_counts_every_shard():
    configs = [_config(25, True), _config(100, False)]
    scheduler_config = generate_scheduler_kv_cache_config(configs)
    assert scheduler_config.num_blocks == 100
    assert scheduler_config.attn_shards == 4
    assert not scheduler_config.holds_one_attn_shard
    with pytest.raises(AssertionError):
        generate_scheduler_kv_cache_config([_config(24, True), _config(100, False)])


@pytest.mark.parametrize(
    ("stages", "expected"),
    [
        ([], (1, [False] * 8)),
        ([0], (4, [True] * 4 + [False] * 4)),
    ],
)
def test_attn_shard_layout(stages, expected):
    vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            attention_dp_pp_ranks=stages,
            pipeline_parallel_size=2,
            tensor_parallel_size=4,
        )
    )
    assert _attn_shard_layout(vllm_config, 8) == expected


def test_prefix_cache_hits_only_blocks_of_the_active_shard():
    """Identical blocks cached on two shards: a lookup inside a shard finds its
    own copy, since only that shard's rank holds the KV."""
    pool = BlockPool(
        num_gpu_blocks=16,
        enable_caching=True,
        hash_block_size=BLOCK_SIZE,
        num_shards=4,
    )
    block_hash = BlockHash(b"prefix")
    key = make_block_hash_with_group_id(block_hash, 0)
    for block_id in (2, 9):
        pool.cached_block_hash_to_block.insert(key, pool.blocks[block_id])

    def hit(shard: int | None) -> int | None:
        if shard is None:
            cached = pool.get_cached_block(block_hash, [0])
        else:
            with pool.attn_shard(shard):
                cached = pool.get_cached_block(block_hash, [0])
        return None if cached is None else cached[0].block_id

    assert hit(0) == 2
    assert hit(2) == 9
    assert hit(1) is None
    assert hit(None) == 2


def test_new_request_takes_the_shard_holding_its_prefix():
    scheduler = create_scheduler(
        num_blocks=4 * 32,
        block_size=BLOCK_SIZE,
        attn_shards=4,
        enable_prefix_caching=True,
    )
    num_tokens = 4 * BLOCK_SIZE
    first, second = create_requests(
        2, num_tokens, block_size=BLOCK_SIZE, same_prompt=True, req_ids=["a", "b"]
    )
    # A different prompt: request 1 of a batch prompts with token 1.
    fresh = create_requests(2, num_tokens, block_size=BLOCK_SIZE, req_ids=["c", "d"])[1]
    scheduler.add_request(first)
    scheduler.schedule()
    first_blocks = scheduler.kv_cache_manager.get_block_ids(first.request_id)[0]
    assert first.attn_shard == 0

    # Shard 0 now has the fewest free blocks, but the only hit.
    scheduler.add_request(second)
    (new_req,) = scheduler.schedule().scheduled_new_reqs
    assert new_req.attn_shard == second.attn_shard == 0
    # The last prompt token is recomputed, so 3 of the 4 blocks hit.
    assert new_req.num_computed_tokens == 3 * BLOCK_SIZE
    assert new_req.block_ids[0][:3] == first_blocks[:3]
    assert all(b in _shard_range(scheduler, 0) for b in new_req.block_ids[0])

    # Without a hit anywhere, a request takes the shard with the most free.
    scheduler.add_request(fresh)
    (new_req,) = scheduler.schedule().scheduled_new_reqs
    assert new_req.num_computed_tokens == 0
    assert new_req.attn_shard == 1
