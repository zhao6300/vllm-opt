# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek-V4.1 prefill maps the indexer's local top-k to global KV slots."""

import pytest
import torch

from vllm.models.deepseek_v41.common.ops.cache_utils import (
    compute_global_topk_indices_and_lens,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def test_padding_tokens_read_no_stale_topk_row():
    """A padding token's top-k row can hold stale values from an earlier step;
    they must not address the block table, which would fault."""
    device = torch.device("cuda")
    block_size = 4
    block_table = torch.tensor([[7, 3]], dtype=torch.int32, device=device)
    topk = torch.tensor(
        [[0, 5, -1], [1 << 30, 1 << 29, 1 << 28]], dtype=torch.int32, device=device
    )
    token_to_req = torch.zeros(2, dtype=torch.int32, device=device)
    is_valid = torch.tensor([True, False], device=device)

    indices, lens = compute_global_topk_indices_and_lens(
        topk, token_to_req, block_table, block_size, is_valid
    )

    assert indices.tolist() == [[7 * 4 + 0, 3 * 4 + 1, -1], [-1, -1, -1]]
    assert lens.tolist() == [2, 0]


def test_out_of_range_indices_stay_in_the_requests_blocks():
    """A top-k over non-finite logits can emit any index; mapping it must stay
    within the request's compressed states, without opening holes."""
    device = torch.device("cuda")
    block_size = 4
    block_table = torch.tensor([[7, 3, 0, 0]], dtype=torch.int32, device=device)
    topk = torch.tensor(
        [[0, 5, 1 << 30, -(1 << 30), -1]], dtype=torch.int32, device=device
    )
    token_to_req = torch.zeros(1, dtype=torch.int32, device=device)
    is_valid = torch.tensor([True], device=device)
    # 13 tokens at ratio 2: 6 compressed states.
    seq_lens = torch.tensor([13], dtype=torch.int32, device=device)

    indices, lens = compute_global_topk_indices_and_lens(
        topk, token_to_req, block_table, block_size, is_valid, seq_lens, 2
    )

    first, last = 7 * 4 + 0, 3 * 4 + 1
    assert indices.tolist() == [[first, last, last, first, -1]]
    assert lens.tolist() == [4]
