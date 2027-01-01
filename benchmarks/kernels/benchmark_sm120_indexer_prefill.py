# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compare the SM120 ragged DSA indexer top-k with the dense prefill chain.

The fused path is FlashInfer's `dsa_indexer_det_topk(..., backend="sm120")`
(ragged form, optionally with the candidate source/consumer arguments). The
dense path is the chain the indexer falls back to: DeepGEMM
`fp8_fp4_mqa_logits`, then `select_candidate_blocks` / `apply_candidate_mask`
for candidate layers, then `top_k_per_row_prefill`.

Example:
    .venv/bin/python benchmarks/kernels/benchmark_sm120_indexer_prefill.py \
        --rows 128 --keys 65536

The candidate source is `--role source`, the consumer `--role consumer`;
`--role all` runs plain, source and consumer.

"""

import argparse
import statistics

import torch

_D = 128
_E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]


def _fp4(shape, gen, dev):
    """Packed MXFP4 values and int32 ue8m0 block scales (4 per 128 keys)."""
    code = torch.randint(0, 16, (*shape, _D), generator=gen, device=dev)
    exp = torch.randint(127, 129, (*shape, 4), generator=gen, device=dev)
    packed = (code[..., 0::2] | (code[..., 1::2] << 4)).to(torch.uint8)
    sf = (exp[..., 0] | exp[..., 1] << 8 | exp[..., 2] << 16 | exp[..., 3] << 24).to(
        torch.int64
    )
    sf = torch.where(sf >= 2**31, sf - 2**32, sf).to(torch.int32)
    return packed, sf


def _candidate_lists(ctx, blocks, block_size, gen, dev):
    """Per-row candidate block ids as a source layer publishes them."""
    out = torch.full((ctx.numel(), blocks), -1, dtype=torch.int32, device=dev)
    for row, visible in enumerate(ctx.reshape(-1).tolist()):
        nblocks = (visible + block_size - 1) // block_size
        if nblocks == 0:
            continue
        picks = torch.randperm(nblocks, generator=gen, device=dev)
        if nblocks > blocks:
            picks = picks[: blocks - blocks // 8]
            picks[0] = nblocks - 1
        out[row, : picks.numel()] = picks.int()
        out[row] = out[row, torch.randperm(blocks, generator=gen, device=dev)]
    return out


def _time(fn, warmup, iters):
    for _ in range(warmup):
        fn()
    torch.accelerator.synchronize()
    times = []
    for _ in range(iters):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.accelerator.synchronize()
        times.append(start.elapsed_time(end))
    return statistics.median(times)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=128)
    parser.add_argument("--keys", type=int, default=65536)
    parser.add_argument("--heads", type=int, default=32)
    parser.add_argument("--topk", type=int, default=512)
    parser.add_argument("--blocks", type=int, default=2048)
    parser.add_argument("--block-size", type=int, default=8)
    parser.add_argument(
        "--role", choices=("plain", "source", "consumer", "all"), default="all"
    )
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=20)
    args = parser.parse_args()

    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(0)
    rows, keys, heads = args.rows, args.keys, args.heads
    topk, blocks, block_size = args.topk, args.blocks, args.block_size

    from flashinfer.dsa_indexer import dsa_indexer_det_topk

    from vllm.model_executor.kernels.attention.dsa.candidate_blocks import (
        apply_candidate_mask,
        select_candidate_blocks,
    )
    from vllm.utils.deep_gemm import fp8_fp4_mqa_logits, mqa_logits_mx_inputs

    q, q_scale = _fp4((rows, heads), gen, dev)
    k, k_scale = _fp4((keys,), gen, dev)
    weights = torch.randint(-2, 3, (rows, heads), generator=gen, device=dev).float()
    weights *= 0.5
    visible = torch.tensor(
        [min(keys, keys - rows + row + 1) for row in range(rows)],
        dtype=torch.int32,
        device=dev,
    )
    cu_q = torch.tensor([0, rows], dtype=torch.int32, device=dev)
    cu_k = torch.tensor([0, keys], dtype=torch.int32, device=dev)
    q_offsets = torch.tensor([keys - rows], dtype=torch.int64, device=dev)
    candidates = _candidate_lists(visible, blocks, block_size, gen, dev)
    out = torch.empty(rows, topk, dtype=torch.int32, device=dev)
    source_out = torch.full((rows, blocks), -1, dtype=torch.int32, device=dev)

    q_cast = q.view(torch.int8)
    k_cast = k.view(torch.int8)
    q_scale_rows, logits_weights = mqa_logits_mx_inputs(
        q_cast, q_scale, weights, torch.float32
    )
    row_starts = torch.zeros(rows, dtype=torch.int32, device=dev)
    row_ends = visible.clone()

    def fused(**kwargs):
        dsa_indexer_det_topk(
            q,
            k,
            weights,
            cu_q,
            cu_k,
            top_k=topk,
            backend="sm120",
            q_scale=q_scale,
            k_scale=k_scale,
            q_causal_offsets=q_offsets,
            ratio=1,
            indices=out,
            return_scores=False,
            **kwargs,
        )

    def dense(candidate_blocks=None, candidate_write=False):
        logits = fp8_fp4_mqa_logits(
            (q_cast, q_scale_rows),
            (k_cast, k_scale),
            logits_weights,
            row_starts,
            row_ends,
            keys,
            logits_dtype=torch.float32,
        )
        if candidate_write:
            select_candidate_blocks(
                logits, row_starts, row_ends, blocks, block_size, source_out
            )
        elif candidate_blocks is not None:
            apply_candidate_mask(
                logits, row_starts, row_ends, candidate_blocks, block_size
            )
        torch.ops._C.top_k_per_row_prefill(
            logits,
            row_starts,
            row_ends,
            out,
            rows,
            logits.stride(0),
            logits.stride(1),
            topk,
        )

    roles = ("plain", "source", "consumer") if args.role == "all" else (args.role,)
    print(
        f"rows={rows} keys={keys} heads={heads} topk={topk} "
        f"blocks={blocks} block_size={block_size} mxfp4"
    )
    for role in roles:
        if role == "plain":
            fused_fn = lambda: fused()
            dense_fn = lambda: dense()
        elif role == "source":
            fused_fn = lambda: fused(
                candidate_out=source_out, candidate_block_size=block_size
            )
            dense_fn = lambda: dense(candidate_write=True)
        else:
            fused_fn = lambda: fused(
                candidate_blocks=candidates, candidate_block_size=block_size
            )
            dense_fn = lambda: dense(candidate_blocks=candidates)
        fused_ms = _time(fused_fn, args.warmup, args.iters)
        dense_ms = _time(dense_fn, args.warmup, args.iters)
        print(
            f"  {role:9s} fused {fused_ms * 1e3:8.1f} us  "
            f"dense {dense_ms * 1e3:8.1f} us  speedup {dense_ms / fused_ms:5.2f}x"
        )


if __name__ == "__main__":
    main()
