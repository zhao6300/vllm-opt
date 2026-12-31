# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Offline microbenchmarks for DSv4.1 ops on SM120.

Subcommands:
  moe_bandwidth   read ceiling vs the MXFP4 expert kernel's read rate (1 GPU);
                  see MOE_BANDWIDTH_GUIDE.md in
                  examples/deployment/deepseek_v41_pp2_dp4_ep4_sm120
  mhc             TileLang vs b12x vs FlashInfer SM120 mega mHC (1 GPU)
  moe_ep          FlashInfer CUTLASS vs cake vs cake+nosync megakernel (EP ranks)
  moe_ep_cutedsl  FlashInfer CUTLASS vs SM120 CuTe-DSL megakernel (EP ranks)
  moe_local       FlashInfer CUTLASS vs SM12x CuTe-DSL vs cuTile (1 GPU, no EP)
  pcie_sp         NCCL vs b12x two-shot vs FlashInfer PCIe IPC AG/RS (TP ranks)

All timings are CUDA-graph replay milliseconds per call (min over repeats).
Run with the GPU(s) free of serving workloads.
"""

from __future__ import annotations

import argparse
import itertools
import os
import socket
import sys

import torch

from vllm.triton_utils import tl, triton


def _parse_ints(text: str) -> list[int]:
    return [int(x) for x in text.replace(" ", "").split(",") if x]


def _parse_backends(text: str) -> set[str]:
    return {x for x in text.replace(" ", "").split(",") if x}


def _time_graph(fn, *, warmup: int = 3, iters: int = 20, repeats: int = 5) -> float:
    for _ in range(warmup):
        fn()
    torch.accelerator.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(iters):
            fn()
    graph.replay()
    torch.accelerator.synchronize()
    best = float("inf")
    for _ in range(repeats):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        graph.replay()
        end.record()
        torch.accelerator.synchronize()
        best = min(best, start.elapsed_time(end) / iters)
    return best


# ---------------------------------------------------------------------------
# mHC
# ---------------------------------------------------------------------------


def _bench_mhc(args: argparse.Namespace) -> None:
    os.environ.setdefault("VLLM_FLASHINFER_DSV41_SM120_MEGA_MHC", "1")
    os.environ.setdefault("VLLM_FLASHINFER_DSV41_SM120_B12X_MHC", "1")
    os.environ.setdefault("VLLM_FLASHINFER_DSV41_SM120_B12X_MHC_MAX_TOKENS", "8192")
    os.environ.setdefault("VLLM_FLASHINFER_DSV41_SM120_MEGA_MHC_MAX_TOKENS", "8192")
    import vllm.model_executor.kernels.mhc  # noqa: F401
    from vllm.model_executor.kernels.mhc.tilelang import (
        mhc_fused_post_pre_delayed_tilelang,
    )
    from vllm.models.deepseek_v41.nvidia.ops.b12x_mhc import (
        b12x_mhc_shifted_post_pre,
    )
    from vllm.models.deepseek_v41.nvidia.ops.flashinfer_mega_mhc import (
        mhc_shifted_post_pre_flashinfer_sm120,
    )

    H, HC = args.hidden, 4
    rms_eps, hc_eps, post_mult, sinkhorn = 1e-20, 1e-6, 2.0, 20
    norm_eps = 1e-20
    g = torch.Generator(device="cuda").manual_seed(0)
    fn = torch.randn(HC * (2 + HC), HC * H, generator=g, device="cuda") * 1e-2
    fn = fn.bfloat16().float()
    scale = torch.rand(3, generator=g, device="cuda") + 0.5
    base = torch.randn(HC * (2 + HC), generator=g, device="cuda") * 0.1
    norm = (1.0 + 0.1 * torch.randn(H, generator=g, device="cuda")).bfloat16()

    print(
        "| T | TileLang us | b12x us | mega us | mega/TileLang | "
        "maxdiff b12x | maxdiff mega |"
    )
    print("| ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for T in _parse_ints(args.tokens):
        x = (torch.randn(T, H, generator=g, device="cuda") * 0.5).bfloat16()
        residual = torch.randn(T, HC, H, generator=g, device="cuda").bfloat16()
        post = torch.rand(T, HC, 1, generator=g, device="cuda") * post_mult
        comb = torch.softmax(torch.randn(T, HC, HC, generator=g, device="cuda"), dim=-1)
        prev = torch.rand(T, HC, generator=g, device="cuda")

        def tilelang(x=x, residual=residual, post=post, comb=comb, prev=prev):
            return mhc_fused_post_pre_delayed_tilelang(
                x, residual, post, comb, fn, scale, base,
                rms_eps, hc_eps, hc_eps, post_mult, sinkhorn,
                pre_mix=prev, norm_weight=norm, norm_eps=norm_eps,
            )  # fmt: skip

        def b12x(x=x, residual=residual, post=post, comb=comb, prev=prev):
            return b12x_mhc_shifted_post_pre(
                x, residual, post, comb, fn, scale, base,
                rms_eps, hc_eps, hc_eps, post_mult, sinkhorn,
                prev, norm, norm_eps, False,
            )  # fmt: skip

        def mega(x=x, residual=residual, prev=prev, post=post, comb=comb):
            return mhc_shifted_post_pre_flashinfer_sm120(
                x, residual, prev, post, comb, fn, scale, base,
                rms_eps, hc_eps, post_mult, hc_eps, sinkhorn, norm, norm_eps,
            )  # fmt: skip

        ref = tilelang()
        t_tl = _time_graph(tilelang, iters=args.iters)
        b12x_out = b12x()
        mega_out = mega()
        t_b12x = (
            _time_graph(b12x, iters=args.iters)
            if b12x_out is not None
            else float("nan")
        )
        t_mega = (
            _time_graph(mega, iters=args.iters)
            if mega_out is not None
            else float("nan")
        )
        d_b12x = (
            (b12x_out[0].float() - ref[0].float()).abs().max().item()
            if b12x_out is not None
            else float("nan")
        )
        d_mega = (
            (mega_out[0].float() - ref[0].float()).abs().max().item()
            if mega_out is not None
            else float("nan")
        )
        print(
            f"| {T} | {t_tl * 1000:.1f} | {t_b12x * 1000:.1f} | {t_mega * 1000:.1f} | "
            f"{t_tl / t_mega:.2f}x | {d_b12x:.3g} | {d_mega:.3g} |"
        )


# ---------------------------------------------------------------------------
# MoE helpers
# ---------------------------------------------------------------------------


def _make_mxfp4_weights(
    num_experts: int, hidden: int, intermediate: int, device: torch.device
):
    g = torch.Generator(device=device).manual_seed(1234)
    w13 = torch.randint(
        0, 256, (num_experts, 2 * intermediate, hidden // 2),
        dtype=torch.uint8, generator=g, device=device,
    )  # fmt: skip
    w2 = torch.randint(
        0, 256, (num_experts, hidden, intermediate // 2),
        dtype=torch.uint8, generator=g, device=device,
    )  # fmt: skip
    # UE8M0 127 == 1.0: keeps random E2M1 codes in a finite range.
    s13 = torch.full(
        (num_experts, 2 * intermediate, hidden // 32), 127,
        dtype=torch.uint8, device=device,
    )  # fmt: skip
    s2 = torch.full(
        (num_experts, hidden, intermediate // 32), 127,
        dtype=torch.uint8, device=device,
    )  # fmt: skip
    return w13, w2, s13, s2


def _make_routing(num_tokens: int, num_experts: int, top_k: int, device):
    g = torch.Generator(device=device).manual_seed(4321 + num_tokens)
    ids = torch.randint(
        0, num_experts, (num_tokens, top_k), dtype=torch.int32, generator=g,
        device=device,
    )  # fmt: skip
    weights = torch.softmax(
        torch.randn(num_tokens, top_k, generator=g, device=device), dim=-1
    )
    return ids, weights


def _cutlass_moe(
    x,
    ids,
    weights,
    w13_up_gate,
    w2,
    s13_swizzled,
    s2_swizzled,
    fake_scale,
    swiglu_limit,
    *,
    ep_size: int,
    ep_rank: int,
    out: torch.Tensor,
):
    from flashinfer import mxfp8_quantize
    from flashinfer.fused_moe import cutlass_fused_moe
    from flashinfer.tllm_enums import ActivationType

    a1q, a1q_scale = mxfp8_quantize(
        x, is_sf_swizzled_layout=True, alignment=32, backend="cute-dsl"
    )
    cutlass_fused_moe(
        input=a1q,
        token_selected_experts=ids.to(torch.int32),
        token_final_scales=weights,
        fc1_expert_weights=w13_up_gate.view(torch.long),
        fc2_expert_weights=w2.view(torch.long),
        output_dtype=torch.bfloat16,
        quant_scales=[
            s13_swizzled.view(torch.int32),
            fake_scale,
            s2_swizzled.view(torch.int32),
            fake_scale,
        ],
        input_sf=a1q_scale,
        swiglu_limit=swiglu_limit,
        activation_type=ActivationType.Swiglu,
        use_mxfp8_act_scaling=True,
        tp_size=1,
        tp_rank=0,
        ep_size=ep_size,
        ep_rank=ep_rank,
        output=out,
    )
    return out


def _swap_w13_to_w31(x: torch.Tensor) -> torch.Tensor:
    return (
        x.reshape(-1, 2, x.shape[-2] // 2, x.shape[-1]).flip(dims=[1]).reshape(x.shape)
    )


def _prepare_cutlass_weights(w13, w2, s13, s2, device):
    w1 = _swap_w13_to_w31(w13).contiguous()
    s1 = _swap_w13_to_w31(s13).contiguous()
    import flashinfer

    s1 = flashinfer.block_scale_interleave(s1.view(torch.uint8)).reshape(s1.shape)
    s2 = flashinfer.block_scale_interleave(s2.view(torch.uint8)).reshape(s2.shape)
    fake = torch.ones(w13.shape[0], dtype=torch.float32, device=device)
    limit = torch.full((w13.shape[0],), 10.0, dtype=torch.float32, device=device)
    return w1, w2, s1, s2, fake, limit


# ---------------------------------------------------------------------------
# MoE EP
# ---------------------------------------------------------------------------


def _moe_ep_worker(rank: int, world: int, args: argparse.Namespace, port: int):
    torch.accelerator.set_device_index(rank)
    device = torch.device("cuda", rank)
    import torch.distributed as dist

    dist.init_process_group(
        "nccl", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world
    )
    try:
        E, H, inter, K = args.experts, args.hidden, args.intermediate, args.top_k
        local_E = E // world
        w13, w2, s13, s2 = _make_mxfp4_weights(local_E, H, inter, device)
        w1, w2c, s1, s2c, fake, limit = _prepare_cutlass_weights(
            w13, w2, s13, s2, device
        )
        max_tokens = max(_parse_ints(args.tokens))
        out = torch.empty(max_tokens, H, dtype=torch.bfloat16, device=device)

        from flashinfer.moe_ep import (
            BootstrapConfig,
            FleetParams,
            MegaConfig,
            MoEEpLayer,
            MoEEpMegaLayer,
            MoEEpTensors,
            NosyncOptions,
            PrequantizedMoEWeights,
            Sm120_Mxfp4_Mxfp8_Bf16_Cake_MegaMoeConfig,
        )

        bootstrap = BootstrapConfig(
            world_size=world,
            rank=rank,
            process_group=dist.group.WORLD,
            device=rank,
        )
        fleet = FleetParams(
            num_experts=E, max_tokens_per_rank=max_tokens, token_hidden_size=H
        )
        weights = PrequantizedMoEWeights(w13=w13, w2=w2, w13_scale=s13, w2_scale=s2)
        cake_cfg = Sm120_Mxfp4_Mxfp8_Bf16_Cake_MegaMoeConfig(
            intermediate_size=inter,
            top_k=K,
            swiglu_limit=10,
            fast_math=True,
            knobs=None,
            transport_table=args.transport,
        )
        backend = MegaConfig(
            megakernel=cake_cfg, quantize_input=True, preprocess_weights=True
        )
        try:
            cake_layer = MoEEpMegaLayer(bootstrap, fleet, weights, backend)
            nosync_layer = MoEEpLayer(
                bootstrap,
                fleet,
                weights,
                backend=backend,
                nosync=NosyncOptions(
                    max_tokens_per_rank=min(224, max_tokens),
                    max_tokens_per_expert=128,
                    activation="mxfp8",
                ),
            )
        except Exception as err:  # noqa: BLE001 - report unsupported env
            if rank == 0:
                print(
                    f"# SM120 cake/nosync unavailable: {type(err).__name__}: "
                    f"{str(err).splitlines()[0]}"
                )
            return
        dummy = MoEEpTensors(
            hidden_states=torch.zeros(1, H, dtype=torch.bfloat16, device=device),
            topk_ids=torch.zeros(1, K, dtype=torch.int64, device=device),
            topk_weights=torch.full(
                (1, K), 1.0 / K, dtype=torch.float32, device=device
            ),
        )
        cake_layer.warmup(dummy)
        nosync_layer.warmup(dummy)

        def run_cake(tensors, bound):
            cake_layer.stage_inputs(tensors, compile_tokens_per_rank=bound)
            return cake_layer.compute_staged(output=None)

        def run_nosync(tensors, bound):
            nosync_layer.stage_inputs(tensors, compile_tokens_per_rank=bound)
            return nosync_layer.compute_staged(output=None)

        rows = []
        for T in _parse_ints(args.tokens):
            torch.manual_seed(0)
            x = (torch.randn(T, H, device=device) * 0.5).bfloat16()
            ids, rw = _make_routing(T, E, K, device)
            tensors = MoEEpTensors(
                hidden_states=x,
                topk_ids=ids.to(torch.int64),
                topk_weights=rw,
            )

            def base(x=x, ids=ids, rw=rw, T=T):
                return _cutlass_moe(
                    x, ids, rw, w1, w2c, s1, s2c, fake, limit,
                    ep_size=world, ep_rank=rank, out=out[:T],
                )  # fmt: skip

            base_out = base().float().clone()
            dist.all_reduce(base_out, op=dist.ReduceOp.SUM)
            cake_out = run_cake(tensors, T)
            cake_copy = cake_out.clone().float()
            nosync_out = run_nosync(tensors, T)
            nosync_copy = nosync_out.clone().float()
            denom = base_out.abs().max().clamp_min(1e-6)
            d_cake = ((cake_copy - base_out).abs().max() / denom).item()
            d_nosync = ((nosync_copy - base_out).abs().max() / denom).item()
            t_base = _time_graph(base, iters=args.iters)

            def base_ar(T=T):
                base()
                dist.all_reduce(out[:T], op=dist.ReduceOp.SUM)
                return out[:T]

            try:
                t_base_ar = _time_graph(base_ar, iters=args.iters)
            except Exception as err:  # noqa: BLE001 - report capture failure
                if rank == 0:
                    print(
                        f"# CUTLASS+AR timing failed at T={T}: "
                        f"{type(err).__name__}: {str(err).splitlines()[0]}"
                    )
                t_base_ar = float("nan")
            t_cake = _time_graph(
                lambda tensors=tensors, T=T: run_cake(tensors, T), iters=args.iters
            )
            t_nosync = _time_graph(
                lambda tensors=tensors, T=T: run_nosync(tensors, T), iters=args.iters
            )
            rows.append((T, t_base, t_base_ar, t_cake, t_nosync, d_cake, d_nosync))
        if rank == 0:
            print(
                "| T/rank | CUTLASS partial ms | CUTLASS+AR ms | cake ms | "
                "nosync ms | cake/(CUTLASS+AR) | nosync/(CUTLASS+AR) | "
                "relmax cake | relmax nosync |"
            )
            print("| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
            for T, tb, tba, tc, tn, dc, dn in rows:
                rc = tba / tc if tba == tba else float("nan")
                rn = tba / tn if tba == tba else float("nan")
                print(
                    f"| {T} | {tb:.3f} | {tba:.3f} | {tc:.3f} | {tn:.3f} | "
                    f"{rc:.2f}x | {rn:.2f}x | {dc:.3g} | {dn:.3g} |"
                )
    finally:
        dist.destroy_process_group()


def _bench_moe_ep(args: argparse.Namespace) -> None:
    import torch.multiprocessing as mp

    world = args.world
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    mp.spawn(_moe_ep_worker, args=(world, args, port), nprocs=world, join=True)


def _moe_ep_cutedsl_worker(rank: int, world: int, args: argparse.Namespace, port: int):
    torch.accelerator.set_device_index(rank)
    device = torch.device("cuda", rank)
    import torch.distributed as dist

    dist.init_process_group(
        "nccl", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world
    )
    try:
        cpu_group = dist.new_group(backend="gloo")
        E, H, inter, K = args.experts, args.hidden, args.intermediate, args.top_k
        local_E = E // world
        w13, w2, s13, s2 = _make_mxfp4_weights(local_E, H, inter, device)
        w1, w2c, s1, s2c, fake, limit = _prepare_cutlass_weights(
            w13, w2, s13, s2, device
        )
        max_tokens = max(_parse_ints(args.tokens))
        out = torch.empty(max_tokens, H, dtype=torch.bfloat16, device=device)

        from flashinfer.moe_ep import (
            BootstrapConfig,
            FleetParams,
            MegaConfig,
            MoEEpMegaLayer,
            MoEEpTensors,
            PrequantizedMoEWeights,
            Sm120_Mxfp4_Mxfp8_Bf16_Cutedsl_MegaMoeConfig,
        )

        bootstrap = BootstrapConfig(
            world_size=world,
            rank=rank,
            process_group=cpu_group,
            device=rank,
        )
        fleet = FleetParams(
            num_experts=E, max_tokens_per_rank=max_tokens, token_hidden_size=H
        )
        weights = PrequantizedMoEWeights(w13=w13, w2=w2, w13_scale=s13, w2_scale=s2)
        cfg = Sm120_Mxfp4_Mxfp8_Bf16_Cutedsl_MegaMoeConfig(
            intermediate_size=inter,
            top_k=K,
            gate_up_clamp=10.0,
            fast_math=True,
        )
        backend = MegaConfig(
            megakernel=cfg, quantize_input=True, preprocess_weights=True
        )
        layer = MoEEpMegaLayer(bootstrap, fleet, weights, backend)
        dummy = MoEEpTensors(
            hidden_states=torch.zeros(1, H, dtype=torch.bfloat16, device=device),
            topk_ids=torch.zeros(1, K, dtype=torch.int64, device=device),
            topk_weights=torch.full(
                (1, K), 1.0 / K, dtype=torch.float32, device=device
            ),
        )
        layer.warmup(dummy)

        def run(tensors, bound):
            layer.stage_inputs(tensors, compile_tokens_per_rank=bound)
            return layer.compute_staged(output=None)

        rows = []
        for T in _parse_ints(args.tokens):
            torch.manual_seed(0)
            x = (torch.randn(T, H, device=device) * 0.5).bfloat16()
            ids, rw = _make_routing(T, E, K, device)
            tensors = MoEEpTensors(
                hidden_states=x,
                topk_ids=ids.to(torch.int64),
                topk_weights=rw,
            )

            def base(x=x, ids=ids, rw=rw, T=T):
                return _cutlass_moe(
                    x, ids, rw, w1, w2c, s1, s2c, fake, limit,
                    ep_size=world, ep_rank=rank, out=out[:T],
                )  # fmt: skip

            base_partial = base().float().clone()
            base_full = base_partial.clone()
            dist.all_reduce(base_full, op=dist.ReduceOp.SUM)
            got = run(tensors, T).float().clone()
            denom = base_full.abs().max().clamp_min(1e-6)
            rel = ((got - base_full).abs().max() / denom).item()
            t_base = _time_graph(base, iters=args.iters)

            def base_ar(T=T):
                base()
                dist.all_reduce(out[:T], op=dist.ReduceOp.SUM)
                return out[:T]

            try:
                t_base_ar = _time_graph(base_ar, iters=args.iters)
            except Exception as err:  # noqa: BLE001 - report capture failure
                if rank == 0:
                    print(
                        f"# CUTLASS+AR timing failed at T={T}: "
                        f"{type(err).__name__}: {str(err).splitlines()[0]}"
                    )
                t_base_ar = float("nan")
            t_cutedsl = _time_graph(
                lambda tensors=tensors, T=T: run(tensors, T), iters=args.iters
            )
            rows.append((T, t_base, t_base_ar, t_cutedsl, rel))
        if rank == 0:
            print(
                "| T/rank | CUTLASS partial ms | CUTLASS+AR ms | cutedsl ms | "
                "cutedsl/(CUTLASS+AR) | relmax |"
            )
            print("| ---: | ---: | ---: | ---: | ---: | ---: |")
            for T, tb, tba, tc, rel in rows:
                ratio = tba / tc if tba == tba else float("nan")
                print(
                    f"| {T} | {tb:.3f} | {tba:.3f} | {tc:.3f} | "
                    f"{ratio:.2f}x | {rel:.3g} |"
                )
    finally:
        dist.destroy_process_group()


def _bench_moe_ep_cutedsl(args: argparse.Namespace) -> None:
    import torch.multiprocessing as mp

    world = args.world
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    mp.spawn(_moe_ep_cutedsl_worker, args=(world, args, port), nprocs=world, join=True)


# ---------------------------------------------------------------------------
# MoE local (non-EP)
# ---------------------------------------------------------------------------


def _bench_moe_local(args: argparse.Namespace) -> None:
    device = torch.device("cuda", torch.accelerator.current_device_index())
    E, H, inter, K = args.experts, args.hidden, args.intermediate, args.top_k
    w13, w2, s13, s2 = _make_mxfp4_weights(E, H, inter, device)
    w1, w2c, s1, s2c, fake, limit = _prepare_cutlass_weights(w13, w2, s13, s2, device)
    max_tokens = max(_parse_ints(args.tokens))
    out = torch.empty(max_tokens, H, dtype=torch.bfloat16, device=device)

    from flashinfer.fused_moe import (
        BackendOptions,
        CuTileMxfp4Mxfp8Config,
        ExecutionConfig,
        ExpertConfig,
        MoEActivationPack,
        MoEConfig,
        MoEFinalizeConfig,
        MoELayer,
        MoEWeightPack,
        QuantConfig,
        QuantFormat,
        RoutingConfig,
        SM12xMxfp8Mxfp4Config,
        SwiGLU,
    )

    from vllm.model_executor.layers.fused_moe.experts.flashinfer_unified_mxfp4_moe import (  # noqa: E501
        FlashInferCutileMxfp4Experts,
        FlashInferSm12xMxfp4Experts,
    )

    def make_layer(cfg, view):
        config = MoEConfig(
            routing=RoutingConfig(num_experts=E, top_k=K),
            quant=QuantConfig(
                weight=QuantFormat.MXFP4,
                activation=QuantFormat.MXFP8,
                swizzled_scale_factors=False,
            ),
            experts=ExpertConfig(intermediate_size=inter, hidden_size=H),
            activation=SwiGLU(limit=10.0),
            backend=BackendOptions(candidates=(cfg,)),
            execution=ExecutionConfig(tune_max_num_tokens=max_tokens),
            finalize=MoEFinalizeConfig(do_finalize=True, use_fused_finalize=True),
        )
        layer = MoELayer(config, device=device)
        pack = MoEWeightPack()
        pack.prepare_for(layer.runners[0].backend_key, view)
        return layer, pack

    layers = {}
    selected = _parse_backends(args.backends)
    if "sm12x_cutedsl" in selected:
        try:
            view = FlashInferSm12xMxfp4Experts._make_weight_view(
                None, w13, w2, s13, s2,
                hidden_size=H, intermediate_size=inter, num_experts=E,
            )  # fmt: skip
            layers["sm12x_cutedsl"] = make_layer(SM12xMxfp8Mxfp4Config(), view)
        except Exception as err:  # noqa: BLE001
            print(f"# sm12x_cutedsl unavailable: {str(err).splitlines()[0]}")
    if "cutile" in selected:
        try:
            view = FlashInferCutileMxfp4Experts._make_weight_view(
                None, w13, w2, s13, s2,
                hidden_size=H, intermediate_size=inter, num_experts=E,
            )  # fmt: skip
            layers["cutile"] = make_layer(CuTileMxfp4Mxfp8Config(), view)
        except Exception as err:  # noqa: BLE001
            print(f"# cutile unavailable: {str(err).splitlines()[0]}")

    names = ["cutlass", *layers]
    print(
        "| T | "
        + " | ".join(f"{n} ms" for n in names)
        + " | "
        + " | ".join(f"relmax {n}" for n in layers)
        + " |"
    )
    print(
        "| ---: | "
        + " | ".join("---:" for _ in names)
        + " | "
        + " | ".join("---:" for _ in layers)
        + " |"
    )
    for T in _parse_ints(args.tokens):
        x = (torch.randn(T, H, device=device) * 0.5).bfloat16()
        ids, rw = _make_routing(T, E, K, device)

        def base(x=x, ids=ids, rw=rw, T=T):
            return _cutlass_moe(
                x, ids, rw, w1, w2c, s1, s2c, fake, limit,
                ep_size=1, ep_rank=0, out=out[:T],
            )  # fmt: skip

        base_out = base().float().clone()
        denom = base_out.abs().max().clamp_min(1e-6)
        times = {"cutlass": _time_graph(base, iters=args.iters)}
        diffs = {}
        for name, (layer, pack) in layers.items():
            act = MoEActivationPack(
                hidden_states_q=x,
                hidden_states_scale=None,
                topk_ids=ids.to(torch.int32),
                topk_weights=rw,
            )

            def run(layer=layer, pack=pack, act=act):
                return layer(act, pack)

            try:
                got = run().float().clone()
            except Exception as err:  # noqa: BLE001 - report backend failure
                print(
                    f"# {name} failed at T={T}: {type(err).__name__}: "
                    f"{str(err).splitlines()[0]}"
                )
                diffs[name] = float("nan")
                times[name] = float("nan")
                continue
            diffs[name] = ((got - base_out).abs().max() / denom).item()
            times[name] = _time_graph(run, iters=args.iters)
        row = [f"{T}"] + [f"{times[n]:.3f}" for n in names]
        row += [f"{diffs[n]:.3g}" for n in layers]
        print("| " + " | ".join(row) + " |")


# ---------------------------------------------------------------------------
# MoE read bandwidth
# ---------------------------------------------------------------------------


@triton.jit
def _read_kernel(src_ptr, dst_ptr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK + tl.arange(0, BLOCK)
    tl.store(dst_ptr + pid, tl.sum(tl.load(src_ptr + offsets)))


def _bench_read(args: argparse.Namespace, device: torch.device) -> float:
    """Best GB/s over block sizes of a kernel that only reads a large buffer."""
    elements = int(args.read_gib * 2**30) // 4 // 8192 * 8192
    src = torch.ones(elements, dtype=torch.int32, device=device)
    print(f"\n| read {src.nbytes / 2**30:.1f} GiB | block | GB/s |")
    print("| --- | ---: | ---: |")
    best = 0.0
    for block in (1024, 4096, 8192):
        dst = torch.empty(elements // block, dtype=torch.int32, device=device)
        warps = 8 if block > 4096 else 4

        def run(block=block, dst=dst, warps=warps):
            grid = (elements // block,)
            _read_kernel[grid](src, dst, BLOCK=block, num_warps=warps)

        rate = src.nbytes / _time_graph(run, iters=4, repeats=args.repeats) / 1e6
        best = max(best, rate)
        print(f"| triton read | {block} | {rate:.0f} |")
    copy = torch.empty_like(src)
    ms = _time_graph(lambda: copy.copy_(src), iters=4, repeats=args.repeats)
    print(f"| copy, read + write bytes | - | {2 * src.nbytes / ms / 1e6:.0f} |")
    return best


class _Mxfp4Layer(torch.nn.Module):
    """The `RoutedExperts` attributes that `Mxfp4MoEMethod` reads."""

    def __init__(self, num_experts: int) -> None:
        super().__init__()
        from vllm.model_executor.layers.fused_moe.activation import MoEActivation

        self.activation = MoEActivation.SILU
        self.global_num_experts = num_experts
        self.apply_router_weight_on_input = False
        self.expert_map = None
        self.swiglu_limit = None

    def _expert_routing_tables(self) -> None:
        return None


def _uniform_routing(
    active: int, rows_per_expert: int, top_k: int, first_expert: int, device
) -> torch.Tensor:
    """Top-k ids giving each of the `active` experts from `first_expert` exactly
    `rows_per_expert` rows."""
    rows = active * rows_per_expert // top_k
    ids = torch.arange(rows * top_k, device=device).remainder(active) + first_expert
    return ids.to(torch.int32).view(rows, top_k)


def _bench_experts(
    args: argparse.Namespace, device: torch.device, read_gbps: float | None
) -> None:
    """Time the MXFP4 expert kernel that serving would select."""
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.config import (
        FusedMoEConfig,
        FusedMoEParallelConfig,
        RoutingMethodType,
    )
    from vllm.model_executor.layers.quantization.mxfp4 import Mxfp4MoEMethod

    top_k = args.top_k
    actives = _parse_ints(args.active_experts)
    rows_list = _parse_ints(args.rows_per_expert)
    for active in actives:
        if not top_k <= active <= args.experts or args.experts % active:
            sys.exit(f"--active-experts {active} must divide --experts, >= --top-k")
        if any(active * rows % top_k for rows in rows_list):
            sys.exit(f"{active} active experts x rows/expert must divide by --top-k")
    moe_config = FusedMoEConfig(
        num_experts=args.experts,
        experts_per_token=top_k,
        hidden_dim=args.hidden,
        intermediate_size=args.intermediate,
        num_local_experts=args.experts,
        num_logical_experts=args.experts,
        activation=MoEActivation.SILU,
        device=device,
        routing_method=RoutingMethodType.DeepseekV4,
        moe_parallel_config=FusedMoEParallelConfig.make_no_parallel(),
        in_dtype=torch.bfloat16,
        router_logits_dtype=torch.float32,
        moe_backend=args.moe_backend,
        max_num_tokens=max(actives) * max(rows_list) // top_k,
    )
    method = Mxfp4MoEMethod(moe_config)
    layer = _Mxfp4Layer(args.experts)
    with torch.device(device):
        method.create_weights(
            layer,
            args.experts,
            args.hidden,
            args.intermediate,
            torch.bfloat16,
            weight_loader=lambda *_: None,
        )
    w13, w2, _, _ = _make_mxfp4_weights(
        args.experts, args.hidden, args.intermediate, device
    )
    layer.w13_weight.data.copy_(w13)
    layer.w2_weight.data.copy_(w2)
    del w13, w2
    # E8M0 2**-6 keeps the outputs of random FP4 codes finite in BF16.
    layer.w13_weight_scale.data.fill_(121)
    layer.w2_weight_scale.data.fill_(121)
    expert_bytes = sum(p.nbytes for p in layer.parameters()) // args.experts
    method.process_weights_after_loading(layer)
    print(
        f"\nbackend {method.mxfp4_backend.value}, {args.experts} experts resident, "
        f"{expert_bytes / 1e6:.1f} MB of weights and scales each\n"
        "| active experts | rows/expert | rows | ms | weight GB/s | % of read "
        "| ms vs first |\n| ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    )
    for active in actives:
        first_ms = None
        for rows_per_expert in rows_list:
            rows = active * rows_per_expert // top_k
            x = torch.randn(rows, args.hidden, device=device).bfloat16()
            topk_weights = torch.randn(rows, top_k, device=device).softmax(dim=-1)
            # Disjoint expert sets in turn, so their weights are not in L2.
            ids = [
                _uniform_routing(active, rows_per_expert, top_k, first, device).to(
                    method.topk_indices_dtype or torch.int32
                )
                for first in range(0, args.experts, active)
            ]

            def run(x=x, weights=topk_weights, calls=itertools.cycle(ids)):  # noqa: B008
                return method.apply(layer, x, weights, next(calls), None, None)

            out = run()
            if not (torch.isfinite(out).all() and out.any()):
                raise RuntimeError("the experts returned zeros or non-finite values")
            ms = _time_graph(run, iters=args.iters, repeats=args.repeats)
            first_ms = first_ms or ms
            rate = active * expert_bytes / ms / 1e6
            share = f"{100 * rate / read_gbps:.0f}%" if read_gbps else "-"
            print(
                f"| {active} | {rows_per_expert} | {rows} | {ms:.3f} | {rate:.0f} "
                f"| {share} | {ms / first_ms:.2f}x |"
            )


def _bench_moe_bandwidth(args: argparse.Namespace) -> None:
    from vllm.config import KernelConfig, VllmConfig, set_current_vllm_config
    from vllm.v1.worker.workspace import init_workspace_manager

    device = torch.device("cuda", torch.accelerator.current_device_index())
    print(f"# {torch.cuda.get_device_name(device)}")
    kernel_config = KernelConfig(moe_backend=args.moe_backend)
    with set_current_vllm_config(VllmConfig(kernel_config=kernel_config)):
        init_workspace_manager(device)
        read_gbps = args.read_gbps
        if args.only != "experts":
            read_gbps = _bench_read(args, device)
        if args.only != "read":
            _bench_experts(args, device, read_gbps)


# ---------------------------------------------------------------------------
# PCIe SP collectives
# ---------------------------------------------------------------------------


def _pcie_sp_worker(rank: int, world: int, args: argparse.Namespace, port: int):
    torch.accelerator.set_device_index(rank)
    device = torch.device("cuda", rank)
    import torch.distributed as dist

    os.environ["VLLM_FLASHINFER_DSV41_SM120_PCIE_IPC_SP_MAX_TOKENS"] = str(
        max(_parse_ints(args.rows))
    )
    dist.init_process_group(
        "nccl", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world
    )
    try:
        H = args.hidden
        cpu_group = dist.new_group(backend="gloo")
        from vllm.distributed.device_communicators.b12x_pcie_twoshot import (
            all_gather as b12x_ag,
        )
        from vllm.distributed.device_communicators.b12x_pcie_twoshot import (
            reduce_scatter as b12x_rs,
        )
        from vllm.distributed.device_communicators.flashinfer_pcie_ipc_collectives import (  # noqa: E501
            FlashInferPcieIpcCollectives,
        )

        fi = FlashInferPcieIpcCollectives(dist.group.WORLD, device)
        max_rows = max(_parse_ints(args.rows))
        print_rows = []
        for rows in _parse_ints(args.rows):
            x = torch.randn(rows, H, device=device).bfloat16()
            x_all = torch.randn(rows * world, H, device=device).bfloat16()
            ag_out = torch.empty(rows * world, H, dtype=torch.bfloat16, device=device)
            rs_out = torch.empty(rows, H, dtype=torch.bfloat16, device=device)

            def nccl_ag(ag_out=ag_out, x=x):
                dist.all_gather_into_tensor(ag_out, x, group=dist.group.WORLD)
                return ag_out

            def nccl_rs(rs_out=rs_out, x_all=x_all):
                dist.reduce_scatter_tensor(
                    rs_out, x_all, op=dist.ReduceOp.SUM, group=dist.group.WORLD
                )
                return rs_out

            def b_ag(x=x):
                return b12x_ag(cpu_group, world, "bf16", max_rows, x)

            def b_rs(x_all=x_all):
                return b12x_rs(cpu_group, world, "bf16", max_rows, x_all)

            def f_ag(x=x):
                return fi.all_gather(x)

            def f_rs(x_all=x_all):
                return fi.reduce_scatter(x_all)

            ref_ag = nccl_ag().clone()
            ref_rs = nccl_rs().clone()
            t_nccl_ag = _time_graph(nccl_ag, iters=args.iters)
            t_nccl_rs = _time_graph(nccl_rs, iters=args.iters)

            b_ag_out = b_ag()
            b_rs_out = b_rs()
            t_b_ag = (
                _time_graph(b_ag, iters=args.iters)
                if b_ag_out is not None
                else float("nan")
            )
            t_b_rs = (
                _time_graph(b_rs, iters=args.iters)
                if b_rs_out is not None
                else float("nan")
            )
            f_ag_out = f_ag()
            f_rs_out = f_rs()
            t_f_ag = (
                _time_graph(f_ag, iters=args.iters)
                if f_ag_out is not None
                else float("nan")
            )
            t_f_rs = (
                _time_graph(f_rs, iters=args.iters)
                if f_rs_out is not None
                else float("nan")
            )
            d_ag = (
                (b_ag_out.float() - ref_ag.float()).abs().max().item()
                if b_ag_out is not None
                else float("nan")
            )
            d_rs = (
                (b_rs_out.float() - ref_rs.float()).abs().max().item()
                if b_rs_out is not None
                else float("nan")
            )
            d_f_ag = (
                (f_ag_out.float() - ref_ag.float()).abs().max().item()
                if f_ag_out is not None
                else float("nan")
            )
            d_f_rs = (
                (f_rs_out.float() - ref_rs.float()).abs().max().item()
                if f_rs_out is not None
                else float("nan")
            )
            print_rows.append(
                (
                    rows,
                    t_nccl_ag,
                    t_b_ag,
                    t_f_ag,
                    t_nccl_rs,
                    t_b_rs,
                    t_f_rs,
                    d_ag,
                    d_f_ag,
                    d_rs,
                    d_f_rs,
                )
            )
        if rank == 0:
            print(
                "| rows/rank | NCCL AG ms | b12x AG ms | FI AG ms | NCCL RS ms | "
                "b12x RS ms | FI RS ms | diff b12x AG | diff FI AG | diff b12x RS | "
                "diff FI RS |"
            )
            print(
                "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | "
                "---: | ---: |"
            )
            for r in print_rows:
                print(
                    f"| {r[0]} | {r[1]:.4f} | {r[2]:.4f} | {r[3]:.4f} | "
                    f"{r[4]:.4f} | {r[5]:.4f} | {r[6]:.4f} | "
                    f"{r[7]:.3g} | {r[8]:.3g} | {r[9]:.3g} | {r[10]:.3g} |"
                )
    finally:
        dist.destroy_process_group()


def _bench_pcie_sp(args: argparse.Namespace) -> None:
    import torch.multiprocessing as mp

    world = args.world
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    mp.spawn(_pcie_sp_worker, args=(world, args, port), nprocs=world, join=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    bandwidth = sub.add_parser("moe_bandwidth")
    bandwidth.add_argument("--only", choices=("all", "read", "experts"), default="all")
    bandwidth.add_argument("--read-gib", type=float, default=2.0)
    bandwidth.add_argument(
        "--read-gbps", type=float, help="read rate to compare with under --only experts"
    )
    bandwidth.add_argument("--moe-backend", default="auto")
    bandwidth.add_argument("--experts", type=int, default=96, help="resident experts")
    bandwidth.add_argument("--active-experts", default="6,48")
    bandwidth.add_argument("--rows-per-expert", default="1,4,16,64")
    bandwidth.add_argument("--hidden", type=int, default=5120)
    bandwidth.add_argument("--intermediate", type=int, default=2304)
    bandwidth.add_argument("--top-k", type=int, default=6)
    bandwidth.add_argument("--iters", type=int, default=16, help="calls per graph")
    bandwidth.add_argument("--repeats", type=int, default=5)
    bandwidth.set_defaults(func=_bench_moe_bandwidth)

    mhc = sub.add_parser("mhc")
    mhc.add_argument("--hidden", type=int, default=5120)
    mhc.add_argument(
        "--tokens",
        default="1,6,16,32,64,128,256,512,1024,2048,4096,8192",
    )
    mhc.add_argument("--iters", type=int, default=20)
    mhc.set_defaults(func=_bench_mhc)

    ep = sub.add_parser("moe_ep")
    ep.add_argument("--world", type=int, default=4)
    ep.add_argument("--experts", type=int, default=384)
    ep.add_argument("--hidden", type=int, default=5120)
    ep.add_argument("--intermediate", type=int, default=2304)
    ep.add_argument("--top-k", type=int, default=6)
    ep.add_argument("--transport", default="auto")
    ep.add_argument(
        "--tokens", default="6,24,64,128,192,224,256,384,512,1024,2048,4096"
    )
    ep.add_argument("--iters", type=int, default=10)
    ep.set_defaults(func=_bench_moe_ep)

    ep_cutedsl = sub.add_parser("moe_ep_cutedsl")
    ep_cutedsl.add_argument("--world", type=int, default=4)
    ep_cutedsl.add_argument("--experts", type=int, default=384)
    ep_cutedsl.add_argument("--hidden", type=int, default=5120)
    ep_cutedsl.add_argument("--intermediate", type=int, default=2304)
    ep_cutedsl.add_argument("--top-k", type=int, default=6)
    ep_cutedsl.add_argument(
        "--tokens", default="6,24,64,128,192,224,256,384,512,1024,2048,4096"
    )
    ep_cutedsl.add_argument("--iters", type=int, default=10)
    ep_cutedsl.set_defaults(func=_bench_moe_ep_cutedsl)

    local = sub.add_parser("moe_local")
    local.add_argument("--experts", type=int, default=384)
    local.add_argument("--hidden", type=int, default=5120)
    local.add_argument("--intermediate", type=int, default=2304)
    local.add_argument("--top-k", type=int, default=6)
    local.add_argument("--tokens", default="1,6,16,64,256,1024,4096,8192")
    local.add_argument("--backends", default="sm12x_cutedsl,cutile")
    local.add_argument("--iters", type=int, default=10)
    local.set_defaults(func=_bench_moe_local)

    sp = sub.add_parser("pcie_sp")
    sp.add_argument("--world", type=int, default=4)
    sp.add_argument("--hidden", type=int, default=5120)
    sp.add_argument("--rows", default="6,24,128,1024")
    sp.add_argument("--iters", type=int, default=20)
    sp.set_defaults(func=_bench_pcie_sp)

    args = parser.parse_args()
    if not torch.cuda.is_available():
        sys.exit("CUDA is required")
    args.func(args)


if __name__ == "__main__":
    main()
