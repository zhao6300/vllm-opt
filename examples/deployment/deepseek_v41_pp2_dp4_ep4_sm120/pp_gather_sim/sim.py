# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Timing model of the PP stage boundary under PCIe copy engines, per step.

`P` bytes of whole tensors cross from stage 0 to stage 1, both with `tp` ranks:

- chunk-nccl: each rank sends P/tp to its partner, then stage 1 all-gathers
  with NCCL on its main stream.
- chunk-ce: as above, but the all-gather runs on copy engines on a side stream
  (`VLLM_PP_COPY_ENGINE_TP_GATHER=1`).
- full: each rank sends all P bytes to its partner; nothing to gather.

Every GPU moves `--link-gbps` in each direction. With `--cross-gbps`, the two
stages sit on different sockets and all pairs share that bandwidth. Contention
with the stages' own collectives is not modelled.
"""

import argparse

MODES = ("chunk-nccl", "chunk-ce", "full")


def times_ms(mode, payload, link, cross, tp, nccl_us, barrier_us):
    """(arrival, serial, sender): when the data is usable on stage 1 after
    stage 0 starts sending, the time added to stage 1's main stream, and how
    long stage 0's send buffer stays busy."""

    def ms(nbytes, gbps):
        return nbytes / (gbps * 1e9) * 1e3

    if mode == "full":
        arrival = max(ms(payload, link), ms(tp * payload, cross) if cross else 0)
        return arrival, 0.0, arrival
    first = max(ms(payload / tp, link), ms(payload, cross) if cross else 0)
    gather = ms(payload * (tp - 1) / tp, link)
    if mode == "chunk-nccl":
        return first, nccl_us / 1e3 + gather, first
    return first + barrier_us / 1e3 + gather, 0.0, first


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tp", type=int, default=4)
    p.add_argument("--link-gbps", type=float, nargs="+", default=[25, 50])
    p.add_argument(
        "--cross-gbps",
        type=float,
        nargs="+",
        default=[0, 40],
        help="inter-socket bandwidth between the stages; 0: same switch",
    )
    p.add_argument(
        "--tokens",
        type=int,
        nargs="+",
        default=[48, 288, 2048, 8192],
        help="rows per step",
    )
    p.add_argument(
        "--token-bytes",
        type=int,
        default=4 * 5120 * 2,
        help="whole tensors per row (hc_mult x hidden x bf16)",
    )
    p.add_argument("--nccl-us", type=float, default=33, help="NCCL all-gather latency")
    p.add_argument("--barrier-us", type=float, default=30, help="TP host barrier")
    p.add_argument(
        "--slack-ms",
        type=float,
        default=5,
        help="stage 1's remaining work when stage 0 starts sending",
    )
    args = p.parse_args()

    print(
        f"tp={args.tp} slack={args.slack_ms}ms; per mode: arrival / serial / sender "
        "(ms), then stage 1's stall = max(0, arrival - slack) + serial"
    )
    for link in args.link_gbps:
        for cross in args.cross_gbps:
            where = f"cross-socket {cross:g} GB/s" if cross else "same switch"
            print(f"\nlink {link:g} GB/s, {where}")
            print(f"{'rows':>6s} {'MiB':>6s} " + " ".join(f"{m:>27s}" for m in MODES))
            for rows in args.tokens:
                payload = rows * args.token_bytes
                cells = []
                for mode in MODES:
                    arrival, serial, sender = times_ms(
                        mode,
                        payload,
                        link,
                        cross,
                        args.tp,
                        args.nccl_us,
                        args.barrier_us,
                    )
                    stall = max(0.0, arrival - args.slack_ms) + serial
                    cells.append(
                        f"{arrival:5.1f}/{serial:4.1f}/{sender:4.1f} ={stall:5.1f}"
                    )
                print(
                    f"{rows:6d} {payload / 2**20:6.1f} "
                    + " ".join(f"{c:>27s}" for c in cells)
                )


if __name__ == "__main__":
    main()
