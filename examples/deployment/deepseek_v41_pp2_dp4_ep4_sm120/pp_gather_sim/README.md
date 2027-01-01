# PCIe copy engine 下 PP 边界的传输时间模型

比较每步三种做法：切块后在 stage 1 用 NCCL all-gather（`chunk-nccl`，默认）、切块后
用 copy engine gather（`chunk-ce`，`VLLM_PP_COPY_ENGINE_TP_GATHER=1`）、直接发完整
tensor（`full`，代码里没有这个开关）。纯 Python，按带宽和固定延迟计算，不需要 GPU。

```bash
python sim.py                     # 默认 25/50 GB/s，同一交换机和跨 socket 40 GB/s
python sim.py --link-gbps 50 --cross-gbps 40 --slack-ms 0
```

`--slack-ms` 是 stage 0 开始发送时 stage 1 上一步还剩多少计算。默认参数下的结论：

- slack 为 0（stage 1 在等数据）且同一交换机时，三种耗时基本相同，都约等于 P / 链路带宽。
- 有 slack 时，两种 copy engine 做法能把传输藏进去，`chunk-nccl` 的 all-gather 藏不掉。
- 跨 socket 时 `full` 有 4P 要过 socket 间链路，大 batch 明显更慢。

链路带宽、跨 socket 带宽和 barrier 耗时都是假设值，没有实测；也没有模拟各 stage
自身集合通信对 PCIe 的争用，以及 barrier 对 CPU 侧的影响。
