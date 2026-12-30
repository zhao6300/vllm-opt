# DSv4.1 SM120 线上 b12x DMA / side-stream / DP pipeline 分析记录

记录时间：2026-12-30。对象是当前线上部署（PP2 × TP2 × DP2 × EP4，8 × RTX PRO
5000 72GB SM120，纯 PCIe），不是本目录 `serve.sh` 默认的 PP2 × TP1 × DP4。
目的是把 2048/8192 prefill 图、chunked AR side stream、b12x DMA 和 DP pipeline
的实测与结论集中下来，方便后续 A/B 接着改。

## 1. 拓扑与当前线上参数

`CUDA_VISIBLE_DEVICES=0,1,4,5,2,3,6,7`，日志里的 parallel topology：

- TP 组（world 2）：GPU0↔1、2↔3、4↔5、6↔7，NODE 对。
- DP 组（world 2）：GPU0↔4、1↔5、2↔6、3↔7，跨 NUMA 的 SYS 对。
- EP 组（world 4）：{0,1,4,5} 与 {2,3,6,7}，TP × DP。
- PP 边界：stage 0 = layers 0–19，stage 1 = layers 20–39 + DSpark，跨 SYS 对。
- `VLLM_DSV41_DP_SEQUENCE_PARALLEL=0`：每个 TP rank 持有整批 token，TP 侧
  wo_b / MoE / Engram 输出以 TP all-reduce 结束。

线上进程 PID 850916（`vllm-dsv41-20261230-070444.log`）关键参数：

```
--pipeline-parallel-size 2 --tensor-parallel-size 2 --data-parallel-size 2
--enable-expert-parallel --max-num-seqs 96 --max-num-batched-tokens 8192
--max-model-len 1048576 --kv-cache-dtype nvfp4_ds_mla --block-size 64
--gpu-memory-utilization 0.9 --speculative-config dspark (5 drafts)
--compilation-config {max_prefill_cudagraph_capture_tokens: 2048, ...}

VLLM_DSV41_CHUNKED_AR_TOKENS=2048
VLLM_DSV41_CHUNKED_AR_CHUNKS=2
VLLM_DSV41_CHUNKED_AR_MOE_SPLIT=0.7,0.3
VLLM_DSV41_CHUNKED_AR_WO_B_SPLIT=0.2,0.8
VLLM_DSV41_CHUNKED_AR_STREAM_PRIORITY=0
VLLM_DSV41_CHUNKED_AR_DP_PIPELINE=1
VLLM_ALLREDUCE_USE_B12X_PCIE_DMA=1
VLLM_ALLREDUCE_B12X_PCIE_DMA_MIN_BYTES=15728640       # 15 MiB
VLLM_ALLREDUCE_B12X_PCIE_DMA_MAX_BYTES=83886080       # 80 MiB
VLLM_ALLREDUCE_B12X_PCIE_DMA_EAGER_MIN_BYTES=83886081 # > MAX：eager 不走 DMA
VLLM_ALLREDUCE_B12X_PCIE_DMA_REPLAY_MAX_BYTES=0
VLLM_ALLREDUCE_B12X_PCIE_DMA_SIDE_STREAM_ONLY=1
VLLM_ALLREDUCE_USE_B12X_PCIE=0                        # oneshot 关
VLLM_DP_EAGER_PAD_TOKENS=2048
VLLM_PP_TRANSPORT=copy_engine
VLLM_PP_COPY_ENGINE_TP_GATHER=1
VLLM_PP_RECV_SIDE_STREAM=0
VLLM_PP_SEND_BUFFERS=2
VLLM_PP_MICROBATCH_BALANCE=1
VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD=256
VLLM_FLASHINFER_DSV41_SM120_CAKE=1 / CAKE_MAX_TOKENS=384
VLLM_FLASHINFER_DSV41_SM120_B12X_MHC=1 / MAX_TOKENS=16
VLLM_FLASHINFER_DSV41_SM120_B12X_WO_PROJ=1             # MAX_TOKENS 默认 512
VLLM_FLASHINFER_DSV41_SM120_MEGA_MHC=1 / MAX_TOKENS=8192
VLLM_FLASHINFER_DSV41_SM120_FUSED_INDEXER_TOPK=1 / MAX_ROWS=576
VLLM_FLASHINFER_DSV41_SM120_FUSED_INDEXER_TOPK_PREFILL=1
VLLM_FLASHINFER_DSV41_SM120_CAKE_MAX_TOKENS=384
VLLM_ADAPTIVE_VERIFICATION_*（env 设了，但 speculative_config 未开，空转）
```

`VLLM_FLASHINFER_DSV41_SM120_B12X_PCIE_AG/RS/SP` 未设（正确，见 §3）。

## 2. all-reduce 分派顺序与 stream 规则

`vllm/distributed/device_communicators/cuda_communicator.py::all_reduce`：

1. `fi_ar_comm`（FlashInfer 普通 AR）：TP2 上 `world_size=2` 被禁用。
2. symm mem / quick reduce：SM120 不可用。
3. `b12x_pcie_ar_comm`（oneshot）：`VLLM_ALLREDUCE_USE_B12X_PCIE=0`，未初始化。
4. `b12x_pcie_dma_ar_comm`：要求
   `(not side_only or self._on_side_stream())` 且 `should_use(input_)`。
5. `fi_pcie_ipc_ar_comm`：要求 `not self._on_side_stream()` 且 shape 支持
   （TP2、hidden=5120、bf16、2D contiguous、行数 ≤ max_tokens=768，即 7.5 MiB）。
6. aiter / `ca_comm`（CUSTOM，`max_size = 8 MiB`，world_size=2 可用）/ symm_mem。
7. `pynccl_comm.all_reduce`（PYNCCL；在绑定了独立 communicator 的 stream 上用
   该 stream 的 communicator）。

`_on_side_stream()` = `pynccl_comm.on_bound_stream()`，即当前 stream 是否被
`bind_stream`。TP 组目前绑定过的 stream 只有 `ChunkedAllReduce.stream`（和
Engram lookahead 的 `engram_kv_stream`，当前未开）。`_moe_pipeline_stream`
绑定的是 DP 组 pynccl，不影响 TP 的 `_on_side_stream()`。

由此：

- **主 stream（decode、非 chunked 的小 prefill）**：DMA 被 `SIDE_STREAM_ONLY=1`
  排除；≤768 行走 FI PCIe IPC，否则 CUSTOM（<8 MiB）→ PYNCCL。
- **side stream（`chunked.stream`，≥2048 token 的 chunked AR）**：FI PCIe IPC
  被显式跳过（单 stream workspace 不能服务并发 stream）。`EAGER_MIN=83886081`
  拒绝所有 eager DMA 后，<8 MiB 走 CUSTOM，≥8 MiB 走 PYNCCL。
- **graph 捕获/重放**：`B12xPcieDmaAllReduce.should_use` 的 eager gate 是
  `not torch.cuda.is_current_stream_capturing() and nbytes < eager_min_bytes`。
  捕获时 `capturing=True`，EAGER_MIN 不生效；重放执行图里捕获的 DMA kernel。
  因此 `EAGER_MIN > MAX` 的效果是 **只禁用 eager DMA，保留 graph DMA**。

默认值注意：`VLLM_ALLREDUCE_B12X_PCIE_DMA_EAGER_MIN_BYTES` 默认 0；
`VLLM_ALLREDUCE_B12X_PCIE_DMA_REPLAY_MAX_BYTES` 默认 8 MiB，小于
`MIN_BYTES=15 MiB` 时 `_maybe_prepare_replay` 直接返回 False，eager 走最慢的
直接 launch ring。

## 3. 实测数据

### 3.1 TP2 NODE 对（GPU4↔5）all-reduce，median µs

`/workspace/test/b12x_allreduce/bench_b12x_live/results.txt`（服务空闲时测，graph/eager）。FI = FlashInfer
PCIe IPC，CUSTOM = ca_comm，DMA = b12x `DmaAllReduce`，oneshot = b12x
`AllReduce`。

| rows | 大小 | NCCL graph | FI graph | CUSTOM graph | DMA graph | NCCL eager | DMA eager |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 6 | 60 KB | 24.1 | **12.4** | 14.6 | 29.3 | 42.2 | 374.0 |
| 24 | 240 KB | 31.2 | **14.2** | 22.0 | 32.6 | 49.0 | 335.8 |
| 128 | 1.25 MiB | 64.7 | **45.9** | 66.1 | 60.6 | 103.6 | 335.5 |
| 384 | 3.75 MiB | 144.7 | 129.1 | 174.3 | **126.2** | 173.3 | 564.5 |
| 768 | 7.5 MiB | 263.3 | 238.9 | 325.3 | **238.5** | 280.4 | 569.0 |
| 1024 | 10 MiB | 347.0 | — | — | **318.4** | 364.4 | 569.8 |
| 2048 | 20 MiB | 675.4 | — | — | **639.4** | 690.2 | 706.9 |
| 8192 | 80 MiB | **2616.2** | — | — | 2663.7 | **2630.1** | 2693.4 |

oneshot（只在 24/384 行测了）：graph 20.7 / 188.4，eager 127.6 / 290.7，均慢于
FI/CUSTOM，`USE_B12X_PCIE=0` 正确。

结论：

- decode 尺寸（≤576 行）FI PCIe IPC 最快；DMA 只在 384 行附近快 2%，576 行与
  FI 持平（~238 µs）。
- graph DMA 在 5–31 MiB chunk 上比 NCCL 快 5–13%；约 **46 MiB**（~4700 行）
  与 NCCL 交叉，56–64 MiB 时略慢 0.6–1%，80 MiB 慢 1.8%。
- **eager DMA 在所有尺寸都慢于 NCCL**（335–570 µs 固定开销），20 MiB +2.4%、
  80 MiB +2.4%、10 MiB +56%、3.75 MiB +226%。

### 3.2 EP4 b12x AG/RS（当前 FlashInfer 0.7.8 栈）

EP 组 world 4，graph median µs：

| rows | RS NCCL | RS b12x | AG NCCL | AG b12x |
| ---: | ---: | ---: | ---: | ---: |
| 6 | 60.6 | 62.8 | 57.8 | 79.9 |
| 24 | **79.5** | 332.1 | **75.5** | 412.4 |
| 128 | **145.4** | 1268.8 | **142.2** | 1960.0 |
| 1024 | **930.0** | 9293.9 | **932.2** | 9525.5 |

eager 更差；正确性 maxdiff：TP 0、AG 0、RS 4.9e-4。与 TIMING.md §11.6/§11.7
（2026-12-02/03，FlashInfer 0.7.6 era）的“b12x AG/RS 更快”相反，当前栈上
AG/RS 慢 4–14×，保持不设。

### 3.3 Copy engine vs DMA vs NCCL（5 / 20 / 80 MiB）

- NODE 对（GPU4↔5）：CE 单向 ~36 GB/s（147.2 / 576.3 / 2389.5 µs）；CE 双向
  满 ~63 GB/s（162.0 / 662.4 / 2649.8 µs）；CE 双向半（TP gather 形态）
  79.4 / 327.1 / 1324.0 µs；DMA graph 163.0 / 639.8 / 2651.9 µs；NCCL graph
  184.7 / 673.3 / 2618.6 µs。
- SYS 对（GPU0↔4）：CE 单向 ~33 GB/s（175.9 / 638.8 / 2635.2 µs）；CE 双向
  ~54.5 GB/s（183.4 / 769.3 / 3118.0 µs）；DMA graph 189.2 / 743.0 / 3101.1 µs；
  NCCL graph 189.9 / 683.4 / 2649.3 µs（跨 NUMA 上 NCCL 更快）。
- PP copy-engine 20 MiB tensor：stage0 send N/2 SYS ~322 µs；stage1 recv + TP
  gather NODE ~327 µs（串行 ~650 µs）vs DMA all-reduce 640 µs。

## 4. chunked AR 尺寸与 DP 混合步

`ChunkedAllReduce`（`vllm/models/deepseek_v41/nvidia/ops/chunked_all_reduce.py`）
按 128 行对齐切分。`VLLM_DSV41_CHUNKED_AR_TOKENS=2048` 时：

| tokens | MoE chunks (0.7/0.3) | wo_b chunks (0.2/0.8) |
| ---: | --- | --- |
| 1024（若降阈值） | 768 (7.5 MiB) + 256 (2.5 MiB) | 256 + 768 |
| 2048 | 1536 (15 MiB) + 512 (5 MiB) | 512 + 1536 |
| 4096 | 2944 (28.75 MiB) + 1152 (11.25 MiB) | 896 (8.75 MiB) + 3200 (31.25 MiB) |
| 8192 | 5760 (56.25 MiB) + 2432 (23.75 MiB) | 1664 (16.25 MiB) + 6528 (63.75 MiB) |

DP 下 `_chunked_ffn`（`vllm/models/deepseek_v41/nvidia/model.py`）用
`max(dp_tokens)` 判断是否 chunk，所以混合步里 decode rank 也会进 chunked 路径。
`dp_chunk_bounds` 对行数不够切成 2 份的 rank 用重复最后一行补齐：例如 decode
rank 48 行 → `[(0,48),(47,48)]`，即 48 行 + 1 行重复行（`sum(sizes)` 比
`sum(dp_tokens)` 多 1）。

### 4.1 混合步为什么没吃到 DMA

1. **prefill >2048 的混合步是 eager**：`max_prefill_cudagraph_capture_tokens=2048`，
   `cudagraph_manager.dispatch` 对 >2048 返回 NONE，`synced_cg_mode =
   min(NONE, FULL) = NONE`，各 rank 按自己的 token 数 eager（4096/8192 与 48）。
   `EAGER_MIN_BYTES=83886081 > MAX_BYTES` 让 `should_use` 拒绝所有 eager 调用，
   所以混合 eager 步里 DMA 一次都不用；prefill rank 的 ≥8 MiB chunk 仍走 PYNCCL。
2. **decode rank 的 chunk 太小**：48 行（0.47 MiB）+ 1 行（10 KB），远小于
   MIN=15 MiB（也小于 5 MiB）；即使开 eager DMA 也轮不到，side stream 上 FI IPC
   被跳过，走 CUSTOM（24 行 CUSTOM 22 µs vs FI 14 µs，旧版也有）。
3. **DP 锁步**：每层 MoE 的 DP `all_gatherv`/`reduce_scatterv` 要等 prefill rank
   的 chunk；decode rank 自己的 TP AR 不在关键路径。chunk 1 的重复行让 decode
   rank 为 1 行参与一次完整 DP dispatch/combine（prefill chunk1 11.25/23.75 MiB
   跨 SYS PCIe），旧逻辑已有。
4. **DP pipeline 在混合步通常不生效**：`can_pipeline_chunks(min(dp_tokens))`
   要求 `min > max(SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD=256,
   SHARED_EXPERTS_STREAM_DECODE_TOKEN_THRESHOLD=256)`，且
   `sum(map(sum, sizes)) == sum(dp_tokens)` 拒绝重复行。16 并发时 decode rank
   只有 48 行（8 reqs × 6），两条都不满足；要到 decode rank >256 行
   （约 >42 reqs/rank，`chunk_bounds` 给出 2 个不重复 chunk）才启用。

### 4.2 唯一吃到 graph DMA 的混合步：2048 PIECEWISE 图

prefill ≤2048 且 DP padding 后两边都是 2048（如 prefill 2048 + decode 48：
`dp_padding_waste = 2*2048 - (2048+48) = 2000 < VLLM_DP_EAGER_PAD_TOKENS=2048`，
不触发 eager）。`num_tokens_across_dp_full[:] = 2048`，两边
`dp_tokens=[2048,2048]`，chunk 1536（15 MiB）+ 512（5 MiB）；graph 捕获时
DMA 走 `capturing=True` 分支 → 15 MiB chunk graph DMA，5 MiB chunk 因
`MIN=15 MiB` 仍走 CUSTOM（`MIN=5242880` 后也 graph DMA）。同时 min=2048>256、
无重复行，DP pipeline 也在这个图里跑。收益体现为 prefill 步变快，decode 请求
搭车。

同 rank 混合 batch（prefill chunk + decode 请求同一步）只要总 token >2048
（如 2048+48=2096）就超过图上限 → eager，同样没有 DMA。

## 5. 两次回归的根因与修复

### 5.1 05:57 启动（commit 1675fb5e68 + 63a66628c1，新 env）

当时生效：`USE_B12X_PCIE_DMA=1`、`MIN=15 MiB`、`MAX=80 MiB`、
`SIDE_STREAM_ONLY=1`、**`EAGER_MIN` 未设 → 默认 0**、`REPLAY_MAX_BYTES` 未设 →
默认 8 MiB（< MIN，replay 关闭）、`DP_PIPELINE=1`。

- **prefill 退化主因**：>2048 token 的 prefill 是 eager，side stream 的 ≥15 MiB
  chunk 走 eager DMA（直接 launch ring，无 replay），TP2 上比 NCCL 慢；同时 DMA
  用 copy engine，与 PP copy-engine transport（`VLLM_PP_TRANSPORT=copy_engine`、
  `VLLM_PP_COPY_ENGINE_TP_GATHER=1`，≥1024 token 做 TP gather）抢 CE/PCIe。
- **DP pipeline**：默认关、README 明确“It has not run on GPUs”；新开 DP NCCL
  communicator + `pipeline_stream`，`MoEChunkPipeline` 先发所有 chunk 的
  dispatch（combine 0 排在 dispatch 1 后），`reduce_chunk` 多 `.contiguous()`、
  `+ shared`、`out.copy_()`，`pipeline.allocate` 每层每 chunk 新分配 combine
  buffer（8192 token + DP2：chunk0 约 112.5 MiB、chunk1 约 47.5 MiB）。
- **KV cache**：7,245,154（03:22 旧）→ 7,188,802（05:57，-0.78%）；06:27 关
  pipeline（MIN=5 MiB、graph-only）时 7,242,777；06:50 关 DMA、开 pipeline 时
  7,189,991 → 主要掉的是 pipeline 的额外 NCCL communicator/缓冲，DMA 只占约
  1.2K tokens。warmup 峰值 2.58 → 2.64 GiB，reservation 3.74 → 3.88 GiB。
- **decode**：纯 decode（≤498 行 FULL 图）代码路径没变；日志 16 并发 decode
  吞吐新旧基本一致（新 1150→1739 / 1346→1563 / 1548→1501 tokens/s，旧
  1259→1771 / 1477→1669 / 1576）。decode 下降来自混合步被慢的 prefill rank
  拖住（DP 锁步 + PP 交接）、PP CE 被 DMA 抢占产生气泡、KV cache 少 0.78%。

### 5.2 07:04 启动（`EAGER_MIN=83886081`，graph-only DMA）

prefill 恢复/提升（eager DMA 关闭），decode 不变（符合预期：decode 走主 stream
FI IPC，不碰 chunked/DMA）。当前仍开着 `DP_PIPELINE=1` 和 `MIN=15 MiB`。

## 6. decode 侧可调项（当前未开或未验证）

- **自适应投机验证**：`VLLM_ADAPTIVE_VERIFICATION_*` env 已设
  （`ONLINE_INTERVAL=1024`、`FILL_PADDING=1`、`PP_RELAY_LAG=1`），但
  `--speculative-config` 没有 `"enable_adaptive_verification": true`，实际关闭。
  PLAN.md P0-2 估计 60 并发 +4–7%、96 并发 +11%，PP2 支持已实现但 A/B 未做；
  低并发可能不如固定 5 draft。
- **`CAKE_MAX_TOKENS=384`**：96 seqs × 6 = 576 行会拆成 384+192 两次 launch；
  TIMING.md §11.12 测 cap 640 一次覆盖 576 行（58.8 µs），代价约 0.68 GB
  显存/KV（cap 384≈1.0 GB，cap 640≈1.68 GB）。>64 reqs/rank 才有效。
- **`B12X_WO_PROJ_MAX_TOKENS=512`**（默认）：96 并发 576 行 >512 退回 stock WO
  （TIMING.md §11.2 stock 在 512 行慢 1.23×）；可设 576/1024 覆盖。
- **`VLLM_SHARED_EXPERTS_STREAM_DECODE_TOKEN_THRESHOLD`** 未设（回落 256）：
  16 并发 48 行已 overlap，>42 reqs/rank 才关；PLAN.md P0-1 之前 A/B 无显著
  收益，优先级低。
- **`--kernel-config '{"sparse_indexer_topk_backend":"per_row"}'`**：TIMING.md
  §6.1 在 128k 下 6 行 97.9→37.5 µs、24 行 236.7→54.6 µs；16k 冷 prefill 代价
  +40 ms（2.7%），短上下文收益小。当前默认 persistent。
- **`VLLM_PP_STEP_PROFILE_INTERVAL=100`**：先量 stage 0/1 的
  `execute/token_wait/recv_wait/sample/draft` 再调。
- 不要动：`B12X_PCIE_AG/RS`（当前栈慢 4–14×）、`USE_B12X_PCIE=0`、
  `B12X_MHC_MAX_TOKENS=16`（T≥32 b12x mHC 慢 1.2–6×）、
  `VLLM_PP_NUM_MICROBATCHES=3`（README/TIMING 说 TPOT 会涨）。

## 7. 把 `max_prefill_cudagraph_capture_tokens` 提到 8192

目标：让 2048–8192 的 prefill 步从 eager 变成 PIECEWISE 图，side stream 的
chunked AR 用 graph DMA；同时 eager 仍完全不走 DMA。

### 7.1 需要同步改的参数

| 参数 | 建议 | 原因 |
| --- | --- | --- |
| `max_prefill_cudagraph_capture_tokens` | `8192` | 2048–8192 prefill 进图，side stream 才能 graph DMA |
| `max_num_batched_tokens` | 保持 `8192` | 必须 ≥ 图上限；否则被 `min(max_prefill, max_num_tokens)` 截断 |
| `VLLM_DP_EAGER_PAD_TOKENS` | `2048 → 4096` | 8192 图下 dp2 waste 最大 8191；盈亏平衡 ~4.4–5k 行（TIMING §5.17），4096 让 waste 2048–4095 的步留在图里；8192 vs 48（waste 8144）仍 eager，decode rank 不被 pad 到 8192。可再 A/B 5500 |
| `VLLM_ALLREDUCE_B12X_PCIE_DMA_MIN_BYTES` | `5242880` (5 MiB) | 覆盖 512 行/5 MiB chunk（2048 步）；若 `CHUNKED_AR_TOKENS=1024` 再降到 `2621440` |
| `VLLM_ALLREDUCE_B12X_PCIE_DMA_MAX_BYTES` | `46137344` (44 MiB) 或 `50331648` (48 MiB) | TP2 graph DMA 在 ~46 MiB 与 NCCL 交叉；8192 步的 5760/6528 行（56.25/63.75 MiB）落回 PYNCCL；同时减小 DMA ring 显存 |
| `VLLM_ALLREDUCE_B12X_PCIE_DMA_EAGER_MIN_BYTES` | 保持 `83886081`（> MAX） | eager 永不进 DMA |
| `VLLM_ALLREDUCE_B12X_PCIE_DMA_SIDE_STREAM_ONLY` | 保持 `1` | 主 stream decode 保持 FI PCIe IPC |
| `VLLM_ALLREDUCE_USE_B12X_PCIE` | 保持 `0` | oneshot 慢于 FI/CUSTOM |
| `VLLM_DSV41_CHUNKED_AR_DP_PIPELINE` | A/B `1` vs `0` | 8192 图里 2048–8192 会跑 pipeline（min>256 且无重复行）；额外 DP side stream 收益 vs 0.75% KV cache 和未验证风险 |
| `VLLM_DSV41_CHUNKED_AR_TOKENS` | 保持 `2048`，可 A/B `1024` | 1024 可把 side-stream AR 扩展到 1024–2048 步（1024 行已超 FI IPC 768 行上限）；chunk 768+256 行（7.5+2.5 MiB），需配 `MIN_BYTES=2621440` |
| `VLLM_DSV41_CHUNKED_AR_STREAM_PRIORITY` | 保持 `0`，可选 `-1` | 对 graph DMA（CE）影响小，对落回 PYNCCL 的 chunk（SM kernel）可能有用 |

### 7.2 8192 图的 DSv4.1 副作用

- **图数量 31 → 54**（`prefill_cudagraph_capture_grid(8192)`：1024 以上每 256
  一档，6144…8192）。当前 31 PIECEWISE + 48 FULL 捕获耗时 27.9 s，8192 会明显
  更久，graph pool 峰值按 8192 token 激活算。
- **`DecoderReplayCudaGraphManager`**（`vllm/models/deepseek_v41/nvidia/
  decoder_replay_cudagraph.py:32,71`）：`input_buffers` 按
  `max_cudagraph_capture_size` 分配。8192 时 hidden 80 MiB + residual
  （hc_mult=4）320 MiB ≈ **400 MiB**，2048 时约 100 MiB，多 ~300 MiB 常驻显存；
  replay 图尺寸到 `min(8192, 96×128=12288)=8192`。可用
  `decoder_replay_cudagraph_capture_sizes` 显式限到 2048（如
  `[1,2,4,8,16,32,64,128,256,512,1024,1536,2048]`），更大的 replay batch 走
  eager。
- **`_skip_tail_min_remaining` 被关闭**（`vllm/models/deepseek_v41/nvidia/
  model_state.py:216-255`）：`max_graph_tokens = max_cudagraph_capture_size`，
  `min_cut_step = 8192`（DSpark `max_num_new_slots_for_drafting=0`），
  `window=128`；`min_cut_step <= max_graph_tokens + window` 时返回 None。
  2048 返回 2304（启用），8192 时 `8192 <= 8320` → 关闭；长 prompt 离尾部较远
  的 prefill chunk 不再走“replay 1 行”的 skip-tail。要保留需 max graph
  < 8064（如 7936），但 >7936 的步会 eager。
- **显存/KV cache**：观察 `GPU KV cache size`、`Memory after warmup`；必要时
  `gpu_memory_utilization` 0.9 → 0.92–0.95（0.9 下已有 `expandable_segments`
  OOM mapping 警告），或显式 `prefill_cudagraph_capture_token_sizes` 用粗网格
  （如 `[2048, 3072, 4096, 5120, 6144, 7168, 8192]` 或
  `[2048, 4096, 6144, 8192]`），注意列表最大值不能超过
  `max_prefill_cudagraph_capture_tokens`。
- **PP copy-engine 争抢**：`VLLM_PP_COPY_ENGINE_TP_GATHER=1` 与 graph DMA 都在
  TP NODE 对用 CE；若 DMA 收益被吃掉，A/B `VLLM_PP_COPY_ENGINE_TP_GATHER=0`。

### 7.3 不用改的

- `VLLM_DSV41_CHUNKED_AR_CHUNKS=2`、`MOE_SPLIT=0.7,0.3`、`WO_B_SPLIT=0.2,0.8`：
  chunk 尺寸随 token 数缩放。
- `MEGA_MHC_MAX_TOKENS=8192`（已覆盖）、`B12X_MHC_MAX_TOKENS=16`、
  `B12X_WO_PROJ_MAX_TOKENS=512`（prefill >512 本来走 stock）、
  `FUSED_INDEXER_TOPK_PREFILL_MIN_KEYS=8192` / `MIN_ROWS=64` /
  `CANDIDATES=1`（已设）、`CAKE_MAX_TOKENS=384`（decode）。
- `VLLM_PP_SEND_BUFFERS=2` 按 `max_num_batched_tokens=8192` 分配，与图上限无关；
  `VLLM_PP_COPY_ENGINE_TP_GATHER_MIN_TOKENS=1024` 已覆盖；
  `VLLM_PP_RECV_SIDE_STREAM=0` 不变（cooperative kernel 下会被忽略）。

## 8. 推荐配置与 A/B 计划

推荐起点（“side stream 收益最大化 + eager DMA 零损失”）：

```
--compilation-config '{"max_prefill_cudagraph_capture_tokens": 8192, ...}'
--max-num-batched-tokens 8192

VLLM_DP_EAGER_PAD_TOKENS=4096
VLLM_ALLREDUCE_USE_B12X_PCIE_DMA=1
VLLM_ALLREDUCE_B12X_PCIE_DMA_SIDE_STREAM_ONLY=1
VLLM_ALLREDUCE_B12X_PCIE_DMA_EAGER_MIN_BYTES=83886081
VLLM_ALLREDUCE_B12X_PCIE_DMA_REPLAY_MAX_BYTES=0
VLLM_ALLREDUCE_B12X_PCIE_DMA_MIN_BYTES=5242880
VLLM_ALLREDUCE_B12X_PCIE_DMA_MAX_BYTES=46137344
VLLM_ALLREDUCE_USE_B12X_PCIE=0
VLLM_DSV41_CHUNKED_AR_TOKENS=2048
VLLM_DSV41_CHUNKED_AR_DP_PIPELINE=1   # 与 0 做 A/B
```

A/B 顺序（每次重启单变量）：

1. 基线：当前 07:04 配置（2048 图、MIN=15 MiB、EAGER_MIN=83886081、
   DP_PIPELINE=1）。
2. 8192 图 + `DP_EAGER_PAD_TOKENS=4096` + `MIN=5242880` + `MAX=46137344`，
   `DP_PIPELINE=0`（排除 pipeline 变量）。
3. 同 2，`DP_PIPELINE=1`（看额外 side stream 是否值得 0.75% KV）。
4. 同 2/3，`VLLM_DSV41_CHUNKED_AR_TOKENS=1024` + `MIN=2621440`（扩展 side
   stream 到 1024–2048 步）。
5. 可选：`DP_EAGER_PAD_TOKENS=5500`；`STREAM_PRIORITY=-1`；
   `VLLM_PP_COPY_ENGINE_TP_GATHER=0`；`decoder_replay_cudagraph_capture_sizes`
   限 2048 看 KV cache 变化。

验证指标：

- 日志：`GPU KV cache size`、`Memory after warmup`、`CUDA graphs` 捕获耗时、
  `DP padding: X of Y PIECEWISE steps ran eager...`（每 60 s）、
  `b12x PCIe DMA all-reduce is taking side-stream all-reduces.`、
  `DSV4.1: under DP the MoE's dispatch and combine overlap...`。
- 建议设 `VLLM_PP_STEP_PROFILE_INTERVAL=100` 看 stage 0/1 的
  `execute / token_wait / recv_wait / sample / draft`。
- 负载：16 并发（日志里现有 burst）与 64/96 并发分别测 prefill 吞吐、TTFT、
  decode tokens/s、TPOT；同时看混合步和纯 decode 步。

## 9. 待确认 / 后续分析

- 8192 图下 `_skip_tail_min_remaining` 关闭对长 prompt prefill 的实际影响。
- `VLLM_DP_EAGER_PAD_TOKENS=4096` 在 dp2 下的最优值（4096 vs 5500），以及
  混合步把 decode rank pad 到 4096 的代价。
- `DP_PIPELINE=1` 在 8192 图里的实际收益与 KV cache 代价；`MoEChunkPipeline`
  每层每 chunk 新分配 combine buffer 的显存/分配器影响。
- `CHUNKED_AR_TOKENS=1024` 对 1024–2048 prefill 步的收益与开销。
- graph DMA 与 PP copy-engine TP gather 的 CE 争抢程度。
- 自适应投机验证（`enable_adaptive_verification`）在 60/96 并发下的收益。
- 高并发 decode 的 `CAKE_MAX_TOKENS=640` 与 `B12X_WO_PROJ_MAX_TOKENS=576`
  （96×6=576 行）A/B。
