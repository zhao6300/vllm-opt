# DeepSeek-V4.1 SM120：用 Nsight Systems 分析通信重叠

适用于 PP2 × TP4 × DP1 + EP，PCIe 上的 b12x all-reduce，以及实验分支上的
`VLLM_DSV41_CHUNKED_AR_TOKENS`（wo_b、MoE、Engram 分块）和 DBO。目标是回答一个问题：
**为什么开了重叠没有变快**。kernel 时长的汇总表回答不了这个问题，因为它不区分
"和计算同时跑"和"挡在关键路径上"。这里在一个时间窗口内，计算每张 GPU 上通信被计算
盖住了多少。

脚本不把 GPU 上的 kernel 按 step 对应到 CPU 侧的 NVTX range：async scheduling 下
GPU 比 CPU 落后几十 ms，加上 CUDA graph 和多进程，这种对应关系在真实 trace 里不成立。
所以 prefill 和 decode 要分开抓，各自对整个窗口做统计。

## 1. 先列出要验证的假设

| 编号 | 假设 | 在 trace 里的表现 |
|---|---|---|
| H1 | side stream 上的通信抢不到 SM：GEMM（cutlass grouped GEMM、cuDNN block-scale GEMM）占满 SM，b12x 的 FlagLaunch、Quant/Dequant、reduce 这些需要 SM 的 kernel 只能在 GEMM 之间的空隙里执行 | `overlap` 接近 0；side stream 的 kernel 总是紧跟在主 stream 某个 kernel 结束之后才开始 |
| H2 | b12x DMA 在两条 stream 之间串行：所有 DMA 调用共用一个 ring scratch，换了 stream 的调用要先等上一个 stream | 主 stream 上第 k+1 块的 GEMM 要等第 k 块的 all-reduce 做完才开始；时间线上两条 stream 交替执行，从不并行 |
| H3 | 分块本身的代价：GEMM 变小、MoE 权重读多次、多了 copy kernel | 分块后 `compute` 比 base 大，大到抵消了 `overlap` |
| H4 | TP rank 之间负载不均（EP 路由不均衡）：all-reduce 在等最慢的 rank，FlagLaunch 的时长主要是等待 | 同一 stage 的 4 张卡 `compute` 差距大；同一次 all-reduce，FlagLaunch 最短的那张卡就是最慢的 rank |
| H5 | 关键路径根本不在通信上：CPU 发射、PP 等待 | `idle` 大，`exposed` 本来就小 |

## 2. 采集

### 2.1 启动（base 和 chunked 各一次，其它参数一模一样）

```bash
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export MODEL=/models/DeepSeek-V4.1-Flash PP_SIZE=2 TP_SIZE=4 DP_SIZE=1
export PP_SEND_BUFFERS=2 CUDA_VISIBLE_DEVICES=<线上顺序>
# 其它线上变量（b12x 等）保持不变
export VLLM_DSV41_CHUNKED_AR_TOKENS=0          # base；chunked 那次设 2048

nsys profile \
    -o dsv41_base \
    --trace=cuda,nvtx \
    --cuda-graph-trace=node \
    --trace-fork-before-exec=true \
    --capture-range=cudaProfilerApi \
    --capture-range-end=repeat \
    --sample=none --cpuctxsw=none \
    bash serve.sh --profiler-config '{"profiler":"cuda"}'
```

- `--cuda-graph-trace=node` 是必需的：不加的话，一次 graph 回放在 trace 里只是一个块，
  看不到里面的 kernel 和 stream。
- `--profiler-config '{"profiler":"cuda"}'` 让 worker 在开始和结束时调用
  `cudaProfilerStart` / `cudaProfilerStop`，并把每个 step 标成一个 NVTX range：
  `execute_context_<请求数>(<token 数>)_generation_<请求数>(<token 数>)`。在 GUI 里
  可以按这个名字找到 step，但它标的是 CPU 时间，GPU 上的执行会晚几十 ms。Rust 前端
  只有在设置了 profiler 时，才会注册 `/start_profile` 和 `/stop_profile` 这两个路由。
- 可选：加 `--gpu-metrics-devices=all`（需要权限）可以看到 PCIe 吞吐和 SM 活跃度。
  copy engine 有没有在搬数据，从 PCIe 吞吐这一行最容易看出来。

### 2.2 负载和抓取窗口

warmup 跑完以后再开始抓，窗口只要几秒：

```bash
# 只看 prefill：长 prompt、输出 1 个 token，并发 4
curl -X POST localhost:8000/start_profile
vllm bench serve --model $MODEL --port 8000 --dataset-name random \
    --random-input-len 8192 --random-output-len 1 --num-prompts 8 \
    --max-concurrency 4 --ignore-eos
curl -X POST localhost:8000/stop_profile
```

停掉 server 后才会写出 `.nsys-rep` 文件。prefill 和 decode 必须分开抓：decode 用
短 prompt、长输出（如 `--random-input-len 128 --random-output-len 512
--max-concurrency 16`），并在请求的 prefill 都做完以后再 `start_profile`。

### 2.3 导出

```bash
nsys export --type sqlite -o dsv41_base.sqlite dsv41_base.nsys-rep
nsys stats -r cuda_gpu_kern_sum,cuda_gpu_mem_time_sum --format csv \
    -o dsv41_base dsv41_base.nsys-rep
```

## 3. 分析

### 3.1 统计窗口内的重叠（脚本）

```bash
python nsys_overlap_report.py dsv41_base.sqlite
python nsys_overlap_report.py dsv41_chunked.sqlite
# 只看一段，单位为秒，从第一个 GPU 活动算起：
python nsys_overlap_report.py dsv41_chunked.sqlite --start 0.5 --end 2.5
```

脚本对每张 GPU 输出窗口内的总量（单位 ms）：

| 列 | 含义 |
|---|---|
| `span` | 这张 GPU 在窗口内从第一个 kernel 开始到最后一个结束 |
| `compute` | 非通信 kernel 的时间并集 |
| `comm` | 通信 kernel（NCCL、b12x、all-gather 等）和 PtoP 拷贝的时间并集 |
| `overlap` | 通信和计算同时进行的时间 |
| `exposed` | `comm - overlap`，即通信挡在关键路径上的时间 |
| `idle` | 什么都没在跑（CPU 发射慢、等 PP、等事件） |

脚本还会输出每条 stream 的忙碌时间和占比最高的 kernel（被算作通信的标 `[c]`），
以及所有被算作通信的 kernel 名字。分块的 side stream 是通信 kernel 集中、但几乎
没有 GEMM 的那条。

**先核对分类，再看数字。** 默认正则只把 NCCL、`b12xcomm*`、custom all-reduce、
all-reduce / all-gather / reduce-scatter、FlagLaunch 和 PtoP 拷贝算作通信。
b12x 也有 GEMM、mHC、MoE 等计算 kernel，正则写成 `b12x` 会把它们误算成通信。
看 "kernels counted as comm" 这份列表：
- 有计算 kernel 混进来，就收紧 `--comm-regex`；
- b12x 的 Quant/Dequant 这类通信路径上的 kernel 没在列表里，就把它们的实际名字
  加进 `--comm-regex`。

### 3.2 怎么对照假设

| 观察 | 结论 |
|---|---|
| chunked 的 `overlap` 比 base 高，但 `compute` 也涨了差不多的量 | H3：分块代价抵消了收益 |
| chunked 的 `overlap` 和 base 差不多，接近 0 | H1 或 H2，再看 3.3 的时间线区分 |
| 同一 stage 4 张卡的 `compute` 差距接近 `exposed` | H4：先解决负载不均 |
| `idle` 远大于 `exposed` | H5：瓶颈在 CPU 或 PP，通信重叠帮不上 |
| PP1 的 `compute` 比 PP0 小一个数量级 | 两个 stage 各有 20 层，计算量应该接近。先核对分类（上一节），再判断是不是 PP 等待 |

### 3.3 时间线（GUI）

打开 rank0（stage 0）上的一个 prefill step（按 NVTX 名字搜 `execute_context_`），
展开 CUDA HW 下各条 stream，找一层的 MoE：

- **主 stream**：`GroupProblemShape` cutlass GEMM，分块时应该能看到 2 段（或 4 段）。
- **side stream**：b12x `FlagLaunch`、Quant/Dequant，以及 `Memcpy PtoP`。

要看的是：
1. 第 k 块的 side stream 通信，和第 k+1 块的 GEMM 在时间上有没有交叠。
2. 没有交叠时：
   - side stream 的 kernel 在主 stream GEMM 结束的同一时刻才开始，说明它在等 SM（H1）；
   - 主 stream 的下一个 GEMM 在 side stream 通信结束后才开始，说明两条 stream 在互相
     等待（H2）。
3. `Memcpy PtoP` 在 copy engine 上执行，本身可以和 GEMM 并行；但 ring 的每一步之间
   都要跑一次需要 SM 的同步 kernel。所以即使 copy 能并行，SM 抢不到时整体还是串行的。
4. 4 个 rank 的同一次 all-reduce：FlagLaunch 越长，说明这个 rank 到得越早，在等别人。

#### 3.3.1 终端时间线（不打开 GUI）

从 sqlite 里按 `deviceId` 和 `streamId` 取 kernel，按 `start` 排序，标出通信/计算，
就能在终端打印同样的时间线：

```python
import sqlite3
db = sqlite3.connect("run.sqlite")
names = dict(db.execute("SELECT id, value FROM StringIds"))
rows = db.execute(
    "SELECT start, end, streamId, demangledName FROM CUPTI_ACTIVITY_KIND_KERNEL "
    "WHERE deviceId = 0 ORDER BY start"
).fetchall()
# 找第一条和计算 GEMM 时间重叠的 b12xcomm kernel，以它为原点打印窗口
```

一个真实的 16K prefill（fresh seed，2 个 8192-token step）窗口，gpu0：

| 相对时间 (µs) | 时长 (µs) | stream | 类别 | kernel |
| --- | --- | --- | --- | --- |
| -11.9 | 14.9 | s23 | comp | mxfp8_quantize |
| 0.0 | 23.0 | s75 | COMM | b12x DMA QuantLaunch |
| 0.3 | 207.2 | s23 | comp | cudnn blockScaleMatMul（第 2 块 producer） |
| 191.6 | 195.0 | s75 | COMM | b12x DMA FlagLaunch（第 1 块传输） |
| 386.8 | 24.8 | s75 | COMM | b12x DMA DequantAddQuant |
| 411.9 | 22.0 | s75 | COMM | b12x DMA QuantLaunch |
| 434.2 | 82.0 | s75 | COMM | b12x DMA FlagLaunch |
| … | | s75 | COMM | 之后约 600 µs 的 DMA，s23 上没有 compute |

读法：

- 第 1 块的 DMA（QuantLaunch 23 µs + FlagLaunch 195 µs）和第 2 块的 GEMM（207 µs）
  基本完全重叠——copy engine 在搬数据，SM 在算。这是 28% `overlap` 的来源。
- 第 2 块（最后一块）的 DMA 在 GEMM 结束后才跑，主 stream 上没有 compute 可以
  重叠——**最后一块的 all-reduce 结构性暴露**。
- 所以 2 块只能藏掉一半；`AllGather` 是 Engram 的分块 gather（在 side stream 上），
  暴露的是第一块的 heads gather；SM120 上 mHC 边界没有 all-reduce
  （`supports_mhc_all_reduce` 只认 SM90 TP8 / SM100 TP4）。

**抓取陷阱：** 同一个 `--seed` 的 warmup 和测量会让测量命中 prefix cache，prefill
只新算几百个 token，trace 里一个 DMA 都没有。抓之前用 fresh seed，并在 iteration
日志里确认 `8192 context tokens`（而不是 `5 context tokens`）。

#### 3.3.2 分块 all-reduce 的实测上限

同一 16K prefill（2 个 8192-token step）的几次对照：

| 配置 | PP0 comm | PP0 overlap | PP0 exposed |
| --- | --- | --- | --- |
| `CHUNKED_AR_CHUNKS=2`，priority 0 | 224–248 ms | 63–69 ms (27–29%) | 160–179 ms |
| 同上，`STREAM_PRIORITY=-1` | 231–255 ms | 67–72 ms (27–29%) | 164–183 ms |
| 同上，去掉 `i8_ring`（BF16 wire） | 291–315 ms | 77–82 ms (26–27%) | 212–234 ms |
| 同上，MoE split `0.7,0.3`（BF16 wire） | 290–307 ms | 87–91 ms (29–31%) | 199–218 ms |

几点结论：

- **提高 side stream 优先级没有净收益。** 高优先级让 ring 的几步挤进了 GEMM 的
  执行期间，但个别 `blockScaleMatMul` 从 207 µs 涨到 247 µs；整段 trace 的
  `blockScaleMatMul` 平均只从 261.1 µs 变到 264.1 µs（+1%），最大 1.77 → 2.31 ms。
  overlap 比例不变，保持默认 0。
- **28% 是“只在 producer GEMM 内部切块”的结构上限。** wo_b 每块的 all-reduce 约
  800–970 µs，能重叠的 GEMM 只有 200–250 µs；相邻 ring 步之间约 30 µs 的空隙是
  rank 同步延迟。
- **`i8_ring` vs BF16：** 去掉 `i8_ring` 后 DMA 少掉 Quant/Dequant 两个 SM kernel，
  但数据量翻倍，DMA 总时长 ~800 → ~970 µs，comm 慢 ~25%。速度上保留 `i8_ring`，
  精度上 BF16 无损。
- **`AllGather` 不是独立暴露项：** 它在 side stream 上，是 Engram 的分块 gather
  （16 个 kernel、约 37 ms），暴露的是第一块的 heads gather。
- **SM120 没有 mHC 边界的 all-reduce：** `supports_mhc_all_reduce` 只认 SM90 TP8 /
  SM100 TP4；mHC 前面那次 all-reduce 是 wo_b 或 MoE 的最后一块。
- **MoE split `0.7,0.3` 有小幅收益：** 最后一块从 50% 缩到 30%，overlap 从
  77–82 ms 涨到 87–91 ms，exposed 从 212–234 ms 降到 199–218 ms（约 2% prefill
  span）。`VLLM_DSV41_CHUNKED_AR_MOE_SPLIT` 只作用于 MoE，wo_b 仍是 even split；
  更极端的 `0.85,0.15` 可以再试，但第一块太大时第一块的 all-reduce 可能盖不住。
- **PP1 的 comm 不是分块 all-reduce：** 95% 是 `ncclDevKernel_SendRecv`
  （411–421 ms，stage 1 等 stage 0 的激活），另有 8–97 ms 的 b12x oneshot
  （rank 间等待）和 12–14 ms 的 AllGather；chunked AR 只作用在 PP0。

要再明显降低 PP0 prefill，只剩“层内流水”（第 k 块做 all-reduce 时第 k−1 块已在算
mHC/MoE），需要改 `DeepseekV4DecoderLayer.forward` 的 prefill 路径，且只对 PP0 有效。

#### 3.3.3 decode 窗口：PP0/PP1 的 backend 不对称

decode 负载（32 req × 512 out、c=16、19.1 s）下，把 PP1 的 comm 按正则拆开：

| 只算 | PP1 comm | overlap | exposed |
| --- | --- | --- | --- |
| TP 通信（AllReduce/AllGather/oneshot） | 2.9–3.5 s | ~0.3 ms (0%) | 2.9–3.5 s (100%) |
| PP 接收（SendRecv） | 1.1–1.3 s | ~1.7 ms (0%) | 1.1–1.3 s (100%) |

PP1 的 comm ≈ 70% TP all-reduce + 30% PP 接收，两者都完全暴露；PP0 的 SendRecv
反而 96% 被计算盖住。

backend 计数：

| | PP0 (dev0–3) | PP1 (dev4–7) |
| --- | --- | --- |
| `ncclDevKernel_AllReduce` | 36,041 个，2.9–3.7 s，max 33.7 ms | 1,714 个，0.33–0.79 s |
| `b12xcommpcie_oneshot` | **0 个** | 38,887 个，2.2–2.4 s |
| `b12xcommpcie_dma` | 4,576 个 | 0 |

**PP0 的 decode all-reduce 全部走 NCCL，PP1 的全部走 b12x oneshot。** PP0 的 NCCL
比 PP1 的 oneshot 慢 ~30–50%，尾部也长（max 33.7 ms vs 2.4–5.5 ms）。decode 的行数
都在 `cudagraph_capture_sizes` 里，所以不是白名单问题，而是 oneshot 的 stream/capture
亲和性：PP0 的 decode 图捕获时没进 oneshot 的 capture scope（或 eager stream 被
prefill 的 side stream 占住），退回 NCCL。

oneshot 时长分布（PP1）：

| | min | p50 | p90 | max |
| --- | --- | --- | --- | --- |
| dev4 | 6.7 µs | 36.1 µs | 135.8 µs | 2368 µs |
| dev5 | 6.8 µs | 36.1 µs | 145.8 µs | 4056 µs |
| dev6 | 7.0 µs | 35.2 µs | 147.0 µs | 5402 µs |
| dev7 | 6.8 µs | 34.8 µs | 149.3 µs | 5520 µs |

p50 只有 36 µs，oneshot 本身很快；p90 136–149 µs、max 2.4–5.5 ms 的尾巴是在等最慢
的 rank（H4）。

结论：

- PP1 的瓶颈是 PP 流水（stage 1 等 stage 0），不是 all-reduce；
- oneshot 的长尾是 rank 等待，不是 kernel 慢；
- **PP0 的 NCCL 是一个可修的浪费**：让 PP0 也进 oneshot，decode 的 all-reduce 时间
  可能从 2.9–3.7 s 降到 2.2–2.4 s（-30%），对 decode TPOT 有直接收益。下一步查
  `GroupCoordinator.graph_capture` 在 PP0/PP1 上的调用顺序，或让 oneshot 的 eager
  stream 不依赖第一次调用的 stream。

### 3.4 rank 负载

对比 3.1 输出里同一 stage 4 张卡的 `compute`，以及 3.3 里同一层 MoE GEMM 在 4 张卡
上的时长。EP 下各 rank 的 MoE 计算量取决于路由，差距大时，all-reduce 的等待
（算进 FlagLaunch）就会变长。

### 3.5 链路上限（busbw）

判断 all-reduce 还有没有空间，先测链路本身。本机：

- PCIe：Gen5 x16（`nvidia-smi --query-gpu=pcie.link.gen.current,pcie.link.width.current`）；
- 拓扑：TP 组 0–3 是 NODE（同一 NUMA 节点），跨 stage 0–3↔4–7 是 SYS
  （`nvidia-smi topo -m`）。

32 MiB all-reduce 的 busbw（`busbw = 2(n-1)/n · N / t`）：

| 实现 | 时间 | busbw |
| --- | --- | --- |
| NCCL（`torch.distributed`，TP 组 0–3） | 1348.8 µs/iter | 37.3 GB/s |
| b12x DMA（copy engine PtoP，trace 实测） | 10.5 MB / 188.3 µs | 55.7 GB/s |

结论：

- b12x 的 55.7 GB/s 是 Gen5 x16 理论值（~63 GB/s）的 88%，**已经在链路上限**；
- NCCL 只有 37.3 GB/s（~59%），SM 驱动的 ring 效率低于 copy engine 的 b12x；
- 所以 b12x 的实现没有明显损失；想再快只能减少数据量（`i8_ring` 有损压缩，comm 快
  ~25%），或者减少 all-reduce 的次数/边界；
- 反过来说，PP0 的 decode all-reduce 走 NCCL 比 b12x 多 ~45% 时间，换回 b12x 是
  decode 侧更值得的优化。

`nccl-tests` 未安装；`torch.distributed` 的等价测试可以在服务空闲窗口跑，测得的 NCCL
值可能因服务占用略低。

## 4. 根据结论选下一步

| 结论 | 下一步 |
|---|---|
| H1 | 提高 side stream 的优先级，并给通信预留 SM（像 DBO 对 DeepEP 那样限制 GEMM 用的 SM 数）。需要改代码 |
| H2 | 让分块的 all-reduce 不和主 stream 共用 DMA ring：比如分块 all-reduce 改走 side stream 自己的 NCCL communicator。需要改代码 |
| H3 | `VLLM_DSV41_CHUNKED_AR_CHUNKS=2`、阈值调到 4096，或者只保留收益最大的那个点 |
| H4 | A/B `EP=0`（TP-MoE，负载天然均衡）或 `--enable-eplb` |
| H5 | 不再在通信重叠上投入，转去看 CPU 发射和 PP 调度 |

## 5. 需要回传的结果

- base 和 chunked 两次的脚本输出（prefill step）。
- `nsys stats` 的 kernel 汇总 CSV（前 30 行）。
- rank0 上一层 MoE 的时间线截图，各条 stream 都展开。
