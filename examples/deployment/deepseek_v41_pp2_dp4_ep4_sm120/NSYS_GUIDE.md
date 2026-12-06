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

### 3.4 rank 负载

对比 3.1 输出里同一 stage 4 张卡的 `compute`，以及 3.3 里同一层 MoE GEMM 在 4 张卡
上的时长。EP 下各 rank 的 MoE 计算量取决于路由，差距大时，all-reduce 的等待
（算进 FlagLaunch）就会变长。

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
