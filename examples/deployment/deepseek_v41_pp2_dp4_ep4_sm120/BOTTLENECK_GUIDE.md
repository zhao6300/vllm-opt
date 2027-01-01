# 瓶颈定位指南（DSv4.1，PP2 × DP4 × EP，8 × RTX PRO 6000 SM120，PCIe）

目标：执行完本指南后，能说清一步（step）的时间花在哪里、GPU 为什么跑不满功率，
以及下一步该调哪个开关。按层往下走：**整体指标 → GPU 硬件计数器 → 每一步 →
每个 kernel → CPU 侧**，上一层没指向问题时才进入下一层。

## 0. 准备

- 固定负载，至少跑两种，分开记录：
  - **A. decode 为主**：短 prompt（1–4K）、高并发（每 rank 接近 `--max-num-seqs`）。
  - **B. 混合**：A 的流量里再混入长 prompt（≥ 64K）。
- 每次只改一个变量；记录完整的启动命令与环境变量。
- 压测工具：`vllm bench serve`（`bench_matrix.sh`）或 `probe_client.py`。
  稳定运行 1–2 分钟后再开始采集。

## 1. 整体指标：先判断是哪类问题

记录：TTFT、TPOT、输出 tokens/s（短/长 prompt 分开）、失败请求数。日志里关注：

| 日志 | 看什么 |
| --- | --- |
| `Prefill cost model fitted ... median period X ms` | 实际步周期、拟合系数（fixed / per_token / per_token_context） |
| `DP padding: N of M PIECEWISE steps ran eager ...` | DP 填充浪费有多少、多常见 |
| `--enable-logging-iteration-details` 输出 | 每步 prefill/decode 的请求数与 token 数、排队量 |

初判：
- TPOT 顶在 `VLLM_PREFILL_TPOT_TARGET_MS` 附近 → 步太慢或 prefill 太重，继续第 2、3 步。
- tokens/s 低但 TPOT 不高 → batch 太小（并发不够、长 prompt 堵住短请求、KV 满），看 iteration details 里的排队量。
- 排队量持续增长 → 接纳受限（KV、`scheduler_reserve_full_isl`、长 prompt 头部阻塞）。

## 2. GPU 硬件计数器：功率上不去的原因

功率低说明 GPU 在等，不一定是"算力没用上"——也可能是带宽或通信受限。

本部署的 DCGM 在 `172.18.0.1`（容器网络的网关，即宿主机）。按它提供的服务二选一：

```bash
# a) nv-hostengine（默认端口 5555）：用 dcgmi 远程连接，每秒一行
#    1002=SM_ACTIVE 1003=SM_OCCUPANCY 1004=TENSOR_ACTIVE
#    1005=DRAM_ACTIVE 1009/1010=PCIe TX/RX 字节 155=功率
dcgmi dmon --host 172.18.0.1 -e 1002,1003,1004,1005,1009,1010,155 -d 1000

# b) dcgm-exporter（Prometheus 格式，默认端口 9400）：每秒抓一次
while sleep 1; do
  date +%T
  curl -s http://172.18.0.1:9400/metrics | grep -E \
    '^DCGM_FI_(PROF_SM_ACTIVE|PROF_SM_OCCUPANCY|PROF_PIPE_TENSOR_ACTIVE|PROF_DRAM_ACTIVE|PROF_PCIE_TX_BYTES|PROF_PCIE_RX_BYTES|DEV_POWER_USAGE)\{'
done

# 先确认是哪种服务、端口是否通
nc -zv 172.18.0.1 5555; nc -zv 172.18.0.1 9400

# 没有 DCGM 时（粒度粗）
nvidia-smi dmon -s pucm -d 1
```

如果 exporter 的输出里没有 `DCGM_FI_PROF_*`，说明它的指标配置（`-f` 指定的 CSV）没启用 profiling 字段，
需要在 CSV 里加上这些字段后重启 exporter；只有 `DCGM_FI_DEV_GPU_UTIL` 时无法区分下表的几种情况。

| 现象 | 含义 | 方向 |
| --- | --- | --- |
| SM_ACTIVE 低（< 60%） | GPU 经常整卡空闲：等通信、等 PP、等 CPU | 第 3 步看 wait 项，第 4 步看 `busy` 与 NCCL 占比 |
| SM_ACTIVE 高，DRAM_ACTIVE 高（> 70%），TENSOR 低 | 显存带宽受限，decode 的正常状态 | 加大 decode batch（并发、短请求优先），减少 KV 读取（量化、CAKE） |
| SM_ACTIVE 高，DRAM 与 TENSOR 都低 | kernel 本身效率低（小 GEMM、占用率低） | 第 5 步用 ncu 看热点 kernel |
| PCIe 吞吐长期接近上限 | 通信受限 | `VLLM_MOE_AG_RS_PACKED_DISPATCH`，减少 DP 填充行 |
| TENSOR_ACTIVE 高、功率高 | 计算接近跑满 | 只剩减少计算量 |

本机常见的低功率来源：

1. decode 受显存带宽限制（纯 decode 达不到 600 W 是正常的）。
2. PCIe 上的 EP AllGather/ReduceScatter、PP P2P、token 回传期间 SM 空闲（没有 NVLink）。
3. DP 锁步：每步等最慢的 rank，一边倒的 prefill 步最明显。
4. PP 气泡：两个 stage 互相等（`recv_wait`、`token_wait`）。
5. CPU 发 kernel 的空隙：eager 步（`VLLM_DP_EAGER_PAD_TOKENS`、attention/indexer 断点）和调度开销。
6. batch 太小。

## 3. 每一步的时间拆分（开销小，可长期开）

```bash
export VLLM_PP_STEP_PROFILE_INTERVAL=200   # 每 200 步每个 worker 打一行均值
```

日志形如：

```
PP step profile <label> over N steps (ms/step): step X, execute X (busy X%),
recv_wait X, send_wait X, token_wait X, sample X, draft X, gpu X%
[, dp_sync X (host Y, Z/step)]
```

方括号那一段只在开了数据并行时出现。

- `step`：GPU 上相邻两步开始的间隔（步周期）。
- `busy` = `(execute - token_wait) / step`；`gpu` 再加上最后一个 stage 的 `sample`（含 `draft`），看 stage 1 负载用 `gpu`。
- `dp_sync`：每步 DP all-reduce（CPU 上的 gloo 集合通信）。`host` 是主机等待的时间，`dp_sync` 是同一段时间里 stream 空闲的时间，`Z/step` 是每步的次数（大于 1 说明两步之间跑了空批）。`dp_sync` 在 `execute` 之内，所以 `busy` 把它算作忙。
- 各 DP rank 按自己的步计数打日志，同一行号不是同一时间窗口；比较 rank 要按日志时间戳对齐。
- 步间空隙 = `step − execute`（stage 0），其中包含 `send_wait`；stage 1 则是 `step − recv_wait − execute − sample`。

| 现象 | 含义 | 方向 |
| --- | --- | --- |
| PP1 的 `busy` 低、`recv_wait` 高 | stage 0 喂不饱 stage 1 | 平衡 PP 切层，调 `VLLM_PP_SEND_BUFFERS` |
| PP0 的 `send_wait` 高 | 层 19→20 的激活发送堵住 | 增加 send buffer，查 P2P 带宽 |
| `token_wait` 大，两个 stage 都在等 | stage 间往返（采样结果、draft）限速 | `VLLM_PP_NUM_MICROBATCHES=3` |
| `sample` / `draft` 占比大 | 采样或 dspark 太重 | 调 dspark 的 k、sampler 路径 |
| 各 DP rank `step` 相同但 `gpu` 差很多 | DP 锁步在等最慢的 rank | token-aware 路由、prefill 对齐、`VLLM_DP_EAGER_PAD_TOKENS` |
| `host` 大、`dp_sync` 接近 0 | 主机跑在 GPU 前面，等待没有让 GPU 空闲 | 不是瓶颈，不用动 |
| `dp_sync` 接近 `host` 且占步的比例大 | 主机在等最慢的 DP rank，GPU 因此饿着 | 看最晚到的 rank（`host` 最小的那个）在到达前做什么 |

对比同一时间窗口里 8 个 worker（DP0–3 × PP0/1）的行。

## 4. 每个 kernel 的占比

启动时加 profiler（`serve.sh` 设置 `PROFILE_DIR` 即可）：

```bash
--profiler-config '{"profiler":"torch","torch_profiler_dir":"/tmp/traces"}'
```

在稳定负载下只录几秒：

```bash
curl -X POST localhost:8000/start_profile; sleep 5; curl -X POST localhost:8000/stop_profile
python examples/deployment/deepseek_v41_pp2_dp4_ep4_sm120/analyze_traces.py /tmp/traces
```

脚本按 rank 输出各类 GPU 时间占比：PP P2P（SendRecv）、EP AllGather/ReduceScatter、
token relay（Broadcast）、indexer、attention、MoE、mHC、GEMM、other，以及 `busy`
（窗口内有 kernel 在跑的比例）。

| 占比高的类别 | 方向 |
| --- | --- |
| `busy` 远低于 100% | GPU 空等，问题在 CPU 或同步，进入第 5 步 |
| EP all2all | packed dispatch；查 DP 填充（每个填充行都要通信） |
| PP P2P / token relay | send buffer、microbatch 数 |
| attention / indexer | 长上下文 prefill 的代价；确认 indexer 快路径和 CAKE 生效、chunk 没被切得过小 |
| MoE / GEMM | 有用的计算，占比越高越好；单 kernel 效率用 ncu 看。专家 kernel 是否吃满显存带宽见 [MOE_BANDWIDTH_GUIDE.md](MOE_BANDWIDTH_GUIDE.md) |

注意：
- A、B 两种负载分开录，占比差别很大。
- 每个 rank 一个 trace，对比同一时间窗口。
- 别录太久：trace 很大，profiler 本身会拖慢步。

## 5. CPU 侧与空隙（`busy` 低时）

```bash
nsys profile -t cuda,nvtx,osrt --duration 10 -o /tmp/dsv4 <启动命令>
```

看三点：
- 两步之间 GPU 的空白（调度器与 Python 开销）。
- eager 步里逐个发 kernel 的时间。
- NCCL 等待落在哪个 rank 上。

热点 kernel 效率：`ncu --kernel-name <regex> --launch-count 5 --set full ...`。

## 6. 推荐顺序与需要交付的结果

1. 负载 A、B 各跑一次，同时采集 DCGM（`172.18.0.1`）与 `VLLM_PP_STEP_PROFILE_INTERVAL=200`。
2. 两种负载各录一次 torch trace，跑 `analyze_traces.py`。
3. 只有 `busy` 或 SM_ACTIVE 偏低时才上 nsys。

收集以下内容用于分析：
- 启动命令与环境变量。
- 第 1 步的指标与日志行（cost fit、DP padding）。
- 第 2 步 DCGM 稳定期约 30 秒的采样（dcgmi 输出或 exporter 抓取结果）。
- 第 3 步每个 worker 的一行 `PP step profile`。
- 第 4 步 `analyze_traces.py` 的完整输出。
