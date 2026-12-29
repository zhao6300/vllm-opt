# SM120 mega mHC 协作启动的死锁模拟

`sim.py` 检查 FlashInfer SM120 mega mHC（`VLLM_FLASHINFER_DSV41_SM120_MEGA_MHC=1`）
在 DP x PP=2 + EP + DSpark 下能否形成等待环。纯 Python，不需要 GPU。

## 模型依据（代码事实）

- mega mHC：`sm120.py` 的 `launch_sms = sms`，grid = 全部 SM，`__launch_bounds__(384, 1)`，
  `cudaLaunchAttributeCooperative`。在 sm_120 上协作 grid 只在整个 grid 能同时驻留时才启动，
  所以任何一个别的 stream 上驻留的 NCCL CTA 都会让它等。
- `PPHandler`（`v1/worker/gpu/pp_utils.py`）：sampled token / drafts 的 NCCL broadcast 在
  `broadcast_stream` 上。已投递但对端没到的 NCCL 操作一直占着 SM。
- 末级 PP rank 的 `sample_tokens`：先 broadcast sampled，再跑 DSpark drafter（同样的
  `DeepseekV4DecoderLayer`，有 mega mHC 和跨 DP 的 EP collective），再 broadcast drafts。
- 非末级 rank：真实 step 在 forward **之后**（`sample_tokens` → `receive`）投递上一步的
  deferred receive；空 step 在 `execute_model` 的 `update_pp_decode_requests(False)` 里、
  dummy batch 的 forward **之前**投递。
- DP>1 时调度器不跳过空 step（`skip_idle_steps` 只在 DP=1 时开），busy loop 随后跑
  `execute_dummy_batch`；LMCache 的 `WAITING_FOR_REMOTE_KVS` 请求正是空 step 的来源。
  dummy run 也会跑 drafter 的 `propose`，保持 EP 同步。

## 结果（`python sim.py --seeds 200`，DP=2，EPLB 每 5 步一次，10% 的 slot 整行被释放）

三列是三种代码：`none` 是修复前的代码；`idle-recv` 让空 step 在 dummy forward 之后才投递
deferred receive，和真实 step 一致；`idle-recv+wait`（现在的代码，只在启用协作 kernel 时生效）在此基础上，slot 的行全部被释放时
（`get_prev_sampled_outputs` 提前返回）主 stream 仍然等这个 receive。

| mHC | 调度策略 | DSpark | 空 step | none | idle-recv | idle-recv+wait |
| --- | --- | --- | --- | --- | --- | --- |
| 普通 kernel | - | 开/关 | 有/无 | 0 | 0 | 0 |
| 协作 | free | 开 | 有 | 197 | 0 | 0 |
| 协作 | free | 其余组合 | | 0 | 0 | 0 |
| 协作 | reserve | 开 | 无 | 6 | 6 | 0 |
| 协作 | reserve | 开 | 有 | 190 | 7 | 0 |
| 协作 | reserve | 关 | 有 | 12 | 0 | 0 |

`--dp 4`、`--sms 8 --layers 4 --draft-layers 2`、关掉 EPLB 和行释放时结论相同。`idle-recv`
在 reserve 下剩下的死锁都来自行释放：去掉它（`--exclude-prob 0`）就是 0。

DP=1、TP=4（`--tp --dp 4 --eplb-every 0`：4 个 rank 步调一致，没有空 step）时：
协作 + DSpark 在 reserve 下 16/200，free 下 0；`idle-recv+wait` 两种策略都是 0，
`--exclude-prob 0` 也是 0。触发条件是 PP0 取回的那批请求全部已释放，
`get_prev_sampled_outputs` 不等接收就返回。

NCCL 多 channel（`--nccl-ctas 2|4`，每个 channel 和对端同号 channel 单独配对）时，
`idle-recv+wait` 在 DP=2/3/4、两种策略下仍是 0，前提是 side stream 上同时驻留的 NCCL CTA
占不满整卡：`--dp 4 --sms 8 --nccl-ctas 4` 时 isend + EPLB 就占满 8 个 SM，会死锁；
`--sms 16`/`32` 时为 0。另一条路是 mHC 留余量（`--coop-headroom H`，grid = SM 数 - H）：
H 盖住这些 CTA 时，不改 PPHandler（`--fix none`）也是 0。

## PP 通信不占 SM（`--pp-transport ce`）

`ce` 模拟 PP 激活和广播走 copy engine：传输和等待都不占 SM。PPHandler 不改
（`--fix none`），下列组合都是 0 死锁：DP=2 和 DP=4（EPLB 关或每 5 步一次）、
`--tp --dp 4`。前提和上面一样：EPLB 的 NCCL CTA 占不满整卡。`--sms 8 --nccl-ctas 8
--eplb-every 5` 让它占满时仍会死锁；`--sms 16 --nccl-ctas 2|4` 时为 0。

PCIe 上的 copy engine（`VLLM_PP_TRANSPORT=copy_engine`，见上级 README）在 DP>1 时
激活和广播都走 copy engine。广播靠 interprocess event 加一条主机消息，接收端 CPU 要等
发送端投递后才能投递接收，对应 `--pp-transport ce-event`。`--dp 2/4`、`--tp --dp 4`、
关 EPLB、`--queue-depth 6`、`--sms 8 --layers 4 --draft-layers 2`、`--exclude-prob 0`
下三种 `--fix` 都是 0。

DP=1 时广播仍走 NCCL，对应 `--pp-transport ce-act`。`--pp-transport ce-act --dp 2`
在 `--fix none` 下仍然死锁（广播引起），在 `--fix idle-recv+wait`（现在 PPHandler 的
行为）下是 0。

## 等待环（`python sim.py --trace 0`：step 3 两个 DP 都真实，step 4 DP1 空闲、DP0 真实）

1. DP1 PP0 的 dummy forward(4) 的 mHC 等全部 SM，而 `recv drafts(3)` 驻留，等 DP1 PP1 发 drafts；
2. DP1 PP1 的 drafter(3) 卡在 EP dispatch，等 DP0 PP1 的 drafter(3)；
3. DP0 PP1 的 drafter(3) 的 mHC 等全部 SM，而 `send sampled(3)` 驻留，等 DP0 PP0 收；
4. DP0 PP0 要在 forward(4) 之后才投递这个 receive，而 forward(4) 卡在 EP dispatch，等 DP1 PP0；
5. 回到 1。

此时 DP0 PP1 的 CPU 在真实 forward(4) 里因 CUDA 队列满而阻塞，DP1 PP1 的 CPU 停在 dummy
那一侧，PP0 的 CPU 都在等引擎，所有 GPU 上都有 NCCL kernel 在自旋。这和现场 py-spy 一致。

## 参数

`--tp`（`--dp` 个 rank 当作同一 DP 里的 TP rank）、`--pp-transport nccl|ce|ce-act`、`--fix none|idle-recv|idle-recv+wait`（默认三种都跑）、`--exclude-prob`、`--eplb-every`、
`--nccl-ctas`、`--coop-headroom`、
`--sms`、`--layers`、`--draft-layers`、`--steps`、`--idle-prob`、`--queue-depth`（每卡未完成
op 上限，模拟 CUDA 队列满）。调度策略 `free`/`reserve` 指协作 grid 等待时其他 stream 能否
继续派发，硬件行为未公开，两种都跑。

没有建模：adaptive verification（receive 立即投递、confidences 转发）、PP>2 和多 microbatch、
TP 内的 all-reduce（含 chunked AR 的 side stream，它在 mHC 之前 join）、其他协作 kernel。
