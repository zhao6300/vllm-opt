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

## 结果（`python sim.py --seeds 200`）

| mHC | DSpark | 空 step | 死锁 |
| --- | --- | --- | --- |
| 普通 kernel | 开/关 | 有/无 | 0/200 |
| 协作 | 开 | 无 | 0/200 |
| 协作 | 开 | 有 | 197/200（`--policy reserve` 时 190/200） |
| 协作 | 关 | 有 | 0/200（`--policy reserve` 时 10/200） |

`--dp 1`（空 step 被跳过）全部 0。`--idle-recv after`（空 step 也在 dummy forward 之后投递
receive）全部 0。

## 等待环（`python sim.py --trace 0`：step 3 两个 DP 都真实，step 4 DP1 空闲、DP0 真实）

1. DP1 PP0 的 dummy forward(4) 的 mHC 等全部 SM，而 `recv drafts(3)` 驻留，等 DP1 PP1 发 drafts；
2. DP1 PP1 的 drafter(3) 卡在 EP dispatch，等 DP0 PP1 的 drafter(3)；
3. DP0 PP1 的 drafter(3) 的 mHC 等全部 SM，而 `send sampled(3)` 驻留，等 DP0 PP0 收；
4. DP0 PP0 要在 forward(4) 之后才投递这个 receive，而 forward(4) 卡在 EP dispatch，等 DP1 PP0；
5. 回到 1。

此时 DP0 PP1 的 CPU 在真实 forward(4) 里因 CUDA 队列满而阻塞，DP1 PP1 的 CPU 停在 dummy
那一侧，PP0 的 CPU 都在等引擎，所有 GPU 上都有 NCCL kernel 在自旋。这和现场 py-spy 一致。

## 参数

`--sms`、`--layers`、`--draft-layers`、`--steps`、`--idle-prob`、`--queue-depth`（每卡未完成
op 上限，模拟 CUDA 队列满）、`--policy free|reserve`（协作 grid 等待时，其他 stream 能否继续
派发；硬件行为未公开，两种都跑）。
