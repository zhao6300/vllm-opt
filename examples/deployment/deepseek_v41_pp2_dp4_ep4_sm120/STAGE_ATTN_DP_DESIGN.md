# 设计：DeepSeek-V4.1 按 PP stage 选择 attention DP（stage attention DP）

状态：已确认（见第 9 节），按第 10 节分步实现。

## 1. 目标

PP2，每个 stage 4 张卡，一个 engine（DP=1），由同一个调度器调度。在选定的那个 stage（下文记作 S）上：

- **attention**：4 个 rank 各自处理 batch 中互不重叠的一部分请求，用完整（TP1，不切分）的 attention 权重；
- **MoE**：在 stage S 的全部 token 上做 EP4，分发用 all-gather，合并用 reduce-scatter；
- **KV cache**：每个 rank 只存自己那部分请求的 KV，不再在 4 张卡上重复存储。

另一个 stage 保持现在的 TP4 不变。整个功能由开关控制，**关闭时代码路径和现在逐字节一致**。

## 2. 预期收益（按现有 profile 推算，需要实测）

| | 现在（S 为 TP4） | S 为 attention DP |
|---|---|---|
| S 每层的通信 | 2 次 TP4 all-reduce，每次约 1.5·T·H | 1 次 all-gather + 1 次 reduce-scatter，每次约 0.75·T·H，总量减半 |
| S 每张卡的 attention 计算量 | 全部 token × 1/4 head | 1/4 token × 全部 head，FLOPs 相同 |
| S 每张卡读的 attention 权重 | 1/4 | 全部（4 倍），对 decode 不利 |
| S 每张卡的 KV | 所有请求 | 1/4 的请求 |
| 整体 KV 容量 | min(两个 stage) | 仍受 TP4 那个 stage 限制，基本不变 |

- **prefill**：如果 S 是 stage 0（瓶颈），每个 8K step 的通信约从 120 ms 降到 60 ms，PP0 prefill 预计快 10–15%。
- **decode**：通信次数没变，而延迟主要由次数决定，收益小；attention 权重要多读 4 倍，可能反而变慢。
- **单个长 prompt 的 TTFT**：一个请求的 attention 只在 1 张卡上算，会变慢。

## 3. 选哪个 stage（决策点 1）

| | S = stage 0（建议） | S = stage 1 |
|---|---|---|
| 是不是瓶颈 | 是（PP1 有约 30% 时间在等 PP0） | 不是，端到端基本没有收益 |
| 额外要处理的 | Engram（第 1、14 层）、embedding | 采样和 logits、DSpark draft（它的 KV 和 attention 也要切分）、decoder replay |
| 改动量 | 中 | 大 |

建议 S = stage 0。下文按 stage 0 来写。

## 4. 开关和配置

- 在 `ParallelConfig` 里新增 `attention_dp_pp_ranks: list[int]`，默认 `[]`，CLI 为 `--attention-dp-pp-ranks 0`。调度器和 worker 都从这里读，能保证所有进程看到的一样。
- 启动时检查，不满足就直接报错：
  - `enable_expert_parallel` 已开，`all2all_backend=allgather_reducescatter`；
  - DP=1、DCP=PCP=1，不开 DBO 或 microbatching，不开 LoRA；
  - 模型是 DSv4.1 NVIDIA；
  - S 不是最后一个 stage（第一版）。
- 把 `enable_sequence_parallel_moe` 自动设为 True，这样 DP=1 时也会创建 AgRs 的 all2all manager。

## 5. 调度器：按 shard 分配 KV（核心文件）

### 5.1 分配到哪个 shard

- 请求第一次分配 KV 时，选**剩余 block 最多**的 shard，之后在整个生命周期内固定（抢占后恢复也回到原 shard）。记在 `Request.attn_shard` 上。
- 只有 stage S 的 KV 按 shard 划分；另一个 stage 照常使用全局 block id（见 5.2）。

### 5.2 block id 空间

- 全局 `num_blocks = N`，切成 R=4 段，每段 `N_local = N/R`；shard r 拥有全局 id `[r·N_local, (r+1)·N_local)`，每段各留一个 null block。
- **stage S 的 worker**：只给 shard r 的请求分配物理块，KV tensor 大小是 `N_local`，用 `id − r·N_local` 换算成本地 id。
- **TP4 的那个 stage**：KV tensor 大小是 N，直接用全局 id，什么都不用改。
- 这样调度器只维护一套全局 id，两个 stage 之间唯一的区别就是 worker 侧的换算。

### 5.3 要改的地方

| 文件 | 改动 |
|---|---|
| `v1/core/kv_cache_planning.py` `get_kv_cache_configs` | stage S 的 worker 按 `N_local` 规划，另一个 stage 按 N 规划；`N = min(另一个 stage 的 min num_blocks, R × stage S 的 min num_blocks)`，再取整到 R 的倍数；`generate_scheduler_kv_cache_config` 里"所有 worker num_blocks 相同"的断言放宽为"同一个 stage 内相同"；`KVCacheStage` 记录 shard 数 |
| `v1/core/block_pool.py` | 按 shard 分开维护空闲队列（同一个 `BlockPool`，R 个 `FreeKVCacheBlockQueue`）；`get_new_blocks(n, shard)` 和 `get_num_free_blocks(shard)` 带上 shard；没开时只有 1 个 shard，行为不变 |
| `v1/core/kv_cache_manager.py` `allocate_slots` | 空闲块判断、watermark、`reserved_blocks`、`full_sequence_must_fit` 全部按请求所在 shard 来算 |
| `v1/core/single_type_kv_cache_manager.py` | 分配时传入请求的 shard |
| prefix cache | hash key 里加上 shard（在 `make_block_hash_with_group_id` 里，和 group id 并列；**不要**放进 `extra_keys`，否则对外的 block hash 会变）。查找时先选 shard：对每个 shard 都查一次命中长度，选命中最长的那个，平手时选剩余块多的 |
| `v1/core/sched/scheduler.py` | 抢占时只从**同一个 shard** 里选牺牲者；`NewRequestData` 带上 `attn_shard`；`_spec_decode_step_blocks` 等预留量按 shard 计算 |
| `v1/core/sched/output.py` | `NewRequestData.attn_shard: int = 0` |

没开时只有 1 个 shard，所有判断走原来的分支。

## 6. worker：每个 rank 一个子 batch（模型侧，尽量不改 runner）

### 6.1 block table 和 slot mapping（`v1/worker/gpu/block_table.py`，核心文件）

- `append_block_ids` 时，stage S 上只写自己 shard 的请求，并把 id 换算成本地 id；不属于自己 shard 的请求，那一行全写 null block。
- 计算 slot mapping 时，不属于本 rank 的请求输出 `PAD_ID`。做法和 DCP 的 `is_local` 掩码一样，多加一个 `req_shard[req_state_idx] == rank` 的判断。
- `kv_block_zeroer` 要过滤并换算 `new_block_ids_to_zero`。

### 6.2 子 batch（`DeepseekV41ModelState`，模型代码）

- runner 的 batch 顺序是"decode 在前、prefill 在后"（`sort_batch_req_ids`），每个 shard 的请求在 batch 里**不连续**。所以子 batch 要按索引选，不能按区间切：
  - 新写一个 `_select_input_batch(input_batch, req_indices, …)`，是 `_slice_input_batch` 按索引选的版本。从排好序的列表里按 shard 取子集，顺序仍然保持 decode 在前。
  - 每个请求的 shard 在主机上已知（来自 `NewRequestData.attn_shard`），子 batch 的索引在主机上构造，用 UVA 上传，不需要 GPU 同步。
- 每个 rank 的 token 数各不相同。为了 CUDA graph 和集合通信，把各 rank 都补齐到同一个本地 slot `L = 所有 rank 中最多的本地 token 数`（各 rank 用同样的主机数据算出同一个 L，不需要通信），再按 capture bucket 取整。
- attention metadata 只按本 rank 的子 batch 构建。Engram 的 hash 需要整个 batch 的 SWA metadata（见 6.4），所以额外保留一份整 batch 的。

### 6.3 前向数据流（`nvidia/model.py`）

```
stage 0, rank r:
  embedding（全部 token）→ x_local = x[row_idx_r]（补齐到 L）
  每层：
    mHC / Engram   在本地 token 上
    attention      TP1 权重，本地子 batch，不做 all-reduce
    mHC            在本地 token 上
    MoE            EP4：all-gather 分发 → 专家计算 → reduce-scatter 合并（复用 SP 路径的 AgRs）
  出 stage：all_gather（R×L）→ 按逆索引还原成整个 batch → PP 发送（和现在一样，各 rank 上相同）
```

- `_use_sequence_parallel` 改成按 stage 判断：stage S 为 True，另一个 stage 维持原来的判断。
- 新的"按请求选行"辅助函数替换 `sp_shard`、`sp_all_gather(...)[:full]`、`sp_padding_mask`：进入时 `index_select(row_idx)`，退出时 all-gather 之后 `index_select(inv_idx)`，索引都在主机上构造。MoE 内部的 AgRs 要求每个 rank 的 token 数相同，补齐到 L 正好满足。
- 去掉 attention 前后的 `sp_all_gather` / `sp_reduce_scatter`，`positions` 也改成本地的。
- `DeepseekV4Attention`：加一个 attention 自己的 `tp_size`（stage S 上是 1）；`wq_b`、`wo_a`、`wo_b` 加 `disable_tp=True`；stage S 上不绑定 GEMM-RS，`wo_b` 也不再 reduce。
- indexer 用到的 `topk_indices_buffer` 和 `candidate_block_buffer` 按本地 token 索引。stage 0 → 1 之间如果需要 cache relay（现在 cut=20 时不需要），第一版直接报错。

### 6.4 Engram（stage 0 上的第 1、14 层）

- hash 仍然在整个 batch 上算（需要整 batch 的 SWA metadata 和 lookback），然后按 `row_idx_r` 取出本地那部分。
- `Engram.embed` / `forward` 里"每个 rank 取 ceil(T/tp) 行"的等分逻辑，改成按本地索引取行。
- Engram 表按 head 在 TP rank 间切分，所以每个 rank 仍要为整个 batch 查自己那部分 head，cpu_offload 的主机读取量不变（和现在的 SP 路径一样）。

### 6.5 CUDA graph（决策点 2）

本地形状由 L 决定，而 L 取决于每一步请求怎么分布在各 shard 上。

| 方案 | 说明 | 代价 |
|---|---|---|
| A（建议） | stage S 的 FULL decode graph 按 (T, L) 一起作为 key 捕获，L 取 `ceil(T/R)` 到 T 之间的若干档 | graph 数量和显存约增加 2–3 倍；要改 `cudagraph_utils.py` 的 dispatch key |
| B | stage S 上 decode 只走 piecewise / breakable graph | decode 的 CPU 开销增加，会抵消收益 |

## 7. 测试计划

- CPU：shard 分配、空闲块计数、抢占只在同 shard 内选、prefix 命中按 shard、按索引选子 batch、L 的计算、全局 id 和本地 id 的换算，都能写单元测试；另外加一个"开关关闭时调度结果与现在完全一致"的回归测试。
- GPU（由你执行）：
  1. 不开开关：greedy 输出和现在逐 token 一致；
  2. 开开关：logprobs 对比 + gsm8k；
  3. 性能：PP0 prefill 的 span 和 comm、decode TPOT、KV 容量。

## 8. 工作量和风险

| 部分 | 估计行数 | 风险 |
|---|---|---|
| 调度器和 KV（第 5 节） | 800–1200 | 高：改的是核心调度路径；prefix cache 的语义要保持正确 |
| worker block table（6.1） | 150 | 中 |
| 模型侧（6.2–6.4） | 800–1000 | 中：索引选行和补齐要保证各 rank 完全一致，否则集合通信会卡死 |
| CUDA graph（6.5 方案 A） | 200 | 中 |
| 测试 | 600+ | — |

- **显存**：stage 0 每张卡上 attention 权重变成 4 倍，KV 可用的显存会减少。请提供 PP0 启动日志里的 `Model loading took … GiB`，用来估算。
- **负载均衡**：请求固定在一个 shard 上，长 prompt 集中到某个 shard 时，其它 rank 要等它。
- **维护**：和上游合并时，第 5 节那些核心文件容易冲突。

## 9. 已确认的决策

1. S = stage 0。
2. CUDA graph 用方案 A（会改 `cudagraph_utils.py`）。
3. 同意修改第 5 节和 6.1 列出的核心文件。
4. 显存：实现时根据启动日志再评估。
5. prefix caching 放到最后单独提交。在那之前，开开关时如果 prefix caching 也开着，启动时直接报错。

## 10. 提交顺序

| 步骤 | 内容 |
|---|---|
| 1 | 配置开关 `--attention-dp-pp-ranks` 和启动检查；模型侧在实现完成前直接拒绝 |
| 2 | 调度器和 KV：按 shard 的 block id 区间、分配、抢占、`NewRequestData.attn_shard` |
| 3 | worker block table：id 换算、slot 掩码、zeroer 过滤 |
| 4 | 模型：子 batch、按索引选行和补齐、TP1 attention、MoE 走 EP4、Engram |
| 5 | CUDA graph 方案 A |
| 6 | prefix caching |

### 实现说明（第 4–6 步）

- 入口：`vllm/models/deepseek_v41/common/attention_dp.py`。`DeepseekV41ModelState.prepare_attn` 调 `AttentionDP.prepare` 构造本 rank 的子 batch（按索引选请求）、本地 block table 和 slot mapping，并为前向记下 `AttnDPStep`（`row_idx`、`inv_idx`、本地 padding）。模型前向里 `_sp_shard` / `_sp_gather` 在 stage S 上按这两个索引选行和还原。
- 每个 rank 的本地行数 `L`，各 rank 用同样的主机数据算出，不需要通信：
  - eager：各 shard token 数的最大值；
  - CUDA graph：`graph_local_len(T)` = `min(T, ceil(1.25·T/R))`（uniform decode graph 取整到整请求），只取决于 graph 的 token 数 `T`，所以 graph 形状和请求怎么分布无关。一步里最大的 shard 超过这个行数时，runner 通过 `ModelState.get_cudagraph_num_tokens` 改用更大的 graph；没有足够大的 graph 就跑 eager。
  - MoE 的 all-gather 是 `R×L` 行：请求集中在一个 shard 时，其它 rank 的行全是 padding；graph 步里平衡时也有 25% 的 padding 行。
- 子 batch 的设备字段（索引、positions、query_start_loc、seq_lens、block table）都在固定 buffer 里，FULL graph 捕获时和 replay 时读同一组地址。FULL graph 的子 batch 补齐到固定请求数 `min(graph 请求数, L/q)`。
- 某个 rank 这一步没有请求时，它用一个"替身请求"（一个 q 长度的 padding 请求，没有上下文，读 null block，不写 KV）跑 attention，所以 eager 和 graph 走同一条路径。
- dummy batch（没有 KV）：在 graph 尺寸范围内（捕获、warmup）按 graph 的形状执行；更大的（显存 profile）在每个 rank 上按"整个 batch 都在本 rank"执行，覆盖最坏情况。
- prefix caching（第 6 步）：同样的内容可以在多个 shard 上各缓存一份；在 shard 内查找只命中本 shard 的 block（`BlockPool.get_cached_block`）。没有 block 的请求在查找时选命中最长的 shard，命中一样长时选空闲 block 最多的，随后的 `allocate_slots` 沿用这个选择。copy-on-write 拷贝在 stage S 的 worker 上换算成本地 id。
- 限制：
  - stage S 上没有 decoder SWA bounded replay（SP 路径本来就不支持）；
  - 不支持 adaptive verification、specialized decode、MegaMoE、跨 stage 的 cache 共享 / relay、LoRA、KV transfer、HiSparse。
- stage S 的 attention 用全部 head（SM120 上是 FlashInfer 的 head 数特化）；FlashInfer 没有这个特化时启动会直接报错。

### stage 1（最后一个 stage）上的 attention DP（`--attention-dp-pp-ranks 1`）

目标布局：stage 0 是 TP4，stage 1 是 attention DP4 + EP4。和 stage 0 共用同一套机制，多了三件事：

- **出 stage：** target 的 hidden states 在 final norm 之后按 `inv_idx` 还原成整个 batch，logits 和采样看到的仍是完整 batch。DSpark 要用的 aux hidden states（第 37–39 层）在 replay 路径里先留在本 rank 的行上，回到 stage 的行之后再还原（`gather_aux=False`，然后对 `late_aux` 做 `_sp_gather`）。
- **SWA bounded replay：** 第 20 层之后仍只算每个请求最后 128 行（或 1 行）。每个 rank 只取自己请求的保留行；"这一步要不要裁剪"和补齐后的行数都在整个 stage batch 上算（`DeepseekV41ModelState._trim` + `AttentionDP.replay_rows`），各 rank 一致，不需要通信。replay batch 用现有的 `num_padded` 补齐，replay 层里 MoE 的 all-gather / reduce-scatter 行数相同。
- **DSpark drafter：每个 rank 一份，像 DP rank 一样只为自己的请求出草稿。**
  - runner 调 `propose` 前通过 `ModelState.draft_view` 拿到本 rank 的视图：target 的子 batch、本 rank token 对应的 hidden states / aux 行、本 rank 请求的 `num_sampled` / `num_rejected`；子 batch 的 block table 拷进 speculator 读的 `input_block_tables`。
  - 各 rank 的 draft 请求数补齐到最大 shard 的请求数（用 `DPSyncState(num_reqs=M)`，和 DP 的补齐一样）；eager 步也按补齐后的请求数采样（`samples_padded_reqs`），FULL graph 本来就是。
  - drafter 的 attention（全部 head）、dense、shared expert、draft KV 都只算 / 只存本 rank 的请求；draft 层的 MoE 专家 EP4。
  - drafter 的 embedding 和 lm_head 是 TP 切词表的（lm_head 与 target 共用）：进去前 all-gather 4 个 rank 的行，算完取回本 rank 的行（`gather_rows`，方案 b）。Markov head 是复制的，不受影响。
  - 草稿 token 最后 all-gather 一次，按 `req_inv` 还原成 batch 顺序。
  - 没有请求的 rank 用替身请求参与：它的 block table 行是 null block，DFlash 的 kernel 不会往 null block 写 KV；它的草稿被丢掉。
- **限制（启动时检查）：** 最后一个 stage 开 attention DP 时，speculator 只能是 DSpark，草稿采样为 greedy，不支持 `dspark_draft_topk`、watermark、batch-sharded sampling；其它限制同前。
