# Earlier ports

Resolutions by pattern. Each port's full list is its merge commit message:
`git log --merges --first-parent --format='%h %s%n%n%b' <port branch>`.

## Upstream refactored or renamed

- 20261231, DSv4.1 `model_state.py`: upstream split `_prepare_replay_batch`
  and added `_replay_forward_context(..., kv_start, first_kv_start)`; the fork
  had renamed the replay start to `rebuilt_start`. Git merged upstream's new
  calls with the old name, so both had to get `rebuilt_start`.
- 20261231, Rust: upstream moved `cmd/src/cli.rs` to `cmd/src/frontend/cli.rs`
  and the RL routes into `routes/rl`; the fork's flags
  (`expose_deployment_info`, `enable_responses_api_store`, typed
  `--anthropic-disabled-thinking-effort`) moved with them. Fork fields on
  shared types broke upstream code that merged cleanly: patterns needed
  `ChatMessage::Assistant { content, .. }` and literals `definition: None`.

## Upstream deleted code

- 20261231: upstream removed the Ampere kernels (#77746). The Engram
  `_gather_columns` / `set_column_gather` hooks served only them and went
  too; the Engram KV lookahead and chunked all-reduce stayed. A fork test
  importing the deleted Ampere reference quantizer switched to an existing
  MXFP4 test helper.
- 20261224: upstream removed the Ampere mHC path; the fork's opt-in b12x
  `mhc_pre_delayed` fallback stayed.

## Upstream generalized a fork special case

- 20261231, FlashInfer MoE-EP (#78472): upstream now runs MXFP4 weights as
  stored on every kernel and added a `cutedsl_mxfp4` branch with SM10x
  configs. It was guarded with `not sm120` so the SM120 megakernels keep their
  own configs, and SiTU (which they lack) is rejected on SM120.
- 20261231, MoE-EP workspaces: upstream's `max_num_tokens_across_dp()` is used,
  with the fork's fallback to the local token count on SM120 without DP.
- 20261231, `_use_v41_mxfp8_kv_record`: upstream added XPU and dropped
  Ampere; the fork's SM12x families (120, 121) stayed.

## Fork replaced a module upstream still fixes

- 20261231, Rust Anthropic routes: the fork's implementation stayed (upstream's
  `response.rs`, `stream.rs` and `validate.rs` deleted); upstream's
  thinking-token usage (#77281) and unsanitized error logging (#75222) were
  ported into it.

## Both kept

- 20261231, DFlash: upstream's draft parallel config and context-rows-only
  store, plus the fork's NVFP4 KV fallback and context K/V timing.
- 20261231, shared experts: upstream's device-neutral streams, plus the fork's
  FULL-graph decode token threshold.
- 20261211, adaptive verification: upstream's array budget, plus the fork's
  cost model, refresh and cost-aware padding.

## Told to the user

- 20261231: DeepGEMM turns off on SM12x with nvcc older than 13.0 (#69260);
  PP metadata-only sends now wait for the receiver (#75201).
- 20261231: push protection flagged a class name in upstream
  `tests/quantization/test_fp8.py`; the user allowed it.
