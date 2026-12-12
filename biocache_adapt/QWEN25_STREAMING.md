> For the byte-budgeted MemInStream driver, see [MEMINSTREAM.md](MEMINSTREAM.md).

# Native Qwen2.5-VL streaming adapter

Use `biocache_adapt.QwenStreamAdapter` for the common Qwen2.5-VL backbone. Each fork contains a standalone runtime and a method-specific `qwen_policy.py`. Original upstream and legacy entry points remain available.

## Selecting a local checkpoint

Run `python -m biocache_adapt.qwen_stream --help` from this fork. Pass the model directory with `--model-path`. The adapter reads its configuration to select the backbone. SmolVLM2-500M, InternVL3.5-1B, Qwen3-VL-2B-Instruct and Qwen2.5-VL-3B-Instruct use Transformers 4.57.3. InternVL also uses timm and einops. For Qwen3.5-2B, use a separate environment with Transformers 5.3.0 for its hybrid attention cache.

## Environment and tests

Python 3.11, PyTorch 2.9.0+cu128, Transformers 4.57.3. GPU inference uses frozen BF16 weights and native SDPA, GQA, vision encoding and MRoPE.

```bash
conda activate biocache-baseline-DSCache
pip install -r biocache_adapt/requirements-qwen.txt
python -m biocache_adapt.test_qwen_stream
```

Tests run a randomly initialized tiny **real Qwen2.5-VL** on CPU. Set `DSCACHE_TEST_PROCESSOR` to a local Qwen2.5-VL processor directory (3B or 7B) if the default `/publicdata/model/Qwen2.5-VL-7B-Instruct` is unavailable; tests do not load checkpoint weights. They exercise the native video encoder and decoder, query rollback, real PTS, history reads, odd/even latest frames, stream reset, option parsing, dialogue chronology, and storage-budget failures. They also compare continuous positions against the fork's original `get_rope_index_multiple` and the stock Qwen2.5-VL single-grid implementation, and check raw-key rotation against the stock Qwen operator in FP32 and BF16. CPU affinity and frozen weights are checked. Real-checkpoint GPU execution and benchmark quality/latency validation remain pending.

## Usage

```python
from biocache_adapt import QwenStreamAdapter, StreamConfig
adapter = QwenStreamAdapter.load(StreamConfig(
    model_path="/publicdata/model/Qwen2.5-VL-7B-Instruct", device="cuda:0"))
adapter.open_stream("video-id")
adapter.prefill_until(1.0, [(0.0, image0), (1.0, image1)])  # PIL RGB
answer = adapter.answer({"question": "What happened?", "query_time": 1.0})
# Insert only explicitly visible benchmark conversation events:
adapter.inject_dialogue(1.0, "assistant", answer)
report = adapter.close_stream()
adapter.dispose()
```

Prepare ordered `frames.jsonl` (`timestamp`, `frame_path`) and `queries.jsonl` (`query_time`, `question`; optional `query_id`, `prompt`, `options`, `multiple`). An explicit `prompt` takes precedence over fallback option formatting, which avoids re-adding a matching option label. Frame paths are relative to the manifest. Timestamps are actual video PTS in seconds; the benchmark driver performs common 1-fps sampling. Adapters consume external frames and never seek source videos.

```bash
python -m biocache_adapt.qwen_stream \
  --model-path /publicdata/model/Qwen2.5-VL-7B-Instruct \
  --device cuda:0 --frames-jsonl frames.jsonl --queries-jsonl queries.jsonl \
  --output outputs/qwen_answers.jsonl --max-new-tokens 256
```

`--config settings.json` overrides `StreamConfig` fields, including method parameters and optional `total_budget_bytes`; its values take precedence over CLI values. Resolved settings appear in every output record.

## Common protocol

- Batch 1, greedy decoding, no repetition penalty, at most 256 new tokens, all native EOS IDs.
- RGB, preserve aspect ratio, maximum 153,664 pixels, dimensions divisible by 28. The minimum representable side is 28 pixels; normal benchmark-sized inputs are downscaled only.
- Consume two visible frames per Qwen temporal patch. At an odd-tail query, privately repeat the last visible frame. Never commit it twice or read the next frame early.
- Spatial positions use native MRoPE. Temporal positions use real first-frame PTS times the model's `tokens_per_second` (2 for the target 7B checkpoint). Retained keys preserve source rotation. Text positions start above the maximum source coordinate.
- Questions are absent from history prefill; query/generated KV is private. Explicit dialogue events are checked against query time and replayed in the query branch. Answers are not automatically added. Judge references and future messages must never be injected.
- LiveVLM/StreamingTOM select history at each native attention layer using its real current Q. A correctly sized causal mask hides later question tokens after selection. Native model forward functions are preserved.
- Restrict the process and existing compute threads to the same maximum two CPU cores; cap PyTorch/BLAS at two threads. External video decoding must apply the same cap.
- Choice parsing requires the exact option set. Ambiguous, invalid and out-of-range outputs remain invalid. Return open responses to the official task scorer unchanged. Benchmark-specific judges and tool environments belong in the benchmark driver.

## Memory and budgets

`report()` separates common model weights, extra static state and persistent history. History includes CPU/GPU KV, archives, representatives, indices, decoded pending frames, metadata and explicit dialogue. Tensor/NumPy backing storage is deduplicated. Python metadata uses a recursive `sys.getsizeof` estimate. Reports also include process RSS/PSS/swap and lifetime peak RSS, disk history (zero here), device CUDA allocated/reserved peaks, phase wall time, observed prepared-vision/query-KV workspace bytes and resolved configuration. `temporary_state()` exposes live query KV and Query observations; operator-internal intermediates are covered by allocator/process peaks. Failed CLI runs write a separate `*.failure.json` record before exiting with an error.

CUDA peaks include model weights and query workspaces. Phase wall time is measured on the host: synchronized CUDA profiling is required for latency claims. Python metadata is an estimate rather than an allocator census.

Defaults track native growth; they are **not equal-total-byte budgets**. Retrieval token limits do not cap CPU/quantized archives. Optional `total_budget_bytes` raises `MemoryError` and records a violation when persistent plus extra static storage exceeds the cap. It does not silently alter method eviction or truncate archives. Calibrate method controls against actual total bytes before comparison and mark over-budget runs as failures. Tiny-model storage numbers are test diagnostics.

## Method integration

Without a byte budget, the legacy defaults keep 4 recent temporal pairs as visual features and 16 historical pairs as long-term FIFO KV. The MemInStream driver instead derives historical capacity from the total-byte budget described in MEMINSTREAM.md. Each short-buffer eviction writes one pair to long-term KV. By default each query freshly prefills recent features onto a private copy of all retained history. The frozen vision encoder runs once per completed pair; recent features replace the original raw-frame short buffer. Pair counts differ from original single-frame CLI counts. Native source-position MRoPE replaces upstream global forward patches.

For the Qwen2.5-VL-3B StreamingBench port, use `independent_recent=true`, `short_pairs=2`, `long_pairs=13`, `history_read_stride=2`, `max_pixels=153664`, and leave `total_budget_bytes` unset to use the 13-pair FIFO. Set the 3B model path and 16 generated tokens at the StreamingBench entry point. With legacy defaults (`latest_frame_scale=1.0`, `continuous_mrope=false`), the two recent pairs and any query-only padded tail are encoded from the system prefix without history. The question then attends to `[system prefix, sampled history, recent, optional padded tail]`. All keys keep their source MRoPE; the padded tail uses the same pixel cap.

`history_read_stride` defaults to 1 (read every available pair). Optional `history_read_window_pairs` defaults to `None` (no additional window); a nonnegative value restricts reads to the most recent N retained pairs before applying the stride, with 0 disabling history reads. The read settings do not change archive capacity. For stride N, the port mirrors upstream `ls_N` pair selection: align complete groups of N pairs to the end of the read window and take the first pair in each group. Thus a full 13-pair archive with stride 2 reads zero-based indices 1, 3, 5, 7, 9 and 11. `adapter.policy.stats(adapter)` exposes the selected timestamps and token count with these options enabled.

### Opt-in StreamingBench behavior

Both options require `independent_recent=true` on native Qwen2.5-VL and can be enabled separately. Set them before opening a stream. Other backbones and the built-in MemInStream driver keep their existing behavior.

- `latest_frame_scale=2.0`: pass **full-size decoded RGB** to this adapter. Ordinary inputs still target at most `max_pixels`; the query-only latest visible frame targets at most `max_pixels * latest_frame_scale²` (614,656 pixels at the default cap). Both use the same downsampling and 28-pixel alignment rules; full-size input does not imply upsampling past the source. DSCache uses the most recent `2 * short_pairs + 1` visible frames. It rebuilds the ordinary video **without the latest frame**, regardless of parity, and encodes the latest frame in a separate temporal patch by duplicating only itself. An odd ordinary sequence is padded with its own last frame. Only real, aged-out frame pairs enter the archive and only at ordinary resolution. At most one extra raw frame waits for its archive partner, so persistent raw storage is bounded by `2 * short_pairs + 2` frames (six for `short_pairs=2`). Its actual bytes are included in persistent memory reporting; strict capacity sizing reserves space for the full window plus the possible lag.
- `continuous_mrope=true`: retain pre-RoPE projected K and original V instead of storing source-rotated K. Archived pairs are prefilled against the then-retained FIFO at contiguous positions. At query time the visual KV order is `[one system prefix, selected long grids, ordinary recent grids, optional separate latest grid]`. For the ordinary video grid the temporal coordinate advances by Qwen's `tokens_per_second` per grid step (no PTS/stride gaps); height and width follow the actual merged grid. The separate latest grid starts above the maximum preceding coordinate, and text and generation continue after the visual maximum. The query branch applies the native MRoPE formula once to the rebased K and leaves V and the archive unchanged.

Continuous re-positioning is not equivalent to rerunning one native forward over the final video prompt. As in upstream DSCache, deep-layer K/V retain the hidden states from their original conditioning: recent frames were prefilled from the prefix without long history, and archived pairs saw the FIFO and positions present when they were written. Selecting, rebasing or evicting old K does not retroactively change those hidden states. The CPU checks establish coordinate/rotation parity, not end-to-end equivalence with the older upstream runtime or benchmark score parity.

## Validation limits

This is a port of upstream mechanisms to a common Qwen backbone. Temporal and positional changes are explicit above; numerical identity and quality parity with original backbones have not been established. Report the backbone and port revision with results. Real-7B GPU validation, official benchmark-driver/scoring execution and equal-byte calibration are subsequent experiment stages.
