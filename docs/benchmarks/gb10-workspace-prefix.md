# GB10: prompt workspaces and document-prefix reuse

This opt-in change targets Edge0-145B Q3_K on DGX Spark. It reuses the existing CUDA kernel archives and GPU vision binary; the host C++ entry point is rebuilt;
no CUDA source, model weights, routing count, KV precision or approximation switch is changed. The context remains
262144 tokens. Cold input and cached document questions are separate measurements.

## Launch and memory budget

<!-- selected-launch-begin -->
The selected deployment **keeps borrowed workspaces**. The separate-buffer trials did not provide a reliable
latency improvement and regressed short inputs. Automatic prefix pinning is enabled:

```sh
edge0-infer serve --model "$EDGE0_MODEL_DIR" --strata-dir "$EDGE0_STRATA_DIR" \
  --device cuda:0 --context 262144 --model-option du=q8 --model-option ple-io=direct \
  --strata-prefill auto:32768 --strata-prefill-workspace borrow \
  --strata-prefix-cache auto --strata-arg --mmap-experts
```

Keep the deployment's existing API key, host, port and 16384 MiB reserve. Build the updated host entry point and
CPU CLI, and use the updated Python server; CUDA kernel sources remain unchanged.
<!-- selected-launch-end -->

The CLI supports `--strata-prefill-workspace borrow|separate`. Separate buffers keep the prompt workspace outside
the expert cache, avoiding its temporary loan and refill. It consumes more memory and may make a smaller GPU's
expert cache smaller. It requires a fixed `--strata-prefill N`; the CLI rejects automatic chunks instead of letting
the engine silently choose 2048. No option changes the default template for other deployments.

Keep the 256K context, GPU vision, memory reserve, D/U precision and sampling fixed when comparing workspaces.
Check the loaded expert count, system available memory, cgroup peak and OOM events. An extra workspace is useful
only when its measured latency and memory cost justify it.

## Unified-memory planning fix

The owned-workspace fit check previously used raw `cudaMemGetInfo`, even though expert-cache sizing already used
`device_free_bytes()` to count reclaimable clean file-cache pages on unified-memory GPUs. On the tested GB10,
this reduced requested 32768- and 16384-token chunks to 6144 while tens of GiB remained available to the OS.
The host fit check now uses that existing UMA-aware budget, capped by the host/cgroup availability when it exceeds
CUDA's raw figure. The 512 MiB library headroom and allocation-failure fallback remain in place. Discrete-device
budgeting keeps its normal device-memory basis. This is host-side planning, not a CUDA kernel or precision change.

## Reuse a document with ordinary API calls

`--strata-prefix-cache auto` enables an optional Python-server policy. Use the **same checkout's** `edge0-strata`
server code with the existing engine binary. Updating only the CLI cannot add this server policy.

```json
{
  "model": "edge0_145b",
  "messages": [
    {"role": "user", "content": "The long, unchanged reference document goes here."},
    {"role": "user", "content": "The current question goes here."}
  ],
  "max_tokens": 256,
  "stream": true,
  "stream_options": {"include_usage": true},
  "chat_template_kwargs": {"enable_thinking": false}
}
```

Keep the document and earlier messages byte-identical, including tool definitions and message ordering, and change
the final question. The policy pins the boundary before the final user message when the actual rendered prefix is
at least 8192 tokens and the remaining suffix is no more than 1024 tokens. It does not rewrite, summarize, truncate
or normalize the prompt. Exact token-prefix checks in the engine still decide reuse.

An explicit `strata_prefix` keeps priority, including a different document boundary. `strata_checkpoint: false`
disables automatic pinning for that request. Images, short prefixes, long tails and assistant continuations use
the existing behavior. The cache is bounded, needs at least three checkpoints, and pins one prefix at a time;
alternating documents can use the existing conversation parking budget. Restarting the engine loses these states.

Inspect `usage.prompt_tokens_details.cached_tokens` and `timings.cache_n` to verify actual reuse. A large first
document still requires a full input pass. The fast repeated-question figures must not replace cold-input numbers.

## Measurements

<!-- measured-results-begin -->
| Input tokens | Control cold TTFT (s) | Selected cold TTFT (s) |
|---:|---:|---:|
| 1,024 | 1.516 | 1.517 |
| 2,048 | 2.349 | 2.391 |
| 3,072 | 3.098 | 3.228 |
| 32,768 | 27.128 | 27.230 |
| 65,536 | 54.039 | 54.047 |

One matched run per row, identical input hashes, 128 output tokens, temperature 0, thinking off, idle for three seconds, zero prefix reuse. Cold latency is essentially unchanged.

| Document | Scenario | Control TTFT (s) | Selected TTFT (s) | Reused tokens: control → selected |
|---:|---|---:|---:|---:|
| 32,768 | repeat-a | 27.138 | 0.633 | 0 → 32,740 |
| 32,768 | return-a | 27.006 | 0.874 | 0 → 32,740 |
| 65,536 | repeat-a | 27.690 | 0.638 | 32,768 → 65,508 |
| 65,536 | return-a | 27.845 | 1.210 | 32,768 → 65,508 |

All eight reference-code checks per profile passed, including switching to document B and returning to A. First document reads remain full prefill work.

| Separate workspace screen | 3K median TTFT (s) | 32K median TTFT (s) | 64K median TTFT (s) |
|---|---:|---:|---:|
| Requested 32K, fell back to 6144 | 3.256 | 28.908 | 57.451 |
| Requested 16K, fell back to 6144 | 3.085 | 28.772 | 57.295 |
| Actual 32K, UMA host fix | 4.432 | 26.706 | 55.261 |

The first and third screens have two samples per size; the 16K screen has one. These candidates are not enabled in the selected deployment. Raw credential-free data: [gb10-workspace-prefix-results.json](gb10-workspace-prefix-results.json).
<!-- measured-results-end -->

The reference-code fixture puts a different synthetic code in the middle of each document. The sequence is document
A, a changed question about A, a different document B, then a return to A. Every answer must retrieve its own code.
Reports retain input/document hashes, actual input and cache counts, client TTFT and engine timings. They contain
no credentials, endpoint, document text or answer text. The optional cases file contains synthetic fixture text.

## Reproduce

```sh
export EDGE0_BASE_URL="http://127.0.0.1:8000/v1"
export EDGE0_API_KEY="YOUR_PRIVATE_TOKEN"

python3 edge0-infer/tools/bench_ttft.py \
  --sizes 3072,32768,65536 --runs 2 --max-tokens 128 --seed 20261210 \
  --cases /tmp/workspace-cases.json --label control --out control-cold.json

python3 edge0-infer/tools/bench_prefix_cache.py \
  --sizes 32768,65536 --seed 20261210 \
  --cases /tmp/prefix-cases.json --label control --out control-prefix.json

# Restart with the selected workspace and automatic prefix policy, then run:
python3 edge0-infer/tools/bench_prefix_cache.py \
  --sizes 32768,65536 --seed 20261210 --require-hit \
  --cases /tmp/prefix-cases.json --label optimized --out optimized-prefix.json
```

Both tools wait for idle and reject overlapping or queued inference using request counts and inference history.
The cold tool requires zero prefix reuse; the prefix tool permits and reports it. A rejected prefix step preserves
all accepted steps. `--resume` retries missing steps and prepares their predecessor state. A rejected cold document
that was already cached needs a fresh synthetic fixture and remeasurement of that affected pair, not unrelated
completed cases. Compare input hashes before publishing paired results.

## Validation and rollback

<!-- regression-results-begin -->
Passed registry unit tests, delegated CLI integration, 368 server tests, 77 DeepSeek compatibility tests (one skipped),
9 cold/SSE harness tests and 2 prefix-harness tests. Long-context cold and cached queries retrieved all three facts
at about 16K and 261.8K input tokens. The 261825-token follow-up reused 261788 tokens and reached its first token
in 0.962 s. Context overflow and unreadable images returned HTTP 400. PNG structured grounding, JPEG SSE invoice
OCR and text arithmetic passed. Old and new executable CUDA device-code sections were byte-identical (SHA-256
`d71c0ff9012a54ce8f822433f361f84eff6645052706d8dd6dab5ca554a8e811`).
<!-- regression-results-end -->

Remove the two new override flags to return to the template's policy; explicitly choose `--strata-prefix-cache off`
when reusing a custom template that enabled it. Preserve the model, token file, context, vision and memory settings.
The host planner needs rebuilding/relinking; the CUDA kernel sources are unchanged and existing compatible kernel objects can be reused. No model-weight download is required. The previous cold-input tuning remains documented in
[the prefill report](gb10-prefill-tuning.md).
