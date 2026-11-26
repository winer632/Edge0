# Edge0 145B prompt latency tuning on GB10

This is an opt-in configuration for Edge0-145B Q3_K on one 128 GB DGX Spark (GB10, CUDA 13.0). It changes the host expert source and prompt chunk ceiling. No CUDA kernels, model weights, routing settings, or approximation switches were changed. Other hardware and models need their own measurements; the project's defaults remain unchanged.

## Run the tuned configuration

Rebuild only `edge0-infer` with its CPU preset; reuse the existing CUDA Strata engine:

```sh
cd edge0-infer
cmake --preset cpu
cmake --build --preset cpu --target edge0-infer

build/cpu/bin/edge0-infer serve \
  --model "$EDGE0_MODEL_DIR" \
  --strata-dir "$EDGE0_STRATA_DIR" \
  --device cuda:0 --context 262144 \
  --strata-prefill auto:32768 \
  --strata-arg --mmap-experts
```

Add `--host <LAN address> --api-key-file <private token file>` when serving other machines. Tokens do not belong in source control or benchmark reports.

`--strata-prefill` rewrites exactly one `--prefill` argument in the delegated launch template, or appends it when absent. It accepts `auto`, `auto:16384`, `auto:32768`, and fixed multiples of 256 from 256 to 32768. `auto:N` is a ceiling for the memory planner, not a promise that every request uses N tokens per chunk. Invalid values, repeated overrides, and ambiguous templates are refused before starting the engine. The option applies to CUDA delegated models; Metal rejects it. Without the option, the template is unchanged.

`--mmap-experts` avoids the extra pinned resident expert arena. Expert data is available through the model files and OS cache while the GPU cache remains populated. This substantially increased available system memory on the test machine. Loading the GPU expert cache took longer than the arena configuration; request timings below are for an already loaded, warmed model, not process startup.

Keep the existing vision configuration, INT8 KV, D/U precision, context limit, GPU memory reserve, and sampling options when comparing profiles. Vision was enabled on the test host, but the latency samples contain text only. This configuration does not enable a vision encoder on an otherwise text-only installation.

## Paired measurements

<!-- measured-results-begin -->
| Input tokens | Control TTFT (s) | Tuned TTFT (s) | Reduction | Control decode tok/s | Tuned decode tok/s |
|---:|---:|---:|---:|---:|---:|
| 1,024 | 1.700 | 1.673 | 1.6% | 25.5 | 27.1 |
| 2,048 | 2.528 | 2.481 | 1.9% | 27.4 | 25.8 |
| 3,072 | 3.384 | 3.299 | 2.5% | 28.6 | 27.7 |
| 32,768 | 29.714 | 27.494 | 7.5% | 28.3 | 27.6 |
| 65,536 | 58.964 | 54.384 | 7.8% | 27.8 | 27.8 |

Median of three samples per cell. All 30 input hashes match their paired counterpart, all samples reused zero prefix tokens, and a persistent server-log audit found no overlapping inference. System-available memory after the run was 16.64 GiB for control and 54.28 GiB for the tuned profile. These snapshots are not peak process-memory figures.
<!-- measured-results-end -->

The machine used Ubuntu 24.04 ARM64, NVIDIA driver 580.178.04 and CUDA 13.0. The engine reports Strata 0.1.55. Context capacity was 262,144 tokens; the GPU vision encoder remained resident. Decode used the existing MTP settings, temperature 0, thinking disabled, and exactly 256 output tokens. Each input size has three samples per profile. Synthetic Chinese reference material and the final generation task are held identical between profiles using saved cases and input hashes. These are deployment samples, not a throughput SLA or a universal model-quality evaluation.

Reports include client TTFT (request to first non-empty SSE content), engine prefill timings, decode tokens/s, and total wall time. Decode speed excludes prompt processing; end-to-end output tokens/s includes it. The report does not store credentials, endpoint addresses, prompts, or answers.

## Reproduce the timing protocol

Run the control profile with the original template settings, then restart with the tuned configuration and run the second command. Use an idle model and the same client and saved cases:

```sh
export EDGE0_BASE_URL="http://127.0.0.1:8000/v1"
export EDGE0_API_KEY="YOUR_PRIVATE_TOKEN"

python3 edge0-infer/tools/bench_ttft.py \
  --label control --model edge0_145b \
  --sizes 1024,2048,3072,32768,65536 --runs 3 --max-tokens 256 \
  --seed 20261126 --cases /tmp/gb10-paired-cases.json --out control.json

# Restart the engine with the tuned flags before measuring this profile.
python3 edge0-infer/tools/bench_ttft.py \
  --label optimized --model edge0_145b \
  --sizes 1024,2048,3072,32768,65536 --runs 3 --max-tokens 256 \
  --seed 20261126 --cases /tmp/gb10-paired-cases.json --out optimized.json
```

The tool uses the delegated server's `/status` and Messages token-count endpoint. A short warm-up calibrates the count-to-Chat template difference. Each measured request must match its target input count, generate the configured output count, and reuse zero prefix tokens.

Before each sample the model must be idle for at least three seconds. After it, the inference counter must have increased by exactly one, there must be exactly one new inference log record, and no request may remain active or queued. This also rejects competing requests that timed out in the queue without entering the inference counter. Accepted samples are retained; only the affected sample is retried, up to `--max-attempts`.

A rejected request may already have cached its prompt. The retry therefore constructs a fresh nonce and updates that case in `--cases`. Check `input_sha256` for each size/run before a paired comparison. If a retry changed a case after the control was measured, remeasure that affected pair; do not compare different prompts or substitute cache-hit timings.

```python
import json

a = json.load(open("control.json"))
b = json.load(open("optimized.json"))
left = {(r["input_tokens"], r["run"]): r for r in a["samples"]}
right = {(r["input_tokens"], r["run"]): r for r in b["samples"]}
assert left.keys() == right.keys()
assert all(left[k]["input_sha256"] == right[k]["input_sha256"] for k in left)
```

## Regression checks

The selected configuration passed:

- Three exact key/value retrievals near 5%, 50%, and 95% of 15,993-token and 261,795-token prompts.
- PNG color, shape, and printed-code recognition with JSON-object output.
- JPEG invoice reading over SSE, including its completion marker.
- HTTP 400 for an unreadable image, and a pure-text arithmetic check.
- The existing delegated-server integration suite, registry unit tests, and TTFT isolation/SSE parser tests.

Chunk geometry can change floating-point rounding and wording even with greedy sampling. These checks establish the recorded cases, not bitwise identity or all downstream business accuracy. KVA and other approximate prompt paths were not enabled. Prefix-hit speed is a separate scenario and is not mixed into these cold-input figures.

## Rollback

Remove `--strata-prefill` and `--strata-arg --mmap-experts` from the launch command, restore any separately edited engine template, and restart during an idle interval. Keep the token file, model directory, context, and vision settings. No CUDA rebuild or model redownload is needed.

The raw, credential-free measurements are in [gb10-prefill-tuning-results.json](gb10-prefill-tuning-results.json).
