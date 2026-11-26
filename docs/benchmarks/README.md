# Benchmarks

Measured speed and memory of the models on the native engine on each supported platform, the
devices they were measured on, and how to measure your own device are in the
engine's [Benchmarking guide](../../edge0-infer/docs/benchmarking.md)
([reference figures](../../edge0-infer/docs/benchmarking.md#reference-figures)).

To share a result, post the `edge0-infer bench` summary with your device,
memory and storage type in
[GitHub Discussions](https://github.com/Edge0-AI/Edge0/discussions).

The speed and quality of edge0-145b and edge0-120b, which run on edge0-strata, are on their
[model page](../models/edge0-145b.md).

For the delegated CUDA engine on DGX Spark, see the opt-in
[GB10 prefill tuning recipe and paired TTFT protocol](gb10-prefill-tuning.md).
The [workspace and automatic prefix-cache report](gb10-workspace-prefix.md) separates fresh-input timings
from repeated document questions and records the workspace candidates that were not selected.
