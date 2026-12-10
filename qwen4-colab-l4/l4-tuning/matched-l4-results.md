# Matched NVIDIA L4 benchmarks

## Coding harness

| GGUF | Profile | Decode (tok/s) | End-to-end output (tok/s) | Verified runs |
| --- | --- | ---: | ---: | ---: |
| Unsloth original | Stock llama.cpp | 54.6 | 34.4 | 3/3 |
| Unsloth original | Tuned chat | 106.5 | 65.1 | 3/3 |
| SC117 abliterated | Stock llama.cpp | 55.2 | 41.1 | 3/3 |
| SC117 abliterated | Tuned chat | 114.0 | 77.3 | 3/3 |

Both versions used `UD-Q3_K_XL` with llama.cpp b13077 on the same NVIDIA L4. Each trial started with a fresh Python fixture, used tools to read and edit files, and ran unit tests. Decode divides total output tokens by total generation time across the three trials. End-to-end output divides by total elapsed time, including prompt processing and tool calls.

Stock used upstream CUDA, a `Q8_0` KV cache, CPU sampling, and no speculative decoding. The tuned chat preset used the sparse Q4 CUDA patch, `Q4_0` KV, GPU sampling, an embedded MTP draft depth of three for Unsloth and five for abliterated, and a 128-token microbatch. Both used one slot and a 262,144-token context.

## Cold long-context retrieval

### Original L4

| GGUF | Profile | Prompt tokens | Time to first output (s) | Total (s) | Decode (tok/s) | Retrieval |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Unsloth original | Stock llama.cpp | 64,964 | 52.6 | 59.7 | 48.5 | Pass |
| Unsloth original | Stock llama.cpp | 249,934 | 254.1 | 261.6 | 42.4 | Pass |
| Unsloth original | Tuned chat | 64,964 | 57.9 | 64.2 | 58.5 | Pass |
| Unsloth original | Tuned long input (256) | 64,964 | 45.5 | 50.7 | 55.4 | Pass |
| Unsloth original | Tuned long input (256) | 249,934 | 212.5 | 217.9 | 50.4 | Pass |
| SC117 abliterated | Stock llama.cpp | 64,964 | 53.9 | 60.0 | 48.0 | Pass |
| SC117 abliterated | Stock llama.cpp | 249,934 | 255.0 | 261.0 | 41.7 | Pass |
| SC117 abliterated | Tuned chat | 64,964 | 57.0 | 63.6 | 47.4 | Pass |
| SC117 abliterated | Tuned long input (256) | 64,964 | 45.5 | 51.3 | 53.4 | Pass |
| SC117 abliterated | Tuned long input (256) | 249,934 | 212.4 | 220.2 | 43.1 | Pass |

### Replacement L4

| GGUF | Profile | Prompt tokens | Time to first output (s) | Total (s) | Decode (tok/s) | Retrieval |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Unsloth original | Tuned long input (256) | 64,964 | 46.0 | 51.0 | 57.0 | Pass |
| Unsloth original | Tuned long input (256) | 249,934 | 211.3 | 216.6 | 51.7 | Pass |
| Unsloth original | Tuned long input (384) | 64,964 | 42.3 | 46.9 | 59.6 | Pass |
| Unsloth original | Tuned long input (384) | 130,940 | 92.0 | 97.0 | 55.0 | Pass |
| Unsloth original | Tuned long input (384) | 249,934 | 201.4 | 206.6 | 50.2 | Pass |
| SC117 abliterated | Tuned long input (256) | 64,964 | 45.7 | 51.5 | 53.1 | Pass |
| SC117 abliterated | Tuned long input (256) | 249,934 | 211.0 | 218.5 | 44.4 | Pass |
| SC117 abliterated | Tuned long input (384) | 64,964 | 42.4 | 48.3 | 54.1 | Pass |
| SC117 abliterated | Tuned long input (384) | 130,940 | 92.1 | 96.4 | 51.9 | Pass |
| SC117 abliterated | Tuned long input (384) | 249,934 | 201.3 | 206.1 | 49.3 | Pass |

Each request started with a cold prompt and checked retrieval of three codes. The 384-token microbatch was verified against a fresh 256-token control on the replacement L4.

[Per-trial measurements](matched-l4-measurements.json) and [model revisions and launch flags](matched-l4-profiles.json).
