# Benchmarks

Baseline numbers for the lattice inference engine. Re-run after any change
that could affect the hot path (tokenization, forward pass, sampling).

## Phase 0.3 — Baseline (CPU-only)

### Environment

- **Hardware:** Intel i7-8565U, 8 GB RAM, CPU-only (no GPU offload)
- **Model:** TinyLlama-1.1B-Chat, Q4_K_M quantization
- **Build:** Release, default CMake flags
- **Prompt:** "The quick brown fox jumps over the lazy dog." (9 tokens)

### Command

```bash
./tools/lattice_bench \
    --model ~/.cache/llm-models/tinyllama-1.1b-chat-q4.gguf \
    --n-tokens 32 --n-runs 3 --warmup 1
```

### Results

| Metric            | mean    | median  | stddev | min     | max     | unit  |
|-------------------|---------|---------|--------|---------|---------|-------|
| Prefill time      | 255.078 | 256.123 | 4.026  | 249.709 | 259.402 | ms    |
| Generation speed  | 33.559  | 33.285  | 0.696  | 32.877  | 34.515  | tok/s |

### Notes

Prefill processes all prompt tokens in a single forward pass. Generation
speed is measured over the autoregressive loop (one token per forward
pass, greedy sampling).
