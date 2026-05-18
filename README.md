# Lattice

Knowledge-graph-conditioned decoding for llama.cpp.

Lattice is a C++17 wrapper around llama.cpp. It biases token-level decoding using
a knowledge graph. The goal is to push generation toward content consistent with
the graph without retraining, retrieval, or changing the generation API.

## How it works

### Token-space matching
Entity names are tokenized once at load time with the bound model's tokenizer,
and the resulting token sequences are built into an Aho-Corasick automaton. Each
token the model emits advances the AC state in O(1); whenever a full entity match
completes, that entity is pushed into the recency window. The model's output
stream and the graph index live in the same token space, so the running context
is never re-tokenized.

### Recency bias
Boosts the logit of the first token of each forward neighbor of every entity
still in the recency window. Accumulation on the same target token is capped at
`bias_cap`. Additive on the pre-softmax logits; sampling is otherwise untouched.

### Completion bias
When the model has emitted a prefix of an entity (a partial AC match), boosts
the logits of every token that would advance the AC state one step deeper into
the trie. Additive, sharing the recency bias's `bias_cap`.

## Quick start

### Building

llama.cpp is vendored as a submodule:

```sh
git clone --recursive <repo-url> lattice
cd lattice
cmake -B build -S .
cmake --build build -j
```

A quantized GGUF model is also required at runtime.

### Example

```cpp
#include "model.hpp"
#include "graph.hpp"
#include "decoder.hpp"
#include "arena.hpp"

auto model = lattice::Model::load("tinyllama.gguf");
auto graph = lattice::Graph::load("triples.tsv");
graph.bind_to_model(model);

lattice::LatticeConfig cfg;
cfg.bias_strength = 1.5f;  // default

lattice::Decoder decoder(model, graph, cfg);
lattice::Arena   arena;
auto result = decoder.generate("Some prompt", arena);

std::string out = model.detokenize(result.tokens);
```

The most important parameters of `LatticeConfig`:

- `bias_strength` — value added to a token's logit each time a bias
  source picks it. Shared by both recency and completion bias. Per-token
  accumulation is capped by `bias_cap`; `0.0f` disables biasing.
- `recency_window_k` — size of the ring buffer of recently-matched
  entities. If a matched entity is still in this buffer, the recency
  bias fires on the first token of its forward neighbors.
- `completion_bias` — toggle the completion bias on/off, independent
  of the recency bias.

## Benchmarks

Both benchmarks share the same config: `bias_strength=1.5`, `bias_cap=4`,
`completion_bias=on`, `recency_window_k=8`. Model: TinyLlama-1.1B-Q4 on CPU.

### Factual probes

100,000 cloze probes synthesized from FB15k-237 triples (e.g.
*"the form_of_government of Dominican_Republic is ___"*), scored teacher-forced.
**top-1** and **top-5** are per-position hit rates: how often the gold token
appears in the model's top-1 / top-5 predictions. **mean log P** is the average
log-probability of the gold token across positions. Higher is better.

| metric     | baseline | lattice | delta   |
|------------|---------:|--------:|--------:|
| top-1      |    31.0% |   35.9% | +4.9 pp |
| top-5      |    43.1% |   47.7% | +4.6 pp |
| mean log P |  -5.7434 | -5.1800 | +0.5634 |

Latency is unchanged (~242.8 ms/probe).

### Sentinel

Token-level perplexity on a ~2.5k-token Project Gutenberg excerpt of *Walden*
Ch. 2, a passage with no FB15k-237 entities by design. **Perplexity** =
`exp(-mean log P)` over the corpus; lower is better, and the delta should be
small — biasing must stay near-neutral on prose without graph entities.

| metric     | baseline | lattice | delta  |
|------------|---------:|--------:|-------:|
| perplexity |  32.7255 | 32.8130 | +0.27% |

Biasing leaves non-factual prose effectively untouched.

### Reproducing

Fetch and resolve the FB15k-237 KG (Microsoft Research bundle +
KG-BERT entity name mapping):

```sh
./bench/data/fetch_fb15k237.sh
```

Cloze probe evaluation:

```sh
./build/bench/lattice_eval \
    --model  path/to/model.gguf \
    --graph  path/to/triples.tsv \
    --max-probes 100000 \
    --out-tsv  /tmp/probes.tsv
```

Neutral-prose perplexity sentinel:

```sh
./build/bench/lattice_perplexity \
    --model  path/to/model.gguf \
    --graph  path/to/triples.tsv \
    --corpus bench/data/neutral_sample.txt
```

## Limits

- Scoring is teacher-forced: the model sees the gold prefix at every answer
  position, which likely overstates what real autoregressive greedy decoding
  would match.
- The graph is static and loaded at startup; there is no online ingestion.
