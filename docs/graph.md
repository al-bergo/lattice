# Graph subsystem

The knowledge graph layer Lattice queries during inference to bias
generation toward facts. Loaded once at startup, read-only for the
session, queried in the hot decoder loop.

Sits behind one facade class, `lattice::Graph` (`src/graph.hpp`),
which composes three substructures plus the name maps used for
loading and debug lookup.

## The three layers

All three use compressed sparse row (CSR) layout: two parallel
`std::vector`s, one of `offsets` and one of payload `data`. The data
for record `id` lives at `data[offsets[id] .. offsets[id+1]]`.
`offsets` has size `N + 1` so the trailing slot equals `data.size()`
and the last record needs no special-casing.

Why CSR everywhere: contiguous, cache-friendly, O(1) lookup, no
per-record heap allocations. The graph is static post-load, so the
"painful to mutate" downside doesn't apply.

### Layer 1: TripleStore (forward adjacency)

```cpp
struct TripleStore {
    std::vector<uint32_t> offsets;  // size: num_entities + 1
    std::vector<Edge>     edges;    // size: num_triples
};
```

Triples `(head, relation, tail)` are stored implicitly: `head` is the
index into `offsets`, and `(relation, tail)` is the `Edge`. Outgoing
edges of entity `h` live at `edges[offsets[h] .. offsets[h+1]]`.

Costs ~4 bytes per entity plus ~8 bytes per edge.

Reverse adjacency (incoming edges) is not stored — most biasing
queries follow forward edges.

### Layer 2: TokenIndex (entity → token sequence)

```cpp
struct TokenIndex {
    std::vector<uint32_t> offsets;     // size: num_entities + 1
    std::vector<TokenId>  token_data;  // size: total tokens across all entities
};
```

Per-entity token sequences as produced by the bound model's
tokenizer; populated during `bind_to_model`. Token sequence for
entity `id` lives at `token_data[offsets[id] .. offsets[id+1]]`.

`TokenIndex` (and `AhoCorasick`) depend on the tokenizer;
`TripleStore` does not.

### Layer 3: AhoCorasick (token-space entity detection)

A multi-pattern automaton over the entity token sequences. Used in
the decoder loop to detect, in O(1) per generated token, when the
model has just emitted any entity from the KG. Working in token
space — the decoder's native representation — avoids detokenizing
the running output on every step.

```cpp
class AhoCorasick {
public:
    static AhoCorasick build(const TokenIndex& idx);

    StateId initial_state() const noexcept;
    StateId step(StateId state, TokenId token) const;
    Span<const EntityId> matches_at(StateId state) const;
};
```

Stateless: the automaton is `const` after `build`. The caller owns
the current `StateId`, which is just a 4-byte integer index. Forking
a beam = copy 4 bytes; concurrent reads from many threads are safe.

`step` and `matches_at` are kept separate because most states have
no matches. Fusing them would force allocate-and-return-empty on the
common path.

Storage shape is split between two representations — see next section.

## Aho-Corasick: build-time vs query-time

The automaton has two distinct internal representations during its life:

- **Build-time (mutable, insertion-friendly).** A `vector<ACNode>`
  where each node owns an `unordered_map<TokenId, StateId> children`,
  a `StateId fail`, and a `vector<EntityId> output`. Convenient for
  trie insertion and the failure-link BFS. Final node count is
  unknown until the trie is built.
- **Query-time (static, CSR).** After construction, the build-time
  `nodes_` vector is flattened into contiguous arrays and dropped.
  `step` and `matches_at` only ever see the flat arrays.

### Match storage

```cpp
struct MatchTable {
    std::vector<uint32_t> offsets;  // size: num_states + 1
    std::vector<EntityId> data;     // size: total matches across all states
};
```

CSR. Match list for state `s` lives at `data[offsets[s] .. offsets[s+1]]`.
`matches_at` is one subtraction and one pointer offset, returning a
zero-copy span. Most states have no matches, so the empty case costs
one comparison and a zero-length span — no per-state heap, no
allocation.

### Transition storage

```cpp
struct Transition {
    TokenId token;
    StateId child;
};

struct GotoTable {
    std::vector<uint32_t>   offsets;  // size: num_states + 1
    std::vector<Transition> data;     // sorted by token within each state
};
```

CSR over packed `(token, child)` pairs. Per state, the slice is
sorted by token; `step` does a small-K linear scan with an
early-break on the first token greater than the input. K is the
per-state fanout, small in practice.

A dense `n_states * vocab_size` table would be O(1) per step but the
product of realistic vocab sizes (tens of thousands) and state
counts (proportional to total entity-token volume) puts memory in
the gigabyte range. Uniform CSR keeps the code one shape.

`step` walks failure links on goto miss; failure links and the goto
CSR are stored in separate arrays. At one step per generated token,
the fail-walk cost is negligible relative to the model forward pass.

## Lifecycle

```cpp
Graph g = Graph::load("kg.tsv");    // Phase 1: triple store + name maps
g.bind_to_model(model);             // Phase 2: token index + automaton
// graph is now query-ready
```

`Graph::load` parses the TSV, interns entity and relation names into
dense `uint32_t` IDs, and builds the `TripleStore`. It does not
touch the tokenizer.

`Graph::bind_to_model` tokenizes every entity name with the given
model's tokenizer, builds the `TokenIndex`, then builds the
`AhoCorasick` automaton from it.

The split is deliberate. The triple store depends only on the TSV;
the token index depends on the tokenizer. Keeping them separate:

- Surfaces the tokenizer coupling in the public API — you can't
  query by token without binding.
- Lets callers without an inference workload (tools, validators)
  use the graph without paying for tokenization.

After `bind_to_model`, the graph is read-only. Concurrent reads are
safe; mutation is not.

Query methods that depend on the token index (`entity_tokens`, the
AC automaton) assert `bound_to_model_`. Loading-time methods (name
lookups, `forward_edges`) do not.
