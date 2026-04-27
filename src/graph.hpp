#ifndef LATTICE_GRAPH_HPP
#define LATTICE_GRAPH_HPP

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "lattice.hpp"
#include "span.hpp"

namespace lattice {

/*
 * A knowledge graph is a set of triples (subject, predicate, object).
 * Subjects and objects are entities (graph nodes); the predicate is the
 * directed edge connecting them. We assign dense uint32_t IDs to both
 * entities and predicates at load time so the rest of the engine can
 * work with integers instead of strings.
 */

using EntityId   = std::uint32_t;
using RelationId = std::uint32_t;
using StateId    = std::uint32_t;

/*
 * One outgoing edge of an entity. The head (subject) is implicit in the
 * CSR layout below: an Edge always belongs to the entity whose offset
 * range contains it. relation is the predicate; tail is the object.
 */
struct Edge {
    RelationId relation;
    EntityId   tail;
};

/*
 * Forward adjacency in CSR (compressed sparse row) form.
 *
 * Outgoing edges of entity h are edges[offsets[h] .. offsets[h + 1]].
 * offsets has size num_entities + 1; the trailing slot equals the total
 * edge count so the last entity's range needs no special-casing.
 *
 * Contiguous, cache-friendly, O(1) lookup. Costs ~4 bytes per entity
 * plus ~8 bytes per edge.
 */
struct TripleStore {
    std::vector<std::uint32_t> offsets;
    std::vector<Edge>          edges;
};

/*
 * Per-entity token sequences in CSR form, as produced by the bound
 * model's tokenizer. Token sequence for entity id lives at
 * token_data[offsets[id] .. offsets[id+1]]. offsets has size
 * num_entities + 1; the trailing slot equals the total token count.
 *
 * Populated during bind_to_model. Tokenizer identity is captured
 * implicitly: a different tokenizer would produce a different index.
 */
struct TokenIndex {
    std::vector<std::uint32_t> offsets;     // size: num_entities + 1
    std::vector<TokenId>       token_data;  // size: total tokens across all entities
};

/*
 * Multi-pattern automaton over entity token sequences. Used by the
 * decoder loop to detect, in O(1) per generated token, when the model
 * has emitted any entity from the KG.
 *
 * Stateless after build(): the automaton is read-only and the caller
 * owns the current StateId (4 bytes). Concurrent reads are safe;
 * forking a beam is a 4-byte copy.
 *
 * Built via the static factory build(); the csr_init constructor is
 * intended for internal use by the build pipeline only.
 */
class AhoCorasick {
public:
    /* Tag for the internal CSR-init constructor. */
    struct csr_init_t {};
    static constexpr csr_init_t csr_init{};

    /*
     * Internal: takes ownership of pre-built CSR arrays. Caller must
     * ensure CSR invariants: match_offsets has size n_states + 1,
     * monotonically nondecreasing, last slot equals match_data.size();
     * fail has size n_states.
     */
    AhoCorasick(csr_init_t,
                std::vector<StateId>       fail,
                std::vector<std::uint32_t> match_offsets,
                std::vector<EntityId>      match_data)
        : fail_(std::move(fail)),
          match_offsets_(std::move(match_offsets)),
          match_data_(std::move(match_data)) {}

    AhoCorasick() = default;

    /*
     * Build the automaton from per-entity token sequences. Three
     * phases internally: trie construction, failure-link BFS, and
     * flattening to query-time CSR. The build-time form is dropped
     * before return.
     */
    static AhoCorasick build(const TokenIndex& token_index);

    /*
     * Starting state for matching, before any input has been consumed.
     * The trie root by construction (state 0).
     */
    StateId initial_state() const noexcept { return 0U; }

    /*
     * Zero-copy view of the entities whose token sequence ends at
     * state. Empty when no entity ends here. Includes matches
     * inherited from suffix-prefix chains via failure links, so a
     * single state can report multiple entities (e.g. a longer entity
     * whose suffix is a shorter entity). UB if state is not a valid
     * StateId from this automaton.
     */
    Span<const EntityId> matches_at(StateId state) const;

private:
    /* Failure links, indexed by state. */
    std::vector<StateId> fail_;

    /* Matches in CSR form. State s's matches live at
     * match_data_[match_offsets_[s] .. match_offsets_[s+1]]. */
    std::vector<std::uint32_t> match_offsets_;
    std::vector<EntityId>      match_data_;
};

/*
 * Knowledge graph loaded from a TSV file of triples. Move-only; built
 * via the static factory load(). Tokenization and the Aho-Corasick
 * automaton will be populated later by bind_to_model().
 */
class Graph {
public:
    Graph(const Graph&) = delete;
    Graph& operator=(const Graph&) = delete;
    Graph(Graph&&) noexcept = default;
    Graph& operator=(Graph&&) noexcept = default;

    /*
     * Parse a TSV file of (head TAB relation TAB tail) triples and build
     * the graph in CSR form. Each unique entity and relation string is
     * interned into a fresh dense ID on first sight. Blank lines are
     * skipped.
     *
     *   path: filesystem path to the TSV file
     *
     * Throws std::runtime_error if the file cannot be opened or any
     * non-blank line is not three tab-separated fields.
     */
    static Graph load(const std::string& path);

    /*
     * Tokenize every entity name with the given model's tokenizer,
     * build the per-entity token index, then build the Aho-Corasick
     * automaton. After this call the graph is query-ready; concurrent
     * reads are safe, mutation is not.
     *
     * Must be called exactly once, after load(). The tokenizer's
     * vocab is captured implicitly via the resulting token sequences.
     */
    void bind_to_model(Model& model);

    /* --- Introspection --- */

    std::size_t num_entities()  const noexcept { return entity_names_.size(); }
    std::size_t num_relations() const noexcept { return relation_names_.size(); }
    std::size_t num_triples()   const noexcept { return triples_.edges.size(); }

    /* --- Name <-> ID lookup --- */

    // Throws std::out_of_range if the name was not seen during loading.
    EntityId   entity_id(const std::string& name)   const;
    RelationId relation_id(const std::string& name) const;

    // UB if id is out of range; callers bound-check with num_*.
    const std::string& entity_name(EntityId id)     const { return entity_names_[id]; }
    const std::string& relation_name(RelationId id) const { return relation_names_[id]; }

    /* --- Forward adjacency --- */

    /*
     * Zero-copy view over the outgoing edges of head. Aliases this
     * Graph's CSR storage and stays valid for the Graph's lifetime.
     * Empty if head has no outgoing edges. UB if head is not a valid
     * EntityId.
     */
    Span<const Edge> forward_edges(EntityId head) const;

    /* --- Token data (requires bind_to_model) --- */

    /*
     * Zero-copy view over the token ID sequence of head, as produced
     * by the bound model's tokenizer. Aliases the Graph's storage;
     * valid for the Graph's lifetime. Asserts bind_to_model has run.
     * UB if head is not a valid EntityId.
     */
    Span<const TokenId> entity_tokens(EntityId head) const;

private:
    Graph() = default;

    /*
     * String interning: returns the existing ID or assigns a fresh one,
     * keeping the names vector and id_map in lockstep. Encapsulates the
     * invariant that those two structures must always agree.
     */
    EntityId   intern_entity(const std::string& name);
    RelationId intern_relation(const std::string& name);

    TripleStore triples_;
    TokenIndex  token_index_;
    AhoCorasick automaton_;

    /* ID -> string (dense, indexed directly by ID) */
    std::vector<std::string> entity_names_;
    std::vector<std::string> relation_names_;

    /* string -> ID (used during loading and for programmatic lookups) */
    std::unordered_map<std::string, EntityId>   entity_id_map_;
    std::unordered_map<std::string, RelationId> relation_id_map_;

    /* Set true once model binding has run. APIs that depend on the
     * token index or automaton assert this; loading APIs do not. */
    bool bound_to_model_ = false;
};

}  // namespace lattice

#endif  // LATTICE_GRAPH_HPP
