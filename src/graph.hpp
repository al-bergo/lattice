#ifndef LATTICE_GRAPH_HPP
#define LATTICE_GRAPH_HPP

#include <cassert>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "model.hpp"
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
 * Forward adjacency in CSR (compressed sparse row) form. Outgoing
 * edges of entity h live at edges[offsets[h] .. offsets[h + 1]].
 *
 * Contiguous, cache-friendly, O(1) lookup. Costs ~4 bytes per entity
 * plus ~8 bytes per edge.
 */
struct TripleStore {
    std::vector<std::uint32_t> offsets;  // size: num_entities + 1
    std::vector<Edge>          edges;    // size: total edges across all entities
};

/*
 * Per-entity token sequences in CSR form, as produced by the bound
 * model's tokenizer. Token sequence for entity id lives at
 * token_data[offsets[id] .. offsets[id + 1]].
 *
 * Populated during bind_to_model. Tokenizer identity is captured
 * implicitly: a different tokenizer would produce a different index.
 */
struct TokenIndex {
    std::vector<std::uint32_t> offsets;     // size: num_entities + 1
    std::vector<TokenId>       token_data;  // size: total tokens across all entities
};

/*
 * Per-state matches in CSR form. Match list for state s lives at
 * data[offsets[s] .. offsets[s + 1]]. May contain entities inherited
 * via failure-link chains in addition to the entity that ends at
 * state s; see AhoCorasick::matches_at for the semantic story.
 */
struct MatchTable {
    std::vector<std::uint32_t> offsets;  // size: num_states + 1
    std::vector<EntityId>      data;     // size: total matches across all states
};

/*
 * One goto edge of the Aho-Corasick automaton: consuming `token`
 * from the source state advances to `child`. Failure links are
 * stored separately (see AhoCorasick::fail_); this struct represents
 * only the trie's outgoing edges.
 */
struct Transition {
    TokenId  token;
    StateId  child;
};

/*
 * Per-state goto edges in CSR form. Outgoing edges of state s live
 * at data[offsets[s] .. offsets[s + 1]], sorted by token within
 * each state.
 */
struct GotoTable {
    std::vector<std::uint32_t> offsets;  // size: num_states + 1
    std::vector<Transition>    data;     // size: num_states - 1 (each non-root state has exactly one parent goto edge)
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
     * Internal: takes ownership of pre-built CSR data. Caller must
     * ensure CSR invariants on matches and goto_edges (offsets size
     * n_states + 1, monotonically nondecreasing, last slot equals
     * data.size()); fail has size n_states.
     */
    AhoCorasick(csr_init_t,
                std::vector<StateId> fail,
                MatchTable           matches,
                GotoTable            goto_edges)
        : fail_(std::move(fail)),
          matches_(std::move(matches)),
          goto_edges_(std::move(goto_edges)) {}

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
     * Advance the automaton from state on input token. Returns the
     * next state: either a goto child if state (or any state along
     * its failure-link chain) has an outgoing edge on token, or
     * root (0) otherwise. UB if state is not a valid StateId from
     * this automaton.
     */
    StateId step(StateId state, TokenId token) const;

    /*
     * Zero-copy view of the entities whose token sequence ends at
     * state. Empty when no entity ends here. Includes matches
     * inherited from suffix-prefix chains via failure links, so a
     * single state can report multiple entities (e.g. a longer entity
     * whose suffix is a shorter entity). UB if state is not a valid
     * StateId from this automaton.
     */
    Span<const EntityId> matches_at(StateId state) const noexcept;

    /*
     * Zero-copy view of the goto edges originating from state. Empty
     * when state has no outgoing transitions (a leaf in the trie).
     * Edges are sorted by token within the slice. UB if state is not
     * a valid StateId from this automaton.
     */
    Span<const Transition> outgoing_at(StateId state) const noexcept;

private:
    /* Failure links, indexed by state. */
    std::vector<StateId> fail_;

    /* Matches in CSR form. */
    MatchTable matches_;

    /* Goto edges in CSR form, sorted by token within each state. */
    GotoTable goto_edges_;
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
     * Tokenize every entity name with the given tokenizer, build the
     * per-entity token index, then build the Aho-Corasick automaton.
     * After this call the graph is query-ready; concurrent reads are
     * safe, mutation is not.
     *
     * Must be called exactly once, after load(). The tokenizer's
     * vocab is captured implicitly via the resulting token sequences.
     *
     * Tokenizer concept: any type providing
     *   std::size_t tokenize(std::string_view, Span<TokenId>, bool) const;
     * matching lattice::Model::tokenize. Templating lets tests inject
     * a fake without a real model file.
     */
    template <typename Tokenizer>
    void bind_to_model(Tokenizer& tokenizer);

    /* --- Introspection --- */

    std::size_t num_entities()  const noexcept { return entity_names_.size(); }
    std::size_t num_relations() const noexcept { return relation_names_.size(); }
    std::size_t num_triples()   const noexcept { return triples_.edges.size(); }

    /* True after bind_to_model has run. */
    bool is_bound() const noexcept { return bound_to_model_; }

    /* --- Name <-> ID lookup --- */

    // Throws std::out_of_range if the name was not seen during loading.
    EntityId   entity_id(const std::string& name)   const;
    RelationId relation_id(const std::string& name) const;

    // UB if id is out of range; callers bound-check with num_*.
    const std::string& entity_name(EntityId id)     const { return entity_names_[id]; }
    const std::string& relation_name(RelationId id) const { return relation_names_[id]; }

    /* --- Forward adjacency --- */

    /*
     * Zero-copy view over the outgoing edges of head, sorted by relation.
     * Aliases this Graph's CSR storage and stays valid for the Graph's
     * lifetime. Empty if head has no outgoing edges. UB if head is not a
     * valid EntityId.
     */
    Span<const Edge> forward_edges(EntityId head) const;

    /*
     * Zero-copy view over the outgoing edges of head with relation == rel.
     * Aliases this Graph's CSR storage and stays valid for the Graph's
     * lifetime. Binary-searches the head's slice; O(log k) where k =
     * fanout. Empty if head has no outgoing edges, or if none of head's
     * edges carry rel. UB if head is not a valid EntityId.
     */
    Span<const Edge> forward_edges(EntityId head, RelationId rel) const;

    /* --- Token data (requires bind_to_model) --- */

    /*
     * Zero-copy view over the token ID sequence of head, as produced
     * by the bound model's tokenizer. Aliases the Graph's storage;
     * valid for the Graph's lifetime. Asserts bind_to_model has run.
     * UB if head is not a valid EntityId.
     */
    Span<const TokenId> entity_tokens(EntityId head) const;

    /* --- Entity detection (requires bind_to_model) --- */

    /*
     * Read-only access to the Aho-Corasick automaton over entity
     * token sequences. The caller drives entity detection by holding
     * a StateId per decoder beam and using AhoCorasick::step and
     * AhoCorasick::matches_at. Asserts bind_to_model has run.
     */
    const AhoCorasick& automaton() const;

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

template <typename Tokenizer>
void Graph::bind_to_model(Tokenizer& tokenizer) {
    assert(!bound_to_model_);  // contract: called exactly once

    const auto num_entities = entity_names_.size();
    token_index_.offsets.assign(num_entities + 1, 0);

    for (std::size_t id = 0; id < num_entities; ++id) {
        /* Tokenize directly into token_data, then shrink back to the
         * actual length. Avoids a scratch buffer. */
        const std::size_t buf_size  = entity_names_[id].size() + 8U;
        const std::size_t prev_size = token_index_.token_data.size();
        token_index_.token_data.resize(prev_size + buf_size);

        const std::size_t n_tokens = tokenizer.tokenize(
            entity_names_[id],
            {token_index_.token_data.data() + prev_size, buf_size},
            /*add_bos=*/false);

        /* Graph::load rejects empty entity names; this assert defends
         * against tokenizer bugs that yield zero tokens for non-empty
         * input. */
        assert(n_tokens > 0);

        token_index_.token_data.resize(prev_size + n_tokens);
        token_index_.offsets[id + 1] = token_index_.token_data.size();
    }

    automaton_ = AhoCorasick::build(token_index_);

    bound_to_model_ = true;
}

}  // namespace lattice

#endif  // LATTICE_GRAPH_HPP
