#include "graph.hpp"

#include <algorithm>
#include <cassert>
#include <fstream>
#include <queue>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

namespace lattice {

namespace {

/*
 * Triple expressed in ID form, used only as scratch during TSV parsing.
 * Not exposed in the header because it is purely a loading artifact.
 */
struct RawTriple {
    EntityId   head;
    RelationId relation;
    EntityId   tail;
};

/*
 * Trie node, build-time only. Children are a hashmap because the
 * final node count and per-node fanout aren't known up front. fail
 * defaults to root (0) and is filled in by BuildFailureLinks.
 *
 * Dropped after FlattenToCSR; never seen by query code.
 */
struct ACNode {
    std::unordered_map<TokenId, StateId> children;
    StateId               fail = 0;
    std::vector<EntityId> output;
};

/*
 * Insert each entity's token sequence into a trie. Output sets at
 * terminal nodes hold the entity ID that ends there. Failure links
 * are still default-zero on return.
 */
std::vector<ACNode> BuildTrie(const TokenIndex& token_index) {
    const auto num_entities = token_index.offsets.size() - 1;

    std::vector<ACNode> nodes;
    nodes.emplace_back();  // root

    for (std::size_t id = 0; id < num_entities; ++id) {
        StateId curr = 0;
        const auto pattern = Span<const TokenId>{
            token_index.token_data.data() + token_index.offsets[id],
            token_index.offsets[id + 1] - token_index.offsets[id]};
        for (TokenId tok : pattern) {
            auto& children = nodes[curr].children;
            auto it = children.find(tok);
            if (it == children.end()) {
                const auto new_state = static_cast<StateId>(nodes.size());
                nodes.emplace_back();
                nodes[curr].children[tok] = new_state;
                curr = new_state;
            } else {
                curr = it->second;
            }
        }
        nodes[curr].output.push_back(static_cast<EntityId>(id));
    }

    return nodes;
}

/*
 * Aho-Corasick failure-link BFS. The failure link of node u points to
 * the node representing the longest proper suffix of u's string that
 * is also a prefix of some pattern. BFS order guarantees each link
 * target is already processed, so output inheritance via plain copy
 * is sound.
 */
void BuildFailureLinks(std::vector<ACNode>& nodes) {
    std::queue<StateId> q;

    /* Root's direct children fail back to root. */
    for (auto& [_, child] : nodes[0].children) {
        nodes[child].fail = 0U;
        q.push(child);
    }

    while (!q.empty()) {
        const StateId curr = q.front(); q.pop();

        for (auto& [tok, child] : nodes[curr].children) {
            StateId fl = nodes[curr].fail;
            while (fl != 0U &&
                   nodes[fl].children.find(tok) == nodes[fl].children.end())
                fl = nodes[fl].fail;

            const auto it = nodes[fl].children.find(tok);
            nodes[child].fail = (it != nodes[fl].children.end()) ? it->second : 0U;

            /* Inherit matches from the failure-link target. */
            const StateId nfl = nodes[child].fail;
            for (EntityId o : nodes[nfl].output)
                nodes[child].output.push_back(o);

            q.push(child);
        }
    }
}

/*
 * Drop the build-time representation and produce the query-time CSR
 * arrays in a single linear pass: the fail vector, the match CSR,
 * and the goto-edge CSR (sorted by token within each state).
 */
AhoCorasick FlattenToCSR(std::vector<ACNode> nodes) {
    const auto num_states = nodes.size();

    std::size_t total_matches = 0;
    for (const auto& n : nodes) total_matches += n.output.size();

    std::size_t total_children = 0;
    for (const auto& n : nodes) total_children += n.children.size();

    std::vector<StateId>       fail;
    MatchTable                 matches;
    GotoTable                  goto_edges;

    fail.reserve(num_states);
    matches.offsets.assign(num_states + 1, 0);
    matches.data.reserve(total_matches);
    goto_edges.offsets.assign(num_states + 1, 0);
    goto_edges.data.reserve(total_children);

    for (std::size_t id = 0; id < num_states; ++id) {
        fail.push_back(nodes[id].fail);

        matches.data.insert(matches.data.end(),
                            nodes[id].output.begin(),
                            nodes[id].output.end());
        matches.offsets[id + 1] = static_cast<std::uint32_t>(matches.data.size());

        const auto old_size = goto_edges.data.size();
        for (const auto [tok, child] : nodes[id].children)
            goto_edges.data.push_back({tok, child});
        std::sort(goto_edges.data.begin() + old_size,
                  goto_edges.data.end(),
                  [](const auto lhs, const auto rhs){ return lhs.token < rhs.token; });
        goto_edges.offsets[id + 1] =
            static_cast<std::uint32_t>(goto_edges.data.size());
    }

    return AhoCorasick(AhoCorasick::csr_init,
                       std::move(fail),
                       std::move(matches),
                       std::move(goto_edges));
}

}  // namespace

AhoCorasick AhoCorasick::build(const TokenIndex& token_index) {
    auto nodes = BuildTrie(token_index);
    BuildFailureLinks(nodes);
    return FlattenToCSR(std::move(nodes));
}

StateId AhoCorasick::step(StateId state, TokenId token) const {
    while (true) {
        const auto transitions = Span<const Transition>{
            goto_edges_.data.data() + goto_edges_.offsets[state],
            goto_edges_.offsets[state + 1] - goto_edges_.offsets[state]};

        /* linear-scan goto edges of 'state' for 'token' */
        for (const auto& tr : transitions) {
            if (tr.token == token) return tr.child;
            if (tr.token > token) break;
        }

        /* go to next failure node */
        if (state == 0) return 0;  // root

        state = fail_[state];
    }
}

Span<const EntityId> AhoCorasick::matches_at(StateId state) const noexcept {
    const std::uint32_t start = matches_.offsets[state];
    const std::uint32_t end   = matches_.offsets[state + 1];
    return {matches_.data.data() + start, end - start};
}

Span<const Transition> AhoCorasick::outgoing_at(StateId state) const noexcept {
    const std::uint32_t start = goto_edges_.offsets[state];
    const std::uint32_t end   = goto_edges_.offsets[state + 1];
    return {goto_edges_.data.data() + start, end - start};
}

Graph Graph::load(const std::string& path) {
    Graph g;

    std::ifstream file(path);
    if (!file.is_open())
        throw std::runtime_error("Failed to open KG file: " + path);

    /* Stage 1: parse, intern names into IDs, collect raw triples.
     * We can't build CSR yet because IDs are assigned on first sight;
     * we don't know the final ID space until the whole file is read. */
    std::vector<RawTriple> raw_triples;

    for (std::string line; std::getline(file, line); ) {
        if (line.empty()) continue;

        std::string head_s, relation_s, tail_s;
        std::istringstream iss(line);
        if (!std::getline(iss, head_s, '\t') ||
            !std::getline(iss, relation_s, '\t') ||
            !std::getline(iss, tail_s))
            throw std::runtime_error("Malformed TSV line: " + line);

        // Downstream code (bind_to_model -> tokenizer) requires non-empty
        // entity names to produce non-empty token sequences. We reject
        // empty relations too for symmetry; an empty predicate is
        // semantically meaningless.
        if (head_s.empty() || relation_s.empty() || tail_s.empty())
            throw std::runtime_error("Empty field in TSV line: " + line);

        const EntityId   head_id = g.intern_entity(head_s);
        const RelationId rel_id  = g.intern_relation(relation_s);
        const EntityId   tail_id = g.intern_entity(tail_s);

        raw_triples.push_back({head_id, rel_id, tail_id});
    }

    /* Stage 2: build CSR. Sort by head so all edges of the same head are
     * contiguous, then prefix-sum per-head counts into starting offsets. */
    std::sort(raw_triples.begin(), raw_triples.end(),
              [](const RawTriple& a, const RawTriple& b) { return a.head < b.head; });

    const std::size_t num_entities = g.entity_names_.size();
    g.triples_.offsets.assign(num_entities + 1, 0);

    // First pass: offsets[h + 1] gets the count of edges with head == h.
    for (const RawTriple& t : raw_triples)
        g.triples_.offsets[t.head + 1]++;

    // Prefix sum: each slot becomes the start of its head's edge range.
    // The trailing slot ends up equal to the total edge count.
    for (std::size_t i = 1; i <= num_entities; ++i)
        g.triples_.offsets[i] += g.triples_.offsets[i - 1];

    g.triples_.edges.reserve(raw_triples.size());
    for (const RawTriple& t : raw_triples)
        g.triples_.edges.push_back({t.relation, t.tail});

    // At this step, edges of the same head are contiguous in g.triples_.edges;
    // here we sort each head's slice of edges by relation
    for (std::size_t id = 0U; id < num_entities; ++id)
        std::sort(g.triples_.edges.begin() + g.triples_.offsets[id],
                  g.triples_.edges.begin() + g.triples_.offsets[id + 1],
                  [](const Edge& lhs, const Edge& rhs){
                    return lhs.relation < rhs.relation;
                  });

    return g;
}

EntityId Graph::entity_id(const std::string& name) const {
    auto it = entity_id_map_.find(name);
    if (it == entity_id_map_.end())
        throw std::out_of_range("Unknown entity: " + name);
    return it->second;
}

RelationId Graph::relation_id(const std::string& name) const {
    auto it = relation_id_map_.find(name);
    if (it == relation_id_map_.end())
        throw std::out_of_range("Unknown relation: " + name);
    return it->second;
}

Span<const Edge> Graph::forward_edges(EntityId head) const {
    const std::uint32_t start = triples_.offsets[head];
    const std::uint32_t end   = triples_.offsets[head + 1];
    return {triples_.edges.data() + start, end - start};
}

Span<const Edge> Graph::forward_edges(EntityId head, RelationId rel) const {
    struct Comp {
        bool operator()(const Edge& e, std::uint32_t rel) const {
            return e.relation < rel;
        }
        bool operator()(std::uint32_t rel, const Edge& e) const {
            return rel < e.relation;
        }
    };

    const std::uint32_t start = triples_.offsets[head];
    const std::uint32_t end   = triples_.offsets[head + 1];
    const auto [first, last] = std::equal_range(triples_.edges.data() + start,
                                                triples_.edges.data() + end,
                                                rel,
                                                Comp{});
    return {first, static_cast<std::size_t>(std::distance(first, last))};
}

Span<const TokenId> Graph::entity_tokens(EntityId head) const {
    assert(bound_to_model_);
    const std::uint32_t start = token_index_.offsets[head];
    const std::uint32_t end   = token_index_.offsets[head + 1];
    return {token_index_.token_data.data() + start, end - start};
}

const AhoCorasick& Graph::automaton() const {
    assert(bound_to_model_);
    return automaton_;
}

EntityId Graph::intern_entity(const std::string& name) {
    if (auto it = entity_id_map_.find(name); it != entity_id_map_.end())
        return it->second;
    const auto new_id = static_cast<EntityId>(entity_names_.size());
    entity_names_.push_back(name);
    entity_id_map_.emplace(name, new_id);
    return new_id;
}

RelationId Graph::intern_relation(const std::string& name) {
    if (auto it = relation_id_map_.find(name); it != relation_id_map_.end())
        return it->second;
    const auto new_id = static_cast<RelationId>(relation_names_.size());
    relation_names_.push_back(name);
    relation_id_map_.emplace(name, new_id);
    return new_id;
}

}  // namespace lattice
