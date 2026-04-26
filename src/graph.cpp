#include "graph.hpp"

#include <algorithm>
#include <fstream>
#include <sstream>
#include <stdexcept>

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

}  // namespace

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
