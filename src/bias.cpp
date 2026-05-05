#include "bias.hpp"

#include <algorithm>
#include <unordered_map>

namespace lattice {

RecencyWindow::RecencyWindow(std::size_t sz) {
    buf_.resize(sz);
}

void RecencyWindow::push(EntityId new_entity) noexcept {
    buf_[head_] = new_entity;
    head_ = ++head_ % buf_.size();
    if (size_ < buf_.size()) ++size_;
}

void RecencyWindow::clear() noexcept {
    head_ = 0U;
    size_ = 0U;
}

Span<const EntityId> RecencyWindow::view() const noexcept {
    return {buf_.data(), size_};
}

std::size_t RecencyWindow::size() const noexcept {
    return size_;
}

std::vector<TokenId> BuildFirstTokenCache(const Graph& g) {
    const auto n = g.num_entities();
    std::vector<TokenId> cache(n);
    for (std::size_t id = 0U; id < n; ++id)
        cache[id] = g.entity_tokens(static_cast<EntityId>(id))[0];
    return cache;
}

std::vector<BiasEntry> ComputeBiases(const Graph& g,
                                     Span<const TokenId> first_tokens_of,
                                     const RecencyWindow& wdw,
                                     StateId ac_state,
                                     const LatticeConfig& cfg) {
    std::unordered_map<TokenId, float> scratch;
    const auto& ac = g.automaton();

    const bool completion_path =
        cfg.completion_bias &&            /* path enabled */
        ac_state != 0 &&                  /* non-root, mid-pattern */
        ac.matches_at(ac_state).empty();  /* no completed match yet */

    /* completion */
    if (completion_path)
        for (const Transition& t : ac.outgoing_at(ac_state))
            scratch[t.token] += cfg.bias_strength;

    /* recency */
    for (const EntityId e : wdw.view())
        for (const Edge& edge : g.forward_edges(e))
            scratch[first_tokens_of[edge.tail]] += cfg.bias_strength;

    std::vector<BiasEntry> out;
    out.reserve(scratch.size());
    for (const auto& [tok, delta] : scratch)
        out.push_back({tok, std::min(delta, cfg.bias_cap)});
    return out;
}

}  // lattice

