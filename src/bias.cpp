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
    (void)ac_state;  // unused on the recency path

    /* Each window entity adds +bias_strength to the first token of
     * every one of its forward neighbours; contributions landing on
     * the same target accumulate. Per-target totals are clamped in
     * the second pass below. */
    std::unordered_map<TokenId, float> scratch;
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

