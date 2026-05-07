#include "bias.hpp"

#include <algorithm>
#include <stdexcept>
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

BiasContext::BiasContext(const Graph& graph, const LatticeConfig& cfg)
    : graph_(graph),
      cfg_(cfg),
      first_token_of_(),
      ac_state_(),
      wdw_(cfg.recency_window_k) {
    if (!graph.is_bound())
        throw std::logic_error("BiasContext requires a graph bound to a model");
    first_token_of_ = BuildFirstTokenCache(graph);
    ac_state_       = graph.automaton().initial_state();
}

std::size_t BiasContext::apply_to(Span<float> logits) const {
    const auto biases = ComputeBiases(
        graph_,
        {first_token_of_.data(), first_token_of_.size()},
        wdw_,
        ac_state_,
        cfg_);
    for (const auto& [tok, delta] : biases) logits[tok] += delta;
    return biases.size();
}

void BiasContext::consume(TokenId tok) {
    const auto& ac = graph_.automaton();
    ac_state_ = ac.step(ac_state_, tok);
    for (EntityId e : ac.matches_at(ac_state_)) wdw_.push(e);
}

}  // lattice

