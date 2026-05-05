#ifndef LATTICE_BIAS_HPP
#define LATTICE_BIAS_HPP

#include "config.hpp"
#include "graph.hpp"

#include <vector>

namespace lattice {

/*
 * Fixed-size circular buffer of entities.
 * Size of buffer is set at construction.
 */
class RecencyWindow {
  public:
    explicit RecencyWindow(std::size_t sz);

    /* --- Modifiers --- */

    void push(EntityId new_entity) noexcept;
    void clear() noexcept;

    /* ---  Element access --- */

    /*
     * Zero-copy view over the entities currently in the buffer. Order is
     * unspecified (physical layout of the ring buffer); callers must treat
     * the result as a set, not a sequence.
     */
    Span<const EntityId> view() const noexcept;

    /* --- Capacity --- */

    std::size_t size() const noexcept;

  private:
    std::vector<EntityId> buf_;
    std::size_t head_ = 0;  // next write position
    std::size_t size_ = 0;  // entries in flight, <= buf_.size()
};

/*
 * Note: logit biasing is not applied to the whole entity's sequence.
 * Doing so might cause to overweight long entities (entities
 * composed by lots of tokens) at the expenses of others.
 */
struct BiasEntry {
    TokenId token;  // first token ID of a target entity
    float   delta;  // the bias to add
};

/*
 * Build a vector indexed by EntityId where entry[e] is the first
 * token of g.entity_tokens(e). Requires g.bind_to_model has run.
 */
std::vector<TokenId> BuildFirstTokenCache(const Graph& graph);

/*
 * Build a vector of BiasEntry used to bias the logits during
 * decoding, before the sampling step.
 *
 * Two sources accumulate bias per-target:
 *   - Recency: each entity in window contributes +bias_strength to
 *     the first token of every one of its forward neighbours.
 *   - Completion: when config.completion_bias is set and ac_state is
 *     mid-pattern (non-root, no completed match here),
 *     +bias_strength is added to every token that would advance the
 *     AC state one step further into the trie.
 *
 * The returned list is sparse: only tokens with a non-zero delta appear.
 * Per-target deltas are capped at config.bias_cap.
 */
std::vector<BiasEntry> ComputeBiases(const Graph& graph,
                                     Span<const TokenId> first_tokens_of,
                                     const RecencyWindow& window,
                                     StateId ac_state,
                                     const LatticeConfig& config);

}  // lattice

#endif  // LATTICE_BIAS_HPP

