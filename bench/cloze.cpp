#include "cloze.hpp"

#include <cstddef>
#include <stdexcept>

namespace lattice {

bool IsFirstTokenTop1(Span<const float> logits, const ClozeProbe& probe) {
    if (probe.answer.empty())
        throw std::invalid_argument("IsFirstTokenTop1: probe.answer is empty");
    const TokenId target = probe.answer[0];
    if (target < 0)
        throw std::invalid_argument("IsFirstTokenTop1: probe.answer[0] is negative");
    if (static_cast<std::size_t>(target) >= logits.size())
        throw std::invalid_argument("IsFirstTokenTop1: probe.answer[0] out of logits range");
    const float tgt_v = logits[target];

    /* target wins iff no other token's logit is strictly greater.
     * Two tokens with identical max logits both pass. */
    for (std::size_t i = 0; i < logits.size(); ++i) {
        if (logits[i] > tgt_v) return false;
    }
    return true;
}

bool IsFirstTokenTopN(Span<const float> logits,
                      const ClozeProbe& probe, std::size_t n) {
    if (n == 0)
        throw std::invalid_argument("IsFirstTokenTopN: n must be >= 1");
    if (probe.answer.empty())
        throw std::invalid_argument("IsFirstTokenTopN: probe.answer is empty");
    const TokenId target = probe.answer[0];
    if (target < 0)
        throw std::invalid_argument("IsFirstTokenTopN: probe.answer[0] is negative");
    if (static_cast<std::size_t>(target) >= logits.size())
        throw std::invalid_argument("IsFirstTokenTopN: probe.answer[0] out of logits range");
    const float tgt_v = logits[target];

    /* target is in top n iff fewer than n tokens are strictly greater. */
    std::size_t rank = 0;
    for (std::size_t i = 0; i < logits.size(); ++i) {
        if (logits[i] > tgt_v) {
            ++rank;
            if (rank >= n) return false;
        }
    }
    return true;
}

}  // namespace lattice
