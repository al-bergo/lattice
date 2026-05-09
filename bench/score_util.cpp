#include "score_util.hpp"

#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>

namespace lattice {

namespace {

void CheckTarget(Span<const float> logits, TokenId target, const char* who) {
    if (target < 0)
        throw std::invalid_argument(std::string(who) + ": target is negative");
    if (static_cast<std::size_t>(target) >= logits.size())
        throw std::invalid_argument(std::string(who) + ": target out of logits range");
}

}  // namespace

bool IsTokenTop1(Span<const float> logits, TokenId target) {
    CheckTarget(logits, target, "IsTokenTop1");
    const float tgt_v = logits[static_cast<std::size_t>(target)];

    for (std::size_t i = 0; i < logits.size(); ++i)
        if (logits[i] > tgt_v) return false;

    return true;
}

bool IsTokenTopN(Span<const float> logits, TokenId target, std::size_t n) {
    if (n == 0)
        throw std::invalid_argument("IsTokenTopN: n must be >= 1");
    CheckTarget(logits, target, "IsTokenTopN");
    const float tgt_v = logits[static_cast<std::size_t>(target)];

    std::size_t rank = 0;
    for (std::size_t i = 0; i < logits.size(); ++i)
        if (logits[i] > tgt_v) {
            ++rank;
            if (rank >= n) return false;
        }

    return true;
}

double LogProbOf(Span<const float> logits, TokenId target) {
    CheckTarget(logits, target, "LogProbOf");
    const float tgt_v = logits[static_cast<std::size_t>(target)];

    float max_v = logits[0];
    for (std::size_t i = 1; i < logits.size(); ++i)
        if (logits[i] > max_v) max_v = logits[i];

    double sum_exp = 0.0;
    for (std::size_t i = 0; i < logits.size(); ++i)
        sum_exp += std::exp(static_cast<double>(logits[i] - max_v));

    return static_cast<double>(tgt_v - max_v) - std::log(sum_exp);
}

}  // namespace lattice
