#ifndef LATTICE_BENCH_SCORE_UTIL_HPP
#define LATTICE_BENCH_SCORE_UTIL_HPP

#include <cstddef>

#include "model.hpp"
#include "span.hpp"

namespace lattice {

/*
 * True iff target is the strict argmax of logits. Ties pass (a token
 * tied with the target is not strictly greater).
 *
 * Throws std::invalid_argument if target is negative or out of range.
 */
bool IsTokenTop1(Span<const float> logits, TokenId target);

/*
 * True iff target is among the n highest-logit tokens. Ties pass
 * (a token tied with the target is not strictly greater, so it does
 * not push the target out of the top-N).
 *
 * Throws std::invalid_argument on a negative or out-of-range target,
 * or on n == 0.
 */
bool IsTokenTopN(Span<const float> logits, TokenId target, std::size_t n);

/*
 * log P(target | logits), computed via a numerically stable logsumexp.
 *
 * Throws std::invalid_argument if target is negative or out of range.
 */
double LogProbOf(Span<const float> logits, TokenId target);

}  // namespace lattice

#endif  // LATTICE_BENCH_SCORE_UTIL_HPP
