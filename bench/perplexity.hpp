#ifndef LATTICE_BENCH_PERPLEXITY_HPP
#define LATTICE_BENCH_PERPLEXITY_HPP

#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string_view>
#include <vector>

#include "config.hpp"
#include "graph.hpp"
#include "model.hpp"
#include "score_sequence.hpp"

namespace lattice {

/*
 * Token-by-token perplexity over corpus_text under given bias
 * configuration. Tokenizes the corpus, treats the first token as the
 * prefill and the rest as targets, and reports exp(-mean log P)
 * across the targets. See ScoreSequence for the teacher-forced
 * loop semantics.
 *
 * Throws std::invalid_argument if the corpus tokenizes to fewer
 * than two tokens.
 */
template <typename ModelType>
double ComputePerplexity(ModelType& model, const Graph& graph,
                         const LatticeConfig& cfg,
                         std::string_view corpus_text) {
    const auto upper_bound = corpus_text.size() + 8U;  // one byte per token + BOS
    std::vector<TokenId> tokens(upper_bound);
    const std::size_t n = model.tokenize(
        corpus_text, {tokens.data(), tokens.size()}, /*add_bos=*/true);
    tokens.resize(n);

    if (tokens.size() < 2U)
        throw std::invalid_argument(
            "ComputePerplexity: corpus must tokenize to at least 2 tokens");

    const SequenceMetrics m = ScoreSequence(
        model, graph, cfg,
        {tokens.data(),      1U},                  // first token as prefill
        {tokens.data() + 1U, tokens.size() - 1U},  // rest as targets
        /*top_n=*/0U,
        /*compute_topk=*/false);

    return std::exp(-m.log_prob_sum / static_cast<double>(m.positions));
}

}  // namespace lattice

#endif  // LATTICE_BENCH_PERPLEXITY_HPP
