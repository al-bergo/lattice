#ifndef LATTICE_BENCH_PERPLEXITY_HPP
#define LATTICE_BENCH_PERPLEXITY_HPP

#include <algorithm>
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
 * configuration. Tokenizes the corpus and scores it teacher-forced,
 * one token's log-probability at a time, summed across the whole
 * corpus and exponentiated as exp(-mean log P).
 *
 * Long corpora are sliced into windows of model.context_size() so the
 * KV cache never overflows. Each window starts with one token used as
 * a fresh prefill and scores the rest; the per-window log-prob sums
 * and target counts aggregate across windows. ScoreSequence calls
 * reset_kv_cache at the start of each window, so chunks are
 * independent. The boundary token between two windows is consumed as
 * the next window's prefill rather than scored, which costs at most
 * one position per chunk.
 *
 * Throws std::invalid_argument if the corpus tokenizes to fewer than
 * two tokens, or if context_size() reports a value less than 2.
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

    const std::size_t window = static_cast<std::size_t>(model.context_size());
    if (window < 2U)
        throw std::invalid_argument(
                "ComputePerplexity: model context size is too small");

    double      sum_log_prob = 0.0;
    std::size_t total_positions = 0;
    std::size_t cursor = 0;

    while (cursor + 1U < tokens.size()) {
        const std::size_t remaining   = tokens.size() - cursor;
        const std::size_t chunk_size  = std::min(remaining, window);
        if (chunk_size < 2U) break;  // a lone trailing token has no targets

        const SequenceMetrics m = ScoreSequence(
            model, graph, cfg,
            {tokens.data() + cursor     ,                1U},     // prefill
            {tokens.data() + cursor + 1U,   chunk_size - 1U},     // targets
            /*top_n=*/0U,
            /*compute_topk=*/false);

        sum_log_prob    += m.log_prob_sum;
        total_positions += m.positions;
        cursor          += chunk_size;
    }

    if (total_positions == 0U)
        throw std::runtime_error("ComputePerplexity: no positions scored");

    return std::exp(-sum_log_prob / static_cast<double>(total_positions));
}

}  // namespace lattice

#endif  // LATTICE_BENCH_PERPLEXITY_HPP
