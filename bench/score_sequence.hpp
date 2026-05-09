#ifndef LATTICE_BENCH_SCORE_SEQUENCE_HPP
#define LATTICE_BENCH_SCORE_SEQUENCE_HPP

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <vector>

#include "bias.hpp"
#include "config.hpp"
#include "graph.hpp"
#include "model.hpp"
#include "score_util.hpp"
#include "span.hpp"

namespace lattice {

/*
 * Per-sequence metrics, accumulated across every target-token position
 * by ScoreSequence.
 */
struct SequenceMetrics {
    std::size_t positions    = 0;     // target-token positions actually
                                      // scored.
    std::size_t top1_correct = 0;     // positions where the gold token
                                      // was argmax under bias-adjusted
                                      // logits.
    std::size_t topN_correct = 0;     // positions where the gold token
                                      // was among the top-N under
                                      // bias-adjusted logits.
    double      log_prob_sum = 0.0;   // sum_j log P(targets[j] |
                                      // prompt + targets[<j]).
    std::size_t biased_steps = 0;     // positions where BiasContext
                                      // contributed at least one
                                      // entry (matches Decoder's stat).
};

/*
 * Score a target token sequence after a prompt prefill, teacher-forced.
 *
 * "Teacher-forced" means at every target position the gold token is
 * both what we score against AND what we feed back to extend the KV
 * cache, so the model never gets to drift on its own predictions.
 * Every position gets its own score; the returned SequenceMetrics is
 * the aggregate over all of them.
 *
 * The per-position loop mirrors Decoder::generate's apply/consume
 * cadence (apply bias, score, consume gold token, advance). The
 * prompt acts as the prefill and is NOT consumed by BiasContext.
 *
 * If compute_topk is false, top1_correct and topN_correct stay at 0
 * (the per-position top-k scans are skipped) and top_n is ignored.
 *
 * Throws std::invalid_argument if prompt or targets is empty.
 */
template <typename ModelType>
SequenceMetrics ScoreSequence(ModelType& model, const Graph& graph,
                              const LatticeConfig& cfg,
                              Span<const TokenId> prompt,
                              Span<const TokenId> targets,
                              std::size_t top_n,
                              bool compute_topk = true) {
    if (prompt.empty())
        throw std::invalid_argument("ScoreSequence: prompt is empty");
    if (targets.empty())
        throw std::invalid_argument("ScoreSequence: targets is empty");

    model.reset_kv_cache();
    BiasContext bias(graph, cfg);

    model.forward_pass(prompt);

    std::vector<float> logits_buf(static_cast<std::size_t>(model.vocab_size()));
    Span<const float>  logits_view{logits_buf.data(), logits_buf.size()};
    Span<float>        logits_mut {logits_buf.data(), logits_buf.size()};

    SequenceMetrics metrics;
    for (std::size_t j = 0; j < targets.size(); ++j) {
        Span<const float> raw = model.get_logits();
        std::copy(raw.begin(), raw.end(), logits_buf.begin());

        if (bias.apply_to(logits_mut) > 0)
            ++metrics.biased_steps;

        const TokenId target = targets[j];  // the gold token
        if (compute_topk) {
            if (IsTokenTop1(logits_view, target))         ++metrics.top1_correct;
            if (IsTokenTopN(logits_view, target, top_n))  ++metrics.topN_correct;
        }
        metrics.log_prob_sum += LogProbOf(logits_view, target);
        ++metrics.positions;

        bias.consume(target);

        if (j + 1U < targets.size())
            model.forward_pass({&target, 1U});
    }

    return metrics;
}

}  // namespace lattice

#endif  // LATTICE_BENCH_SCORE_SEQUENCE_HPP
