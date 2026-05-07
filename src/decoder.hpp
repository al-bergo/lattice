#ifndef LATTICE_DECODER_HPP
#define LATTICE_DECODER_HPP

#include <algorithm>
#include <random>
#include <stdexcept>
#include <string_view>
#include <vector>

#include "arena.hpp"
#include "bias.hpp"
#include "config.hpp"
#include "graph.hpp"
#include "model.hpp"
#include "span.hpp"

namespace lattice {

namespace detail {

/*
 * Sampler primitives. Defined in decoder.cpp; declared here so the
 * inline Decoder template body can call them.
 */
void    Softmax(float* logits, int n_vocab) noexcept;
void    ApplyTemperature(float* logits, int n_vocab, float temperature) noexcept;
TokenId SampleGreedy(const float* logits, int n_vocab) noexcept;
TokenId SampleTopP(float* probs, int n_vocab, float top_p,
                   std::mt19937_64& rng, Arena& arena);

}  // namespace detail

/*
 * Test-only access. Defined inside test translation units;
 * friended by Decoder so tests can probe private state.
 */
struct DecoderTestAccess;

/* Stats from one Decoder::generate call */
struct GenerateStats {
    std::size_t biased_steps = 0;  // number of decode iterations where bias
                                   // shifted at least one token
};

/* Aggregate result type of Decoder::generate. Stats are always populated. */
struct GenerateResult {
    std::vector<TokenId> tokens;
    GenerateStats        stats;
};

/*
 * Pairs a Model with a Graph and runs graph-conditioned decoding.
 * It holds non-owning references to both.
 * The Model's KV cache is the per-stream state; the Graph is shared
 * and read-only. With cfg_.bias_strength == 0 the bias step degenerates
 * to a no-op; the loop reduces exactly to vanilla, un-biased sampling.
 * There is no separate unbiased path.
 *
 * Templated on ModelType so tests can substitute a MockModel.
 */
template <typename ModelType>
class Decoder {
public:
    Decoder(ModelType& model, Graph& graph, const LatticeConfig& cfg);

    /*
     * Autoregressive inference loop: tokenize prompt, prefill, then sample
     * up to the configured max output tokens. Stops at EOS or the budget.
     * Returns the generated tokens (neither prompt nor EOS included) and
     * the stats accumulated during this call.
     */
    GenerateResult generate(std::string_view prompt, Arena& arena);

private:
    ModelType&           model_;
    Graph&               graph_;
    LatticeConfig        cfg_;
    std::vector<TokenId> first_token_of_;

    friend struct DecoderTestAccess;
};

/* --- Inline template definitions --- */

template <typename ModelType>
Decoder<ModelType>::Decoder(ModelType& model,
                            Graph& graph,
                            const LatticeConfig& cfg)
    : model_(model),
      graph_(graph),
      cfg_(cfg) {
    if (!graph.is_bound())
        throw std::logic_error("Decoder requires a graph bound to a model");
    first_token_of_ = BuildFirstTokenCache(graph);
}

template <typename ModelType>
GenerateResult Decoder<ModelType>::generate(std::string_view prompt, Arena& arena) {
    const AhoCorasick& ac = graph_.automaton();
    StateId ac_state = ac.initial_state();
    RecencyWindow wdw(cfg_.recency_window_k);
    GenerateResult result;
    result.tokens.reserve(cfg_.gen_cfg.max_output_tokens);
    const int     n_vocab   = model_.vocab_size();
    const TokenId eos_token = model_.eos_token();
    std::mt19937_64 rng(cfg_.gen_cfg.sampler.seed == 0
                        ? std::random_device{}()
                        : cfg_.gen_cfg.sampler.seed);

    /* Prefill */
    Span<TokenId> prompt_tokens = arena.alloc_span<TokenId>(cfg_.gen_cfg.max_prompt_tokens);
    const std::size_t n_prompt  = model_.tokenize(prompt, prompt_tokens, /*add_bos=*/true);
    model_.forward_pass({prompt_tokens.data(), n_prompt});

    /* decode loop */
    for (int32_t i = 0; i < cfg_.gen_cfg.max_output_tokens; ++i) {
        Span<const float> raw_logits = model_.get_logits();
        Span<float>       logits     = arena.alloc_span<float>(n_vocab);
        std::copy(raw_logits.begin(), raw_logits.end(), logits.begin());

        /* graph-conditioned logit biasing */
        const auto biases = ComputeBiases(
                graph_,
                {first_token_of_.data(), first_token_of_.size()},
                wdw,
                ac_state,
                cfg_);
        for (const auto& [tok, delta] : biases) logits[tok] += delta;
        if (!biases.empty()) ++result.stats.biased_steps;

        TokenId next;
        if (cfg_.gen_cfg.sampler.temperature == 0.0f) {
            next = detail::SampleGreedy(logits.data(), n_vocab);
        } else {
            detail::ApplyTemperature(logits.data(), n_vocab, cfg_.gen_cfg.sampler.temperature);
            detail::Softmax(logits.data(), n_vocab);
            next = detail::SampleTopP(logits.data(), n_vocab,
                                      cfg_.gen_cfg.sampler.top_p, rng, arena);
        }

        if (next == eos_token) break;

        ac_state = ac.step(ac_state, next);
        for (EntityId e : ac.matches_at(ac_state)) wdw.push(e);

        result.tokens.push_back(next);
        model_.forward_pass({&next, 1});
    }

    return result;
}

}  // namespace lattice

#endif  // LATTICE_DECODER_HPP
