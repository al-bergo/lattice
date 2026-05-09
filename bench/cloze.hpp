#ifndef LATTICE_BENCH_CLOZE_HPP
#define LATTICE_BENCH_CLOZE_HPP

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "config.hpp"
#include "graph.hpp"
#include "model.hpp"
#include "score_sequence.hpp"

namespace lattice {

/*
 * Single cloze-style probe synthesized from a single head-relation-tail triple.
 */
struct ClozeProbe {
    std::string          prompt;     // the verbalization fed to the model, in the 
                                     // form: "The {relation} of {head} is".
    std::vector<TokenId> answer;     // the tail entity's entity_tokens, aka the
                                     // the gold token sequence the model should
                                     // produce.
    EntityId             head;
    RelationId           relation;
    EntityId             tail;
};

/*
 * Generate one probe per triple in g. Verbalization template is fixed --
 * "The {relation} of {head} is" -- with underscores in the relation name
 * replaced by spaces ("capital_of" → "capital of") for readability.
 *
 * The Tokenizer concept matches Graph::bind_to_model: any type with
 *   std::size_t tokenize(std::string_view, Span<TokenId>, bool add_bos) const;
 *
 * If tok is the same tokenizer the graph was bound with, the answer equals
 * g.entity_tokens(tail) by construction.
 */
template <typename Tokenizer>
std::vector<ClozeProbe> GenerateClozeProbes(const Graph& g, Tokenizer& tok) {
    std::vector<ClozeProbe> probes;
    probes.reserve(g.num_triples());

    for (EntityId h = 0; h < g.num_entities(); ++h) {
        const std::string& head_name = g.entity_name(h);
        for (const Edge& edge : g.forward_edges(h)) {
            std::string rel = g.relation_name(edge.relation);
            std::replace(rel.begin(), rel.end(), '_', ' ');
            std::string prompt = "The " + rel + " of " + head_name + " is";

            const std::string& tail_name = g.entity_name(edge.tail);
            std::vector<TokenId> answer(tail_name.size() + 8U);
            const std::size_t n = tok.tokenize(
                tail_name,
                {answer.data(), answer.size()},
                /*add_bos=*/false);
            answer.resize(n);

            probes.push_back(ClozeProbe{
                std::move(prompt),
                std::move(answer),
                h,
                edge.relation,
                edge.tail,
            });
        }
    }
    return probes;
}

/*
 * Score one cloze probe across its full answer. Tokenize
 * probe.prompt and forward to ScoreSequence with probe.answer
 * as the targets. See ScoreSequence for the teacher-forced
 * loop semantics.
 *
 * Throws std::invalid_argument if probe.answer is empty.
 */
template <typename ModelType>
SequenceMetrics ScoreProbe(ModelType& model, const Graph& graph,
                           const LatticeConfig& cfg, const ClozeProbe& probe,
                           std::size_t top_n) {
    if (probe.answer.empty())
        throw std::invalid_argument("ScoreProbe: probe.answer is empty");

    const auto upper_bound = probe.prompt.size() + 8U;  // one byte per token
                                                        // + BOS
    std::vector<TokenId> prompt_tokens(upper_bound);
    const std::size_t n = model.tokenize(
        probe.prompt, {prompt_tokens.data(), prompt_tokens.size()},
        /*add_bos=*/true);
    prompt_tokens.resize(n);

    return ScoreSequence(
        model, graph, cfg,
        {prompt_tokens.data(), prompt_tokens.size()},
        {probe.answer.data(),  probe.answer.size()},
        top_n);
}

}  // namespace lattice

#endif  // LATTICE_BENCH_CLOZE_HPP
