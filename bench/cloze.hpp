#ifndef LATTICE_BENCH_CLOZE_HPP
#define LATTICE_BENCH_CLOZE_HPP

#include <algorithm>
#include <cstddef>
#include <string>
#include <utility>
#include <vector>

#include "graph.hpp"
#include "model.hpp"
#include "span.hpp"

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
 * Checks whether probe.answer[0] is the argmax of logits.
 * Throws std::invalid_argument if probe.answer is empty or
 * probe.answer[0] is out of range for logits.
 */
bool IsFirstTokenTop1(Span<const float> logits, const ClozeProbe& probe);

/*
 * Checks whether probe.answer[0] is among the n highest-logit.
 * Ties are counted in the rank (a token tied with the target is
 * not strictly greater). Throws std::invalid_argument on the same
 * conditions as IsFirstTokenTop1, plus n == 0.
 */
bool IsFirstTokenTopN(Span<const float> logits,
                      const ClozeProbe& probe, std::size_t n);

}  // namespace lattice

#endif  // LATTICE_BENCH_CLOZE_HPP
