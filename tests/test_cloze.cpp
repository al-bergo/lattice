#include <gtest/gtest.h>

#include <cstdio>
#include <fstream>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "cloze.hpp"
#include "fakes.hpp"
#include "graph.hpp"
#include "score_util.hpp"
#include "span.hpp"

namespace lattice {
namespace {

/*
 * Three-triple graph with two relations with underscore-bearing names.
 */
class ClozeFixture : public ::testing::Test {
protected:
    void SetUp() override {
        path_ = std::string(::testing::TempDir()) + "/lattice_cloze_test.tsv";
        {
            std::ofstream out(path_);
            out << "Paris\tcapital_of\tFrance\n"
                << "Eiffel_Tower\tlocated_in\tParis\n"
                << "Eiffel_Tower\tlocated_in\tFrance\n";
        }

        fake_.table["Paris"]        = {1, 2};
        fake_.table["France"]       = {3, 4};
        fake_.table["Eiffel_Tower"] = {6, 7, 8, 9};

        graph_ = Graph::load(path_);
        graph_->bind_to_model(fake_);
    }

    void TearDown() override {
        std::remove(path_.c_str());
    }

    std::string          path_;
    FakeTokenizer        fake_;
    std::optional<Graph> graph_;
};

TEST_F(ClozeFixture, GeneratesOneProbePerTriple) {
    const auto probes = GenerateClozeProbes(*graph_, fake_);
    EXPECT_EQ(probes.size(), graph_->num_triples());
    EXPECT_EQ(probes.size(), 3U);
}

TEST_F(ClozeFixture, ProbePromptShape) {
    const auto probes = GenerateClozeProbes(*graph_, fake_);

    /* Find the (Paris, capital_of, France) probe */
    const ClozeProbe* paris_probe = nullptr;
    for (const auto& p : probes) {
        if (graph_->entity_name(p.head) == "Paris"
            && graph_->relation_name(p.relation) == "capital_of") {
            paris_probe = &p;
            break;
        }
    }
    ASSERT_NE(paris_probe, nullptr);

    /* Expected shape: "The capital of of Paris is" */
    const std::string& prompt = paris_probe->prompt;
    EXPECT_NE(prompt.find("capital of"), std::string::npos)
        << "prompt missing de-underscored relation: " << prompt;
    EXPECT_NE(prompt.find("Paris"), std::string::npos)
        << "prompt missing head name: " << prompt;
    EXPECT_LT(prompt.find("capital of"), prompt.find("Paris"))
        << "relation should appear before head: " << prompt;
    EXPECT_EQ(prompt.find('_'), std::string::npos)
        << "prompt should contain no underscores: " << prompt;

    /* Find a probe with head == Eiffel_Tower */
    const ClozeProbe* eiffel_probe = nullptr;
    for (const auto& p : probes) {
        if (graph_->entity_name(p.head) == "Eiffel_Tower") {
            eiffel_probe = &p;
            break;
        }
    }
    ASSERT_NE(eiffel_probe, nullptr);

    /* Only relation strings are normalized. Entity strings still
     * contain underscores */
    EXPECT_NE(eiffel_probe->prompt.find("Eiffel_Tower"), std::string::npos)
        << "head names are not normalised: " << eiffel_probe->prompt;
}

TEST_F(ClozeFixture, AnswerTokensMatchEntityTokens) {
    const auto probes = GenerateClozeProbes(*graph_, fake_);

    for (const auto& probe : probes) {
        const auto tail_tokens = graph_->entity_tokens(probe.tail);

        ASSERT_EQ(probe.answer.size(), tail_tokens.size())
            << "tail entity " << graph_->entity_name(probe.tail);
        for (std::size_t i = 0; i < probe.answer.size(); ++i) {
            EXPECT_EQ(probe.answer[i], tail_tokens[i])
                << "tail entity " << graph_->entity_name(probe.tail)
                << ", token index " << i;
        }
    }
}

/*
 * ScoreProbe with bias_strength=0: top1/topN/log_prob_sum should
 * reflect the raw scripted logits with no perturbation.
 *
 * Probe answer = [5, 8, 9]. None are entity first tokens (1, 3, 6),
 * so AC stays at root throughout and biased_steps must be 0.
 *
 * Logits laid out so that:
 *   pos 0 (target=5): 5 is argmax              -> top1 hit, top2 hit
 *   pos 1 (target=8): only token 4 strictly >  -> not top1, top2 hit
 *   pos 2 (target=9): tokens 1 and 4 strictly >-> not top1, not top2
 */
TEST_F(ClozeFixture, ScoreProbeCountsTop1AndTopN) {
    ClozeProbe probe;
    probe.prompt = "irrelevant";
    probe.answer = {5, 8, 9};

    MockModel mm;
    mm.n_vocab       = 10;
    mm.eos           = -1;
    mm.prompt_tokens = {0};
    mm.scripted_logits = {
        {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f},
        {0.0f, 0.2f, 0.3f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.5f, 0.0f},
        {0.0f, 0.5f, 0.2f, 0.0f, 1.0f, 0.3f, 0.0f, 0.1f, 0.0f, 0.4f},
    };

    LatticeConfig cfg;
    cfg.bias_strength   = 0.0f;
    cfg.completion_bias = false;

    const SequenceMetrics m = ScoreProbe(mm, *graph_, cfg, probe, /*top_n=*/2);

    EXPECT_EQ(m.positions,    3U);
    EXPECT_EQ(m.top1_correct, 1U);
    EXPECT_EQ(m.topN_correct, 2U);
    EXPECT_EQ(m.biased_steps, 0U);
    EXPECT_EQ(mm.reset_calls, 1U);

    // log_prob_sum is the sum of LogProbOf at each scored position.
    const double lp0 = LogProbOf({mm.scripted_logits[0].data(), 10}, 5);
    const double lp1 = LogProbOf({mm.scripted_logits[1].data(), 10}, 8);
    const double lp2 = LogProbOf({mm.scripted_logits[2].data(), 10}, 9);
    EXPECT_NEAR(m.log_prob_sum, lp0 + lp1 + lp2, 1e-5);
}

/*
 * ScoreProbe biased_steps = count of positions where bias contributed
 * at least one entry. Probe answer = Paris's tokens [1, 2]. With
 * completion_bias on:
 *   j=0: AC at root, recency empty -> apply_to returns 0.
 *   j=1: AC mid-pattern after consuming 1, completion_bias on
 *        -> apply_to returns >= 1 (the next AC step gets biased).
 */
TEST_F(ClozeFixture, ScoreProbeBiasedStepsActivatesMidPattern) {
    ClozeProbe probe;
    probe.prompt = "irrelevant";
    probe.answer = {1, 2};  // Paris

    MockModel mm;
    mm.n_vocab       = 10;
    mm.eos           = -1;
    mm.prompt_tokens = {0};
    mm.scripted_logits = {
        std::vector<float>(10, 0.0f),
        std::vector<float>(10, 0.0f),
    };

    LatticeConfig cfg;
    cfg.bias_strength   = 1.0f;
    cfg.completion_bias = true;

    const SequenceMetrics m = ScoreProbe(mm, *graph_, cfg, probe, /*top_n=*/1);
    EXPECT_EQ(m.positions,    2U);
    EXPECT_EQ(m.biased_steps, 1U);
}

TEST_F(ClozeFixture, ScoreProbeThrowsOnEmptyAnswer) {
    ClozeProbe probe;
    probe.prompt = "irrelevant";
    /* probe.answer left empty */

    MockModel mm;
    mm.n_vocab       = 5;
    mm.eos           = -1;
    mm.prompt_tokens = {0};

    LatticeConfig cfg;
    EXPECT_THROW(
        ScoreProbe(mm, *graph_, cfg, probe, 1),
        std::invalid_argument);
}

}  // namespace
}  // namespace lattice
