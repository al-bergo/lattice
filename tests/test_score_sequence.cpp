#include <gtest/gtest.h>

#include <cstdio>
#include <fstream>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "fakes.hpp"
#include "graph.hpp"
#include "score_sequence.hpp"
#include "score_util.hpp"
#include "span.hpp"

namespace lattice {
namespace {

/*
 * Minimal bound graph for ScoreSequence tests. Entity first tokens
 * are 1 (Paris), 3 (France), 6 (Eiffel_Tower); choose target tokens
 * outside this set to keep the AC at root when bias activation is
 * not the focus of a test.
 */
class ScoreSequenceFixture : public ::testing::Test {
protected:
    void SetUp() override {
        path_ = std::string(::testing::TempDir()) + "/lattice_score_sequence_test.tsv";
        {
            std::ofstream out(path_);
            out << "Paris\tcapital_of\tFrance\n"
                << "Eiffel_Tower\tlocated_in\tParis\n";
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

/*
 * compute_topk=false must skip the per-position top-1 / top-N scans
 * even when the gold token is the argmax. log_prob_sum and
 * biased_steps still update; positions still increments.
 */
TEST_F(ScoreSequenceFixture, ComputeTopkFalseSkipsTopK) {
    MockModel mm;
    mm.n_vocab = 5;
    mm.eos     = -1;
    /* Two scoreable positions; in both, the gold token is the strict
     * argmax. With compute_topk=true these would be hits. */
    mm.scripted_logits = {
        {0.0f, 1.0f, 0.0f, 0.0f, 0.0f},  // argmax = 1
        {0.0f, 0.0f, 1.0f, 0.0f, 0.0f},  // argmax = 2
    };

    LatticeConfig cfg;
    cfg.bias_strength   = 0.0f;
    cfg.completion_bias = false;

    /* Prompt = [0]; targets = [1, 2]. None of these collide with
     * any entity first tokens so the AC stays at root. */
    const std::vector<TokenId> prompt  = {0};
    const std::vector<TokenId> targets = {1, 2};

    const SequenceMetrics m = ScoreSequence(
        mm, *graph_, cfg,
        {prompt.data(),  prompt.size()},
        {targets.data(), targets.size()},
        /*top_n=*/2,
        /*compute_topk=*/false);

    EXPECT_EQ(m.positions,    2U);
    EXPECT_EQ(m.top1_correct, 0U);
    EXPECT_EQ(m.topN_correct, 0U);
    EXPECT_EQ(m.biased_steps, 0U);

    /* log_prob_sum still tracks the raw per-position log-probs. */
    const double lp0 = LogProbOf({mm.scripted_logits[0].data(), 5}, 1);
    const double lp1 = LogProbOf({mm.scripted_logits[1].data(), 5}, 2);
    EXPECT_NEAR(m.log_prob_sum, lp0 + lp1, 1e-5);
}

TEST_F(ScoreSequenceFixture, ThrowsOnEmptyPrompt) {
    MockModel mm;
    mm.n_vocab = 3;
    mm.eos     = -1;

    LatticeConfig cfg;
    cfg.bias_strength = 0.0f;

    const std::vector<TokenId> targets = {1};
    EXPECT_THROW(
        ScoreSequence(mm, *graph_, cfg,
                      Span<const TokenId>{},
                      {targets.data(), targets.size()},
                      /*top_n=*/1),
        std::invalid_argument);
}

TEST_F(ScoreSequenceFixture, ThrowsOnEmptyTargets) {
    MockModel mm;
    mm.n_vocab = 3;
    mm.eos     = -1;

    LatticeConfig cfg;
    cfg.bias_strength = 0.0f;

    const std::vector<TokenId> prompt = {0};
    EXPECT_THROW(
        ScoreSequence(mm, *graph_, cfg,
                      {prompt.data(), prompt.size()},
                      Span<const TokenId>{},
                      /*top_n=*/1),
        std::invalid_argument);
}

}  // namespace
}  // namespace lattice
