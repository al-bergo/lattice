#include <gtest/gtest.h>

#include <cmath>
#include <cstdio>
#include <fstream>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "fakes.hpp"
#include "graph.hpp"
#include "perplexity.hpp"

namespace lattice {
namespace {

/*
 * Same three-triple graph used by ClozeFixture, kept independent so
 * the perplexity tests don't share state with the cloze tests.
 * Entity first tokens are 1 (Paris), 3 (France), 6 (Eiffel_Tower).
 * Choose corpus tokens that avoid these to keep the AC at root.
 */
class PerplexityFixture : public ::testing::Test {
protected:
    void SetUp() override {
        path_ = std::string(::testing::TempDir()) + "/lattice_perplexity_test.tsv";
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
 * Closed-form check: corpus tokenizes to [0, 1, 2]; vocab size 5.
 * Same logit vector at both scoreable positions:
 *   logits = [0, ln 2, ln 3, 0, 0] -> exp -> [1, 2, 3, 1, 1] -> sum = 8.
 *   log P(1) = ln 2 - ln 8
 *   log P(2) = ln 3 - ln 8
 *   ppl = exp(-(ln 2 + ln 3 - 2 ln 8) / 2) = 8 / sqrt(6).
 */
TEST_F(PerplexityFixture, ClosedFormOnScriptedLogits) {
    MockModel mm;
    mm.n_vocab       = 5;
    mm.eos           = -1;
    mm.prompt_tokens = {0, 1, 2};
    const float ln2 = std::log(2.0f);
    const float ln3 = std::log(3.0f);
    mm.scripted_logits = {
        {0.0f, ln2, ln3, 0.0f, 0.0f},
        {0.0f, ln2, ln3, 0.0f, 0.0f},
    };

    LatticeConfig cfg;
    cfg.bias_strength    = 0.0f;
    cfg.completion_bias  = false;

    const double ppl = ComputePerplexity(mm, *graph_, cfg, "irrelevant");
    EXPECT_NEAR(ppl, 8.0 / std::sqrt(6.0), 1e-4);
    EXPECT_EQ(mm.reset_calls, 1U);
}

/*
 * On a corpus with no entity first tokens, BiasContext stays inert:
 * AC remains at root, recency window stays empty. Bias-on must equal
 * bias-off perplexity. Tokens 5, 8, 9 are not entity first tokens
 * (those are 1, 3, 6), so the AC never advances.
 */
TEST_F(PerplexityFixture, BiasOnEqualsBiasOffOnEntityFreeCorpus) {
    MockModel mm;
    mm.n_vocab       = 10;
    mm.eos           = -1;
    mm.prompt_tokens = {0, 5, 8, 9};
    /* Three scoreable positions: predicts tokens[1], [2], [3] from
     * tokens[0..0], [0..1], [0..2] respectively. */
    const std::vector<float> shared = {
        0.0f, 0.5f, 0.2f, 1.0f, 0.0f, 0.5f, 0.4f, 0.5f, 0.3f, 0.1f
    };
    mm.scripted_logits = {shared, shared, shared};

    LatticeConfig cfg_off;
    cfg_off.bias_strength   = 0.0f;
    cfg_off.completion_bias = false;

    LatticeConfig cfg_on;
    cfg_on.bias_strength   = 2.0f;
    cfg_on.completion_bias = true;

    const double ppl_off = ComputePerplexity(mm, *graph_, cfg_off, "x");
    const double ppl_on  = ComputePerplexity(mm, *graph_, cfg_on,  "x");
    EXPECT_DOUBLE_EQ(ppl_off, ppl_on);
}

/*
 * Corpus longer than n_ctx must be sliced. With 5 corpus tokens and
 * n_ctx=3, ComputePerplexity should issue two windows: tokens [0..2]
 * (prefill 0, score 1 and 2) and tokens [3..4] (prefill 3, score 4).
 * Three target positions total. Uniform logits over a 5-token vocab
 * give log P = -log 5 at every position, so ppl == 5 regardless of
 * which target was scored. reset_kv_cache must fire once per window.
 */
TEST_F(PerplexityFixture, ChunksLongerThanContext) {
    MockModel mm;
    mm.n_vocab       = 5;
    mm.n_ctx         = 3;
    mm.eos           = -1;
    mm.prompt_tokens = {0, 1, 2, 3, 4};
    const std::vector<float> uniform = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    /* Two slots cover both within-window reads; chunk 2 starts over
     * at slot 0 thanks to reset_kv_cache. */
    mm.scripted_logits = {uniform, uniform};

    LatticeConfig cfg;
    cfg.bias_strength   = 0.0f;
    cfg.completion_bias = false;

    const double ppl = ComputePerplexity(mm, *graph_, cfg, "irrelevant");
    EXPECT_NEAR(ppl, 5.0, 1e-6);
    EXPECT_EQ(mm.reset_calls, 2U);
}

TEST_F(PerplexityFixture, ThrowsOnSingleTokenCorpus) {
    MockModel mm;
    mm.n_vocab       = 3;
    mm.eos           = -1;
    mm.prompt_tokens = {0};
    mm.scripted_logits = {};

    LatticeConfig cfg;
    cfg.bias_strength   = 0.0f;
    cfg.completion_bias = false;

    EXPECT_THROW(
        ComputePerplexity(mm, *graph_, cfg, "x"),
        std::invalid_argument);
}

}  // namespace
}  // namespace lattice
