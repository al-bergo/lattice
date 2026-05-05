#include <gtest/gtest.h>

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <optional>
#include <string>
#include <vector>

#include "bias.hpp"
#include "fakes.hpp"
#include "graph.hpp"

namespace lattice {
namespace  {

TEST(RecencyWindowTest, EmptyOnConstruction) {
    const auto wdw = RecencyWindow(42U);

    EXPECT_EQ(0U, wdw.size());
    EXPECT_TRUE(wdw.view().empty());
}

TEST(RecencyWindowTest, PushBelowCapacity) {
    auto wdw = RecencyWindow(42U);

    wdw.push(1U);
    wdw.push(2U);
    wdw.push(3U);
    const auto wdw_view = wdw.view();
    ASSERT_EQ(3U, wdw.size());
    ASSERT_EQ(3U, wdw_view.size());

    std::size_t cnt = 1U;
    for (const auto elem : wdw_view) EXPECT_EQ(cnt++, elem);
}

TEST(RecencyWindowTest, PushAtCapacity) {
    auto wdw = RecencyWindow(3U);

    wdw.push(1U);
    wdw.push(2U);
    wdw.push(3U);

    EXPECT_EQ(3U, wdw.size());
}

TEST(RecencyWindowTest, PushOverwritesOldest) {
    auto wdw = RecencyWindow(3U);

    wdw.push(1U);
    wdw.push(2U);
    wdw.push(3U);
    wdw.push(4U);
    ASSERT_EQ(3U, wdw.size());

    const auto wdw_view = wdw.view();
    EXPECT_EQ(4U, *(wdw_view.begin() + 0));
    EXPECT_EQ(2U, *(wdw_view.begin() + 1));
    EXPECT_EQ(3U, *(wdw_view.begin() + 2));
}

TEST(RecencyWindowTest, ClearThenPush) {
    auto wdw = RecencyWindow(3U);

    wdw.push(1U);
    wdw.push(2U);
    ASSERT_TRUE(wdw.size() != 0U);
    wdw.clear();
    ASSERT_TRUE(wdw.view().empty());

    /* Buffer must remain usable: capacity is preserved across clear. */
    wdw.push(7U);
    ASSERT_EQ(1U, wdw.size());
    EXPECT_EQ(7U, *wdw.view().begin());
}

TEST(RecencyWindowTest, DuplicatesAllowed) {
    auto wdw = RecencyWindow(3U);

    wdw.push(1U);
    wdw.push(1U);

    for (const auto elem : wdw.view()) EXPECT_EQ(1U, elem);
}

/* --- ComputeBiases / BuildFirstTokenCache --- */

/*
 * Loads the canonical Paris/France/Europe/Eiffel_Tower TSV, binds it
 * with a FakeTokenizer, then computes the first-token cache. Each test gets
 * a fresh graph + cache.
 */
class ComputeBiasesTest : public ::testing::Test {
protected:
    void SetUp() override {
        path_ = std::string(::testing::TempDir()) + "/lattice_bias_test.tsv";
        {
            std::ofstream out(path_);
            out << "Paris\tcapital_of\tFrance\n"
                << "France\tcontinent\tEurope\n"
                << "Eiffel_Tower\tlocated_in\tParis\n"
                << "Eiffel_Tower\tlocated_in\tFrance\n";
        }

        fake_.table["Paris"]        = {1, 2};
        fake_.table["France"]       = {3, 4};
        fake_.table["Europe"]       = {5};
        fake_.table["Eiffel_Tower"] = {6, 7, 8, 9};

        graph_ = Graph::load(path_);
        graph_->bind_to_model(fake_);
        first_token_of_ = BuildFirstTokenCache(*graph_);
    }

    void TearDown() override {
        std::remove(path_.c_str());
    }

    Span<const TokenId> first_tokens() const {
        return {first_token_of_.data(), first_token_of_.size()};
    }

    std::string          path_;
    FakeTokenizer        fake_;
    std::optional<Graph> graph_;
    std::vector<TokenId> first_token_of_;
};

/*
 * ComputeBiases output order is unspecified (the scratch container is
 * an unordered_map). Lookups by token avoid baking iteration order
 * into the test.
 */
float DeltaForToken(const std::vector<BiasEntry>& biases, TokenId t) {
    const auto it = std::find_if(biases.begin(), biases.end(),
                                 [t](const BiasEntry& b){ return b.token == t; });
    return it == biases.end() ? 0.0f : it->delta;
}

TEST_F(ComputeBiasesTest, BuildFirstTokenCacheReturnsFirstToken) {
    ASSERT_EQ(first_token_of_.size(), graph_->num_entities());
    for (EntityId e = 0; e < graph_->num_entities(); ++e) {
        const auto tokens = graph_->entity_tokens(e);
        ASSERT_FALSE(tokens.empty()) << "entity " << e << " has no tokens";
        EXPECT_EQ(first_token_of_[e], tokens[0]) << "entity " << e;
    }
}

TEST_F(ComputeBiasesTest, EmptyOnEmptyRecency) {
    const LatticeConfig cfg;
    const RecencyWindow wdw(cfg.recency_window_k);

    const auto biases = ComputeBiases(*graph_, first_tokens(), wdw,
                                      /*ac_state=*/0, cfg);
    EXPECT_TRUE(biases.empty());
}

TEST_F(ComputeBiasesTest, RecencyOneHopBoostsTargets) {
    const LatticeConfig cfg;
    RecencyWindow wdw(cfg.recency_window_k);

    /* Paris --- capital_of ---> France: pushing Paris should bias France's
     * first token by exactly cfg.bias_strength. */
    wdw.push(graph_->entity_id("Paris"));

    const auto biases = ComputeBiases(*graph_, first_tokens(), wdw,
                                      /*ac_state=*/0, cfg);

    ASSERT_EQ(biases.size(), 1U);
    const TokenId france_first = first_token_of_[graph_->entity_id("France")];
    EXPECT_EQ(biases[0].token, france_first);
    EXPECT_FLOAT_EQ(biases[0].delta, cfg.bias_strength);
}

TEST_F(ComputeBiasesTest, AccumulatesAcrossEntities) {
    const LatticeConfig cfg;
    RecencyWindow wdw(cfg.recency_window_k);

    /* Two distinct entities both contribute to France's first token:
     *   Paris        --- capital_of ---> France
     *   Eiffel_Tower --- located_in ---> France
     * France's first token therefore receives bias_strength twice
     * (one per source); Paris's first token receives it once because
     *   Eiffel_Tower --- located_in ---> Paris
     * Default cap is above 2 * 1.5. */
    wdw.push(graph_->entity_id("Paris"));
    wdw.push(graph_->entity_id("Eiffel_Tower"));

    const auto biases = ComputeBiases(*graph_, first_tokens(), wdw,
                                      /*ac_state=*/0, cfg);

    const TokenId paris_first  = first_token_of_[graph_->entity_id("Paris")];
    const TokenId france_first = first_token_of_[graph_->entity_id("France")];

    ASSERT_EQ(biases.size(), 2U);
    EXPECT_FLOAT_EQ(DeltaForToken(biases, france_first), 2.0f * cfg.bias_strength);
    EXPECT_FLOAT_EQ(DeltaForToken(biases, paris_first),  cfg.bias_strength);
}

TEST_F(ComputeBiasesTest, RespectsCap) {
    LatticeConfig cfg;
    cfg.bias_strength = 1.5f;
    cfg.bias_cap      = 2.0f;  // below 2 * bias_strength to force capping
    RecencyWindow wdw(cfg.recency_window_k);

    /* Two entities both contribute to Paris's first token:
     *   Eiffel_Tower --- located_in ---> paris_first
     * The contributions is above cfg.bias_cap (1.5 * 2) */
    const EntityId eiffel = graph_->entity_id("Eiffel_Tower");
    wdw.push(eiffel);
    wdw.push(eiffel);

    const auto biases = ComputeBiases(*graph_, first_tokens(), wdw,
                                      /*ac_state=*/0, cfg);

    const TokenId paris_first = first_token_of_[graph_->entity_id("Paris")];
    EXPECT_FLOAT_EQ(DeltaForToken(biases, paris_first), cfg.bias_cap);
}

}  // namespace
}  // lattice

