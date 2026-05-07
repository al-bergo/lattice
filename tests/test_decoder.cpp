#include <gtest/gtest.h>

#include <cstdio>
#include <fstream>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "arena.hpp"
#include "decoder.hpp"
#include "fakes.hpp"
#include "graph.hpp"

namespace lattice {

/*
 * Friend hook on Decoder. Lets tests read first_token_of_ without
 * exposing it on the production API.
 */
struct DecoderTestAccess {
    template <typename M>
    static Span<const TokenId> first_token_of(const Decoder<M>& d) {
        return {d.first_token_of_.data(), d.first_token_of_.size()};
    }
};

namespace {

/* Builds a flat logit vector with a single peak. */
std::vector<float> ArgmaxAt(int n_vocab, TokenId argmax, float value = 1.0f) {
    std::vector<float> v(n_vocab, 0.0f);
    v[argmax] = value;
    return v;
}

/*
 * Builds a tiny graph (Paris -capital_of-> France) bound to a
 * FakeTokenizer plus a MockModel ready for per-test logit scripting.
 * Each test sets cfg_ knobs and scripted_logits as needed and
 * constructs Decoder<MockModel> on top.
 */
class DecoderFixture : public ::testing::Test {
protected:
    void SetUp() override {
        path_ = std::string(::testing::TempDir()) + "/lattice_decoder_test.tsv";
        {
            std::ofstream out(path_);
            out << "Paris\tcapital_of\tFrance\n";
        }

        fake_.table["Paris"]  = {1, 2};
        fake_.table["France"] = {3, 4};

        graph_ = Graph::load(path_);
        graph_->bind_to_model(fake_);

        mock_.n_vocab = 16;
        mock_.eos     = 9;

        cfg_.gen_cfg.sampler.temperature = 0.0f;  // greedy: deterministic
        cfg_.gen_cfg.max_prompt_tokens   = 16;
    }

    void TearDown() override {
        std::remove(path_.c_str());
    }

    std::string          path_;
    FakeTokenizer        fake_;
    std::optional<Graph> graph_;
    MockModel            mock_;
    LatticeConfig        cfg_;
};

TEST_F(DecoderFixture, ConstructorBuildsFirstTokenCache) {
    Decoder<MockModel> dec(mock_, *graph_, cfg_);

    const auto cache = DecoderTestAccess::first_token_of(dec);
    ASSERT_EQ(cache.size(), graph_->num_entities());
    for (EntityId e = 0; e < graph_->num_entities(); ++e) {
        const auto tokens = graph_->entity_tokens(e);
        ASSERT_FALSE(tokens.empty()) << "entity " << e << " has no tokens";
        EXPECT_EQ(cache[e], tokens[0]) << "entity " << e;
    }
}

TEST(DecoderConstructorTest, ThrowsOnUnboundGraph) {
    const auto path = std::string(::testing::TempDir()) + "/lattice_decoder_unbound.tsv";
    {
        std::ofstream out(path);
        out << "Paris\tcapital_of\tFrance\n";
    }

    Graph unbound = Graph::load(path);
    ASSERT_FALSE(unbound.is_bound());

    MockModel     mock{};
    LatticeConfig cfg{};
    EXPECT_THROW(Decoder<MockModel>(mock, unbound, cfg), std::logic_error);

    std::remove(path.c_str());
}

TEST_F(DecoderFixture, GenerateProducesScriptedTokens) {
    cfg_.gen_cfg.max_output_tokens = 3;

    mock_.prompt_tokens   = {0};
    mock_.scripted_logits = {
        ArgmaxAt(mock_.n_vocab, 5),
        ArgmaxAt(mock_.n_vocab, 6),
        ArgmaxAt(mock_.n_vocab, 7),
    };

    Decoder<MockModel> dec(mock_, *graph_, cfg_);
    Arena arena(64 * 1024);
    const auto out = dec.generate("ignored", arena);

    ASSERT_EQ(out.tokens.size(), 3U);
    EXPECT_EQ(out.tokens[0], 5);
    EXPECT_EQ(out.tokens[1], 6);
    EXPECT_EQ(out.tokens[2], 7);
}

TEST_F(DecoderFixture, GenerateStopsAtEos) {
    cfg_.gen_cfg.max_output_tokens = 10;

    mock_.prompt_tokens   = {0};
    mock_.scripted_logits = {
        ArgmaxAt(mock_.n_vocab, 5),
        ArgmaxAt(mock_.n_vocab, 6),
        ArgmaxAt(mock_.n_vocab, mock_.eos),
        ArgmaxAt(mock_.n_vocab, 7),  // never reached
    };

    Decoder<MockModel> dec(mock_, *graph_, cfg_);
    Arena arena(64 * 1024);
    const auto out = dec.generate("ignored", arena);

    /* EOS terminates the loop and is not part of the output. */
    ASSERT_EQ(out.tokens.size(), 2U);
    EXPECT_EQ(out.tokens[0], 5);
    EXPECT_EQ(out.tokens[1], 6);
}

TEST_F(DecoderFixture, GenerateRespectsMaxOutputTokens) {
    cfg_.gen_cfg.max_output_tokens = 3;

    mock_.prompt_tokens   = {0};
    /* Four steps available; budget caps at three. */
    mock_.scripted_logits = {
        ArgmaxAt(mock_.n_vocab, 1),
        ArgmaxAt(mock_.n_vocab, 2),
        ArgmaxAt(mock_.n_vocab, 3),
        ArgmaxAt(mock_.n_vocab, 4),
    };

    Decoder<MockModel> dec(mock_, *graph_, cfg_);
    Arena arena(64 * 1024);
    const auto out = dec.generate("ignored", arena);

    EXPECT_EQ(out.tokens.size(), 3U);
}

/*
 * bias_strength == 0 makes the bias step a no-op.
 * The scripted sequence generates Paris's tokens (which would push
 * Paris into the recency window) and then offers a step where France's
 * first token would win if any bias were applied. However, with bias off
 * the raw argmax wins.
 */
TEST_F(DecoderFixture, ZeroBiasStrengthLeavesLogitsUntouched) {
    cfg_.gen_cfg.max_output_tokens = 3;
    cfg_.bias_strength             = 0.0f;
    cfg_.completion_bias           = true;  // both paths active, both at zero strength

    std::vector<float> bias_step = ArgmaxAt(mock_.n_vocab, 10, /*value=*/0.5f);
    /* France's first token sits below the raw argmax; only a non-zero
     * bias could flip it. */
    bias_step[3] = 0.0f;

    mock_.prompt_tokens   = {0};
    mock_.scripted_logits = {
        ArgmaxAt(mock_.n_vocab, 1),  // Paris[0]
        ArgmaxAt(mock_.n_vocab, 2),  // Paris[1] -> Paris detected, recency populated
        bias_step,
    };

    Decoder<MockModel> dec(mock_, *graph_, cfg_);
    Arena arena(64 * 1024);
    const auto out = dec.generate("ignored", arena);

    ASSERT_EQ(out.tokens.size(), 3U);
    EXPECT_EQ(out.tokens[0], 1);
    EXPECT_EQ(out.tokens[1], 2);
    EXPECT_EQ(out.tokens[2], 10);
}

/*
 * Recency-driven bias should flip an argmax whose raw gap is smaller
 * than bias_strength.
 */
TEST_F(DecoderFixture, RecencyBiasShiftsArgmax) {
    cfg_.gen_cfg.max_output_tokens = 3;
    cfg_.bias_strength             = 1.5f;
    cfg_.bias_cap                  = 4.0f;
    cfg_.completion_bias           = false;  // recency path only

    /* Raw argmax is token 10 with margin 0.5; France's first token (3)
     * sits 0.5 below it. bias_strength = 1.5 > gap, so France wins. */
    std::vector<float> bias_step = ArgmaxAt(mock_.n_vocab, 10, /*value=*/1.0f);
    bias_step[3] = 0.5f;

    mock_.prompt_tokens   = {0};
    mock_.scripted_logits = {
        ArgmaxAt(mock_.n_vocab, 1),
        ArgmaxAt(mock_.n_vocab, 2),
        bias_step,
    };

    Decoder<MockModel> dec(mock_, *graph_, cfg_);
    Arena arena(64 * 1024);
    const auto out = dec.generate("ignored", arena);

    ASSERT_EQ(out.tokens.size(), 3U);
    ASSERT_EQ(out.tokens[0], 1);
    ASSERT_EQ(out.tokens[1], 2);
    EXPECT_EQ(out.tokens[2], 3);
}

/*
 * Completion-driven bias should flip an argmax whose raw gap is smaller
 * than bias_strength.
 * We script Paris[0] which lands the AC at the mid-Paris state with no
 * completed match; then we offer a logit vector whose raw argmax is some
 * non-graph token. With completion_bias on, we expect next token == Paris[1].
 */
TEST_F(DecoderFixture, CompletionBiasMidPatternShiftsArgmax) {
    cfg_.gen_cfg.max_output_tokens = 2;
    cfg_.bias_strength             = 1.5f;
    cfg_.bias_cap                  = 4.0f;
    cfg_.completion_bias           = true;

    std::vector<float> bias_step = ArgmaxAt(mock_.n_vocab, 11, /*value=*/1.0f);
    bias_step[2] = 0.5f;

    mock_.prompt_tokens   = {0};
    mock_.scripted_logits = {
        ArgmaxAt(mock_.n_vocab, 1),  // Paris[0]: AC -> mid-Paris (no match)
        bias_step,
    };

    Decoder<MockModel> dec(mock_, *graph_, cfg_);
    Arena arena(64 * 1024);
    const auto out = dec.generate("ignored", arena);

    ASSERT_EQ(out.tokens.size(), 2U);
    ASSERT_EQ(out.tokens[0], 1);
    EXPECT_EQ(out.tokens[1], 2);
}

/*
 * Bias should not push EOS by accident: EOS is not a first-token of
 * any entity in the graph, so neither the recency path nor the
 * completion path can target it. The generation loop must terminate.
 */
TEST_F(DecoderFixture, EosStillTerminates) {
    cfg_.gen_cfg.max_output_tokens = 10;
    cfg_.bias_strength             = 1.5f;
    cfg_.bias_cap                  = 4.0f;
    cfg_.completion_bias           = true;

    mock_.prompt_tokens   = {0};
    mock_.scripted_logits = {
        ArgmaxAt(mock_.n_vocab, 1),                       // Paris[0]
        ArgmaxAt(mock_.n_vocab, 2),                       // Paris[1] -> recency: Paris
        ArgmaxAt(mock_.n_vocab, mock_.eos, /*value=*/100.0f),  // out of bias range
    };

    Decoder<MockModel> dec(mock_, *graph_, cfg_);
    Arena arena(64 * 1024);
    const auto out = dec.generate("ignored", arena);

    /* Two tokens generated, then EOS terminates the loop. */
    ASSERT_EQ(out.tokens.size(), 2U);
    EXPECT_EQ(out.tokens[0], 1);
    EXPECT_EQ(out.tokens[1], 2);
}

/*
 * Two distinct entities in the recency window both contribute bias to
 * the same target's first token.
 */
TEST(DecoderMultiTargetTest, RecencyBiasMultiTargetAccumulationWorksEndToEnd) {
    const auto path = std::string(::testing::TempDir()) + "/lattice_decoder_multi.tsv";
    {
        std::ofstream out(path);
        out << "Paris\tcapital_of\tFrance\n"
            << "Eiffel_Tower\tlocated_in\tParis\n"
            << "Eiffel_Tower\tlocated_in\tFrance\n";
    }

    FakeTokenizer fake;
    fake.table["Paris"]        = {1, 2};
    fake.table["France"]       = {3, 4};
    fake.table["Eiffel_Tower"] = {6, 7, 8, 9};

    Graph graph = Graph::load(path);
    graph.bind_to_model(fake);

    /* MockModel factory. */
    auto build_mock = []() {
        MockModel m;
        m.n_vocab       = 20;
        m.eos           = 15;
        m.prompt_tokens = {0};

        std::vector<float> bias_step = ArgmaxAt(m.n_vocab, 10, 2.5f);
        bias_step[3] = 0.0f;  // France[0]: raw gap is 2.5

        m.scripted_logits = {
            ArgmaxAt(m.n_vocab, 1, 100.0f),  // Paris[0]
            ArgmaxAt(m.n_vocab, 2, 100.0f),  // Paris[1] -> recency: Paris
            ArgmaxAt(m.n_vocab, 6, 100.0f),  // Eiffel[0]
            ArgmaxAt(m.n_vocab, 7, 100.0f),  // Eiffel[1]
            ArgmaxAt(m.n_vocab, 8, 100.0f),  // Eiffel[2]
            ArgmaxAt(m.n_vocab, 9, 100.0f),  // Eiffel[3] -> recency: Eiffel_Tower
            bias_step,
        };
        return m;
    };

    LatticeConfig cfg;
    cfg.gen_cfg.sampler.temperature = 0.0f;
    cfg.gen_cfg.max_prompt_tokens   = 16;
    cfg.gen_cfg.max_output_tokens   = 7;
    cfg.bias_strength               = 1.5f;
    cfg.completion_bias             = false;  // recency path only

    /* Loose cap: contributions from Paris and Eiffel_Tower sum to 3.0,
     * above the raw 2.5 gap. France's first token wins. */
    {
        cfg.bias_cap = 4.0f;
        MockModel m  = build_mock();
        Decoder<MockModel> dec(m, graph, cfg);
        Arena arena(64 * 1024);
        const auto out = dec.generate("ignored", arena);
        ASSERT_EQ(out.tokens.size(), 7U);
        EXPECT_EQ(out.tokens[6], 3);
    }

    /* Tight cap: contributions from Paris and Eiffel_Tower sum to 3.0,
     * above the raw 2.5 gap. France's first token loses. */
    {
        cfg.bias_cap = 1.0f;
        MockModel m  = build_mock();
        Decoder<MockModel> dec(m, graph, cfg);
        Arena arena(64 * 1024);
        const auto out = dec.generate("ignored", arena);
        ASSERT_EQ(out.tokens.size(), 7U);
        EXPECT_EQ(out.tokens[6], 10);
    }

    std::remove(path.c_str());
}

/* biased_steps must count exactly the decode steps where bias fired. */
TEST_F(DecoderFixture, BiasedStepsCountsActiveBiasOnly) {
    cfg_.gen_cfg.max_output_tokens = 3;
    cfg_.bias_strength             = 1.5f;
    cfg_.bias_cap                  = 4.0f;
    cfg_.completion_bias           = false;  // recency only, easier to reason about

    /* Step 0: argmax = Paris[0]; AC at root, recency empty -> no bias.
     * Step 1: argmax = Paris[1]; mid-Paris, completion off -> no bias.
     *         After this step Paris is detected and pushed to recency.
     * Step 2: argmax = 10; recency contains Paris -> bias fires on
     *         France's first token (3). */
    mock_.prompt_tokens   = {0};
    mock_.scripted_logits = {
        ArgmaxAt(mock_.n_vocab, 1),
        ArgmaxAt(mock_.n_vocab, 2),
        ArgmaxAt(mock_.n_vocab, 10),
    };

    Decoder<MockModel> dec(mock_, *graph_, cfg_);
    Arena arena(64 * 1024);
    const auto out = dec.generate("ignored", arena);

    ASSERT_EQ(out.tokens.size(), 3U);
    EXPECT_EQ(out.stats.biased_steps, 1U);
}

}  // namespace
}  // namespace lattice
