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

    static std::vector<float> ArgmaxAt(int n_vocab, TokenId argmax) {
        std::vector<float> v(n_vocab, 0.0f);
        v[argmax] = 1.0f;
        return v;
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

    ASSERT_EQ(out.size(), 3U);
    EXPECT_EQ(out[0], 5);
    EXPECT_EQ(out[1], 6);
    EXPECT_EQ(out[2], 7);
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
    ASSERT_EQ(out.size(), 2U);
    EXPECT_EQ(out[0], 5);
    EXPECT_EQ(out[1], 6);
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

    EXPECT_EQ(out.size(), 3U);
}

}  // namespace
}  // namespace lattice
