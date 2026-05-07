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

TEST(ClozeFirstTokenTest, IsFirstTokenTop1) {
    /* Probe with answer[0] = 5; vocab size 8. */
    ClozeProbe probe{};
    probe.answer = {5};

    /* True case: token 5 is the strict argmax. */
    {
        std::vector<float> logits = {0.1f, 0.0f, 0.2f, 0.3f, 0.0f, 1.0f, 0.4f, 0.0f};
        EXPECT_TRUE(IsFirstTokenTop1({logits.data(), logits.size()}, probe));
    }

    /* False case: another token strictly beats token 5. */
    {
        std::vector<float> logits = {0.1f, 0.0f, 2.0f, 0.3f, 0.0f, 1.0f, 0.4f, 0.0f};
        EXPECT_FALSE(IsFirstTokenTop1({logits.data(), logits.size()}, probe));
    }

    /* Tie case: token 5 ties with token 2 at the max. Both pass. */
    {
        std::vector<float> logits = {0.1f, 0.0f, 1.0f, 0.3f, 0.0f, 1.0f, 0.4f, 0.0f};
        EXPECT_TRUE(IsFirstTokenTop1({logits.data(), logits.size()}, probe));
    }
}

TEST(ClozeFirstTokenTest, IsFirstTokenTopN) {
    ClozeProbe probe{};
    probe.answer = {5};

    /* token 5 is the 3rd-highest logit (rank 2: tokens 2 and 6 beat it). */
    std::vector<float> logits = {0.1f, 0.0f, 2.0f, 0.3f, 0.0f, 1.0f, 1.5f, 0.0f};
    Span<const float> view{logits.data(), logits.size()};

    EXPECT_FALSE(IsFirstTokenTopN(view, probe, 1));
    EXPECT_FALSE(IsFirstTokenTopN(view, probe, 2));
    EXPECT_TRUE (IsFirstTokenTopN(view, probe, 3));
    EXPECT_TRUE (IsFirstTokenTopN(view, probe, 8));
}

TEST(ClozeFirstTokenTest, IsFirstTokenTop1ThrowsOnInvalidInput) {
    std::vector<float> logits = {0.1f, 0.0f, 0.2f};
    Span<const float>  view{logits.data(), logits.size()};

    /* Empty answer. */
    {
        ClozeProbe probe{};
        EXPECT_THROW(IsFirstTokenTop1(view, probe), std::invalid_argument);
    }

    /* Negative answer[0] (e.g. an EOS sentinel leaking in). */
    {
        ClozeProbe probe{};
        probe.answer = {-1};
        EXPECT_THROW(IsFirstTokenTop1(view, probe), std::invalid_argument);
    }

    /* answer[0] out of range for logits. */
    {
        ClozeProbe probe{};
        probe.answer = {99};
        EXPECT_THROW(IsFirstTokenTop1(view, probe), std::invalid_argument);
    }
}

TEST(ClozeFirstTokenTest, IsFirstTokenTopNThrowsOnInvalidInput) {
    std::vector<float> logits = {0.1f, 0.0f, 0.2f};
    Span<const float>  view{logits.data(), logits.size()};

    /* n == 0. */
    {
        ClozeProbe probe{};
        probe.answer = {1};
        EXPECT_THROW(IsFirstTokenTopN(view, probe, 0), std::invalid_argument);
    }

    /* Empty answer. */
    {
        ClozeProbe probe{};
        EXPECT_THROW(IsFirstTokenTopN(view, probe, 1), std::invalid_argument);
    }

    /* Negative answer[0]. */
    {
        ClozeProbe probe{};
        probe.answer = {-1};
        EXPECT_THROW(IsFirstTokenTopN(view, probe, 1), std::invalid_argument);
    }

    /* answer[0] out of range for logits. */
    {
        ClozeProbe probe{};
        probe.answer = {99};
        EXPECT_THROW(IsFirstTokenTopN(view, probe, 1), std::invalid_argument);
    }
}

}  // namespace
}  // namespace lattice
