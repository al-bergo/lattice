#include <gtest/gtest.h>

#include <cmath>
#include <stdexcept>
#include <vector>

#include "score_util.hpp"
#include "span.hpp"

namespace lattice {
namespace {

TEST(ScoreUtilTest, IsTokenTop1) {
    /* Vocab size 8; check several arrangements around target token 5. */
    /* Strict argmax: token 5 wins outright. */
    {
        std::vector<float> logits = {0.1f, 0.0f, 0.2f, 0.3f, 0.0f, 1.0f, 0.4f, 0.0f};
        EXPECT_TRUE(IsTokenTop1({logits.data(), logits.size()}, 5));
    }

    /* Loss: token 2 strictly beats token 5. */
    {
        std::vector<float> logits = {0.1f, 0.0f, 2.0f, 0.3f, 0.0f, 1.0f, 0.4f, 0.0f};
        EXPECT_FALSE(IsTokenTop1({logits.data(), logits.size()}, 5));
    }

    /* Tie: token 5 ties with token 2 at the max. Both pass. */
    {
        std::vector<float> logits = {0.1f, 0.0f, 1.0f, 0.3f, 0.0f, 1.0f, 0.4f, 0.0f};
        EXPECT_TRUE(IsTokenTop1({logits.data(), logits.size()}, 5));
    }
}

TEST(ScoreUtilTest, IsTokenTopN) {
    /* token 5 is the 3rd-highest logit (rank 2: tokens 2 and 6 beat it). */
    std::vector<float> logits = {0.1f, 0.0f, 2.0f, 0.3f, 0.0f, 1.0f, 1.5f, 0.0f};
    Span<const float> view{logits.data(), logits.size()};

    EXPECT_FALSE(IsTokenTopN(view, 5, 1));
    EXPECT_FALSE(IsTokenTopN(view, 5, 2));
    EXPECT_TRUE (IsTokenTopN(view, 5, 3));
    EXPECT_TRUE (IsTokenTopN(view, 5, 8));
}

TEST(ScoreUtilTest, IsTokenTop1ThrowsOnInvalidTarget) {
    std::vector<float> logits = {0.1f, 0.0f, 0.2f};
    Span<const float>  view{logits.data(), logits.size()};

    /* Negative target (e.g. an EOS sentinel leaking in). */
    EXPECT_THROW(IsTokenTop1(view, -1), std::invalid_argument);
    /* Target out of range for logits. */
    EXPECT_THROW(IsTokenTop1(view, 99), std::invalid_argument);
}

TEST(ScoreUtilTest, IsTokenTopNThrowsOnInvalidInput) {
    std::vector<float> logits = {0.1f, 0.0f, 0.2f};
    Span<const float>  view{logits.data(), logits.size()};

    /* n == 0. */
    EXPECT_THROW(IsTokenTopN(view, 1, 0), std::invalid_argument);
    /* Negative target. */
    EXPECT_THROW(IsTokenTopN(view, -1, 1), std::invalid_argument);
    /* Target out of range. */
    EXPECT_THROW(IsTokenTopN(view, 99, 1), std::invalid_argument);
}

TEST(ScoreUtilTest, LogProbOfMatchesClosedForm) {
    /* Three-token vocab with logits [0, log 2, log 3]. Softmax probs are
     * [1/6, 2/6, 3/6]; log-probs are [-log 6, log 2 - log 6, log 3 - log 6]. */
    const float ln2 = std::log(2.0f);
    const float ln3 = std::log(3.0f);
    std::vector<float> logits = {0.0f, ln2, ln3};
    Span<const float>  view{logits.data(), logits.size()};

    EXPECT_NEAR(LogProbOf(view, 0), -std::log(6.0), 1e-5);
    EXPECT_NEAR(LogProbOf(view, 1),  std::log(2.0) - std::log(6.0), 1e-5);
    EXPECT_NEAR(LogProbOf(view, 2),  std::log(3.0) - std::log(6.0), 1e-5);
}

TEST(ScoreUtilTest, LogProbOfStableUnderLargeLogits) {
    /* Naive exp(logits) would overflow; logsumexp shift keeps it sane.
     * Probabilities here are [exp(-10), 1 - exp(-10)] ~ [4.5e-5, ~1]. */
    std::vector<float> logits = {1000.0f, 1010.0f};
    Span<const float>  view{logits.data(), logits.size()};

    const double lp1 = LogProbOf(view, 1);
    EXPECT_NEAR(lp1, -std::log(1.0 + std::exp(-10.0)), 1e-6);
    EXPECT_TRUE(std::isfinite(lp1));
}

TEST(ScoreUtilTest, LogProbOfThrowsOnInvalidTarget) {
    std::vector<float> logits = {0.1f, 0.0f, 0.2f};
    Span<const float>  view{logits.data(), logits.size()};

    EXPECT_THROW(LogProbOf(view, -1), std::invalid_argument);
    EXPECT_THROW(LogProbOf(view, 99), std::invalid_argument);
}

}  // namespace
}  // namespace lattice
