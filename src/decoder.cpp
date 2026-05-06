#include "decoder.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <numeric>

namespace lattice {
namespace detail {

void ApplyTemperature(float* logits, int n_vocab, float temperature) noexcept {
    assert(temperature > 0.0f);
    for (int i = 0; i < n_vocab; ++i)
        logits[i] /= temperature;
}

void Softmax(float* logits, int n_vocab) noexcept {
    const float max_val = *std::max_element(logits, logits + n_vocab);
    float sum = 0.0f;
    for (int i = 0; i < n_vocab; ++i) {
        logits[i] = std::exp(logits[i] - max_val);
        sum += logits[i];
    }
    for (int i = 0; i < n_vocab; ++i)
        logits[i] /= sum;
}

/*
 * Top-p (nucleus) sampling. Keeps the smallest set of tokens whose
 * cumulative probability >= top_p, renormalises, samples uniformly.
 */
TokenId SampleTopP(float* probs, int n_vocab, float top_p,
                   std::mt19937_64& rng, Arena& arena) {
    Span<int> indices = arena.alloc_span<int>(n_vocab);
    std::iota(indices.begin(), indices.end(), 0);
    std::sort(indices.begin(), indices.end(),
              [probs](int a, int b) { return probs[a] > probs[b]; });

    float cumsum = 0.0f;
    int cutoff = n_vocab;
    for (int i = 0; i < n_vocab; ++i) {
        cumsum += probs[indices[i]];
        if (cumsum >= top_p) {
            cutoff = i + 1;
            break;
        }
    }

    float nucleus_sum = 0.0f;
    for (int i = 0; i < cutoff; ++i)
        nucleus_sum += probs[indices[i]];

    std::uniform_real_distribution<float> dist(0.0f, nucleus_sum);
    const float r = dist(rng);
    cumsum = 0.0f;
    for (int i = 0; i < cutoff; ++i) {
        cumsum += probs[indices[i]];
        if (r < cumsum)
            return indices[i];
    }
    return indices[cutoff - 1];
}

TokenId SampleGreedy(const float* logits, int n_vocab) noexcept {
    return static_cast<TokenId>(
        std::max_element(logits, logits + n_vocab) - logits
    );
}

}  // namespace detail
}  // namespace lattice
