#include "lattice.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <numeric>
#include <random>
#include <stdexcept>

#include "llama.h"

namespace lattice {
namespace {

// In-place temperature scaling.
void ApplyTemperature(float* logits, int n_vocab, float temperature) {
    assert(temperature > 0.0f);
    for (int i = 0; i < n_vocab; ++i)
        logits[i] /= temperature;
}

// In-place softmax: logits -> probabilities.
void Softmax(float* logits, int n_vocab) {
    float max_val = *std::max_element(logits, logits + n_vocab);
    float sum = 0.0f;
    for (int i = 0; i < n_vocab; ++i) {
        logits[i] = std::exp(logits[i] - max_val);
        sum += logits[i];
    }
    for (int i = 0; i < n_vocab; ++i)
        logits[i] /= sum;
}

/*
 * Top-p (nucleus) sampling. Keeps smallest set of tokens whose cumulative
 * probability >= top_p. Returns sampled token index.
 */
TokenId SampleTopP(float* probs, int n_vocab, float top_p, std::mt19937_64& rng, Arena& arena) {
    // Allocate index array from arena
    Span<int> indices = arena.alloc_span<int>(n_vocab);
    std::iota(indices.begin(), indices.end(), 0);
    std::sort(indices.begin(), indices.end(),
              [probs](int a, int b) { return probs[a] > probs[b]; });

    // Find cutoff where cumulative probability exceeds top_p
    float cumsum = 0.0f;
    int cutoff = n_vocab;
    for (int i = 0; i < n_vocab; ++i) {
        cumsum += probs[indices[i]];
        if (cumsum >= top_p) {
            cutoff = i + 1;
            break;
        }
    }

    // Renormalize and sample from the nucleus
    float nucleus_sum = 0.0f;
    for (int i = 0; i < cutoff; ++i)
        nucleus_sum += probs[indices[i]];

    std::uniform_real_distribution<float> dist(0.0f, nucleus_sum);
    float r = dist(rng);
    cumsum = 0.0f;
    for (int i = 0; i < cutoff; ++i) {
        cumsum += probs[indices[i]];
        if (r < cumsum)
            return indices[i];
    }
    return indices[cutoff - 1];
}

TokenId SampleGreedy(const float* logits, int n_vocab) {
    return static_cast<TokenId>(
        std::max_element(logits, logits + n_vocab) - logits
    );
}

}  // namespace

/*
 * Pimpl: holds llama.cpp pointers. Context must be freed before model.
 */
struct Model::Impl {
    llama_model* model = nullptr;
    llama_context* ctx = nullptr;

    ~Impl() {
        if (ctx)
            llama_free(ctx);
        if (model)
            llama_model_free(model);
    }
};

Model::Model() : impl_(std::make_unique<Impl>()) {}

Model::~Model() = default;

Model::Model(Model&&) noexcept = default;

Model& Model::operator=(Model&&) noexcept = default;

Model Model::load(const std::string& model_path, const ModelConfig& config) {
    Model m;

    llama_model_params model_params = llama_model_default_params();
    m.impl_->model = llama_model_load_from_file(model_path.c_str(), model_params);
    if (!m.impl_->model)
        throw std::runtime_error("Failed to load model: " + model_path);

    llama_context_params ctx_params = llama_context_default_params();
    ctx_params.n_ctx = config.n_ctx;
    m.impl_->ctx = llama_init_from_model(m.impl_->model, ctx_params);
    if (!m.impl_->ctx)
        throw std::runtime_error("Failed to create context");

    return m;
}

std::size_t Model::tokenize(std::string_view text, Span<TokenId> out, bool add_bos) const {
    int n = llama_tokenize(
        llama_model_get_vocab(impl_->model),
        text.data(),
        static_cast<int>(text.size()),
        out.data(),
        static_cast<int>(out.size()),
        add_bos,
        false
    );
    if (n < 0)
        throw std::runtime_error("Tokenization failed: buffer too small");
    return static_cast<std::size_t>(n);
}

std::string Model::detokenize(Span<const TokenId> tokens) const {
    const llama_vocab* vocab = llama_model_get_vocab(impl_->model);
    std::string result;
    // Piece buffer: 64 bytes handles any single token piece
    char piece[64];
    for (std::size_t i = 0; i < tokens.size(); ++i) {
        int n = llama_token_to_piece(vocab, tokens[i], piece, sizeof(piece), 0, false);
        if (n < 0)
            throw std::runtime_error("Detokenization failed: piece buffer too small");
        result.append(piece, n);
    }
    return result;
}

void Model::forward_pass(Span<const TokenId> tokens) {
    llama_batch batch = llama_batch_get_one(
        const_cast<TokenId*>(tokens.data()),
        static_cast<int>(tokens.size())
    );
    if (llama_decode(impl_->ctx, batch) != 0)
        throw std::runtime_error("Forward pass failed");
}

Span<const float> Model::get_logits() const {
    float* logits = llama_get_logits(impl_->ctx);
    int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(impl_->model));
    return {logits, static_cast<std::size_t>(n_vocab)};
}

int32_t Model::vocab_size() const {
    return llama_vocab_n_tokens(llama_model_get_vocab(impl_->model));
}

std::vector<TokenId> Model::generate(
    std::string_view prompt,
    Arena& arena,
    const GenerateConfig& config
) {
    const int n_vocab = vocab_size();
    const TokenId eos_token = llama_vocab_eos(llama_model_get_vocab(impl_->model));

    // Initialize RNG
    std::mt19937_64 rng(config.sampler.seed == 0
        ? std::random_device{}()
        : config.sampler.seed);

    // Tokenize prompt into arena
    Span<TokenId> prompt_tokens = arena.alloc_span<TokenId>(config.max_prompt_tokens);
    std::size_t n_prompt = tokenize(prompt, prompt_tokens, true);

    // Process prompt (prefill)
    forward_pass({prompt_tokens.data(), n_prompt});

    // Generation loop
    std::vector<TokenId> output;
    output.reserve(config.max_output_tokens);

    for (int i = 0; i < config.max_output_tokens; ++i) {
        // Get logits and make a working copy in arena
        Span<const float> logits_view = get_logits();
        Span<float> logits = arena.alloc_span<float>(n_vocab);
        std::copy(logits_view.begin(), logits_view.end(), logits.begin());

        // Sample next token
        TokenId next_token;
        if (config.sampler.temperature == 0.0f) {
            next_token = SampleGreedy(logits.data(), n_vocab);
        } else {
            ApplyTemperature(logits.data(), n_vocab, config.sampler.temperature);
            Softmax(logits.data(), n_vocab);
            next_token = SampleTopP(logits.data(), n_vocab, config.sampler.top_p, rng, arena);
        }

        // Check for end of sequence
        if (next_token == eos_token)
            break;

        output.push_back(next_token);

        // Forward pass with the new token
        forward_pass({&next_token, 1});
    }

    return output;
}

}  // namespace lattice
