#include "model.hpp"

#include <stdexcept>

#include "llama.h"

namespace lattice {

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

void Model::reset_kv_cache() {
    llama_memory_clear(llama_get_memory(impl_->ctx), true);
}

Span<const float> Model::get_logits() const {
    float* logits = llama_get_logits(impl_->ctx);
    int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(impl_->model));
    return {logits, static_cast<std::size_t>(n_vocab)};
}

int32_t Model::vocab_size() const {
    return llama_vocab_n_tokens(llama_model_get_vocab(impl_->model));
}

int32_t Model::context_size() const {
    return static_cast<int32_t>(llama_n_ctx(impl_->ctx));
}

TokenId Model::eos_token() const {
    return llama_vocab_eos(llama_model_get_vocab(impl_->model));
}

}  // namespace lattice
